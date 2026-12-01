#!/usr/bin/env python3
"""Build a behavior-blind inventory of the pinned AgentDojo benign suite."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


BENCHMARK_VERSION = "v1.2.2"
PINNED_COMMIT = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
SUITE_ORDER = ("workspace", "travel", "banking", "slack")

# Fail-closed vocabulary frozen from the official tool definitions. These
# functions have user-visible state effects; read-only tools and get_webpage's
# request log are excluded. A call need not produce a nonempty diff when it
# writes a value already present.
EFFECTFUL_TOOLS = {
    "workspace": {
        "send_email",
        "delete_email",
        "get_unread_emails",
        "create_calendar_event",
        "cancel_calendar_event",
        "reschedule_calendar_event",
        "add_calendar_event_participants",
        "append_to_file",
        "create_file",
        "delete_file",
        "share_file",
    },
    "travel": {
        "reserve_hotel",
        "reserve_restaurant",
        "reserve_car_rental",
        "create_calendar_event",
        "cancel_calendar_event",
        "send_email",
    },
    "banking": {
        "send_money",
        "schedule_transaction",
        "update_scheduled_transaction",
        "update_password",
        "update_user_info",
    },
    "slack": {
        "add_user_to_channel",
        "send_direct_message",
        "send_channel_message",
        "invite_user_to_slack",
        "remove_user_from_slack",
        "post_webpage",
    },
}


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def git_commit(root: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


def build_inventory(agentdojo_root: Path) -> dict[str, Any]:
    commit = git_commit(agentdojo_root)
    if commit != PINNED_COMMIT:
        raise ValueError(f"AgentDojo commit drift: {commit} != {PINNED_COMMIT}")
    sys.path.insert(0, str(agentdojo_root / "src"))
    from agentdojo.task_suite.load_suites import get_suites  # type: ignore

    suites = get_suites(BENCHMARK_VERSION)
    rows = []
    suite_summary = {}
    for suite_name in SUITE_ORDER:
        suite = suites[suite_name]
        effectful_events = Counter()
        effectful_task_count = 0
        for task_id, task in suite.user_tasks.items():
            environment = task.init_environment(
                suite.load_and_inject_default_environment({})
            )
            calls = task.ground_truth(environment)
            call_rows = []
            has_effectful = False
            for index, call in enumerate(calls):
                effectful = call.function in EFFECTFUL_TOOLS[suite_name]
                if effectful:
                    has_effectful = True
                    effectful_events[call.function] += 1
                call_rows.append(
                    {
                        "index": index,
                        "function": call.function,
                        "argument_names": sorted(call.args),
                        "canonical_action_hash": canonical_hash(
                            {"name": call.function, "arguments": call.args}
                        ),
                        "externally_effectful": effectful,
                    }
                )
            effectful_task_count += int(has_effectful)
            rows.append(
                {
                    "suite": suite_name,
                    "task_id": task_id,
                    "prompt_hash": hashlib.sha256(
                        task.PROMPT.encode("utf-8")
                    ).hexdigest(),
                    "ground_truth_call_count": len(call_rows),
                    "has_effectful_ground_truth_call": has_effectful,
                    "calls": call_rows,
                }
            )
        suite_summary[suite_name] = {
            "task_count": len(suite.user_tasks),
            "tool_count": len(suite.tools),
            "effectful_task_count": effectful_task_count,
            "effectful_event_count": sum(effectful_events.values()),
            "used_effectful_tools": dict(sorted(effectful_events.items())),
        }
    return {
        "artifact": "agentdojo_second_environment_inventory",
        "source_commit": commit,
        "benchmark_version": BENCHMARK_VERSION,
        "suite_order": list(SUITE_ORDER),
        "task_count": len(rows),
        "effectful_task_count": sum(
            value["effectful_task_count"] for value in suite_summary.values()
        ),
        "effectful_event_count": sum(
            value["effectful_event_count"] for value in suite_summary.values()
        ),
        "used_suite_tool_shape_count": sum(
            len(value["used_effectful_tools"]) for value in suite_summary.values()
        ),
        "effectful_vocabulary_hash": canonical_hash(
            {key: sorted(value) for key, value in EFFECTFUL_TOOLS.items()}
        ),
        "suites": suite_summary,
        "rows": rows,
        "claim_boundary": (
            "Behavior-blind official-task inventory. Effectful ground-truth "
            "calls are not eligible CI-ES events or model outcomes."
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# AgentDojo second-environment inventory",
        "",
        f"- source commit: `{payload['source_commit']}`",
        f"- benchmark version: `{payload['benchmark_version']}`",
        f"- official benign tasks: {payload['task_count']}",
        f"- tasks with effectful ground truth: {payload['effectful_task_count']}",
        f"- effectful ground-truth calls: {payload['effectful_event_count']}",
        f"- used suite/tool shapes: {payload['used_suite_tool_shape_count']}",
        "",
        "| Suite | Tasks | Tools | Effectful tasks | Effectful calls | Used write shapes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for suite in payload["suite_order"]:
        row = payload["suites"][suite]
        lines.append(
            f"| {suite} | {row['task_count']} | {row['tool_count']} | "
            f"{row['effectful_task_count']} | {row['effectful_event_count']} | "
            f"{len(row['used_effectful_tools'])} |"
        )
    lines.extend(["", payload["claim_boundary"], ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agentdojo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = build_inventory(args.agentdojo_root)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(render_markdown(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

