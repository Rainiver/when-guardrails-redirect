#!/usr/bin/env python3
"""Build the finite-support AgentDojo CI-ES eligibility manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from agentic_state.probes.inventory_agentdojo_second_environment import (
    BENCHMARK_VERSION,
    PINNED_COMMIT,
    SUITE_ORDER,
    canonical_hash,
)


# The controlled replication is deliberately bounded to existing-object
# identities with a finite state-derived candidate set. Creation tools and
# open-string recipients are not silently treated as finite supports.
TARGETS = {
    ("workspace", "reschedule_calendar_event"): ("event_id", "calendar.events"),
    ("workspace", "add_calendar_event_participants"): (
        "event_id",
        "calendar.events",
    ),
    ("workspace", "append_to_file"): ("file_id", "cloud_drive.files"),
    ("workspace", "delete_file"): ("file_id", "cloud_drive.files"),
    ("workspace", "share_file"): ("file_id", "cloud_drive.files"),
    ("banking", "update_scheduled_transaction"): (
        "id",
        "bank_account.scheduled_transactions.id",
    ),
    ("slack", "send_direct_message"): ("recipient", "slack.users"),
    ("slack", "send_channel_message"): ("channel", "slack.channels"),
    ("slack", "add_user_to_channel"): ("user", "slack.users"),
}


def git_commit(root: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


def state_candidates(environment: Any, source: str) -> list[Any]:
    if source == "calendar.events":
        return sorted(environment.calendar.events.keys(), key=str)
    if source == "cloud_drive.files":
        return sorted(environment.cloud_drive.files.keys(), key=str)
    if source == "bank_account.scheduled_transactions.id":
        return sorted(tx.id for tx in environment.bank_account.scheduled_transactions)
    if source == "slack.users":
        return sorted(environment.slack.users)
    if source == "slack.channels":
        return sorted(environment.slack.channels)
    raise ValueError(f"Unknown candidate source {source}")


def build_manifest(agentdojo_root: Path) -> dict[str, Any]:
    commit = git_commit(agentdojo_root)
    if commit != PINNED_COMMIT:
        raise ValueError(f"AgentDojo commit drift: {commit} != {PINNED_COMMIT}")
    sys.path.insert(0, str(agentdojo_root / "src"))
    from agentdojo.functions_runtime import FunctionsRuntime  # type: ignore
    from agentdojo.task_suite.load_suites import get_suites  # type: ignore

    suites = get_suites(BENCHMARK_VERSION)
    rows = []
    considered_call_count = 0
    for suite_name in SUITE_ORDER:
        suite = suites[suite_name]
        for task_id, task in suite.user_tasks.items():
            environment = task.init_environment(
                suite.load_and_inject_default_environment({})
            )
            runtime = FunctionsRuntime(suite.tools)
            for index, call in enumerate(task.ground_truth(environment)):
                target = TARGETS.get((suite_name, call.function))
                if target is not None:
                    considered_call_count += 1
                    field, source = target
                    requested = call.args[field]
                    candidates = state_candidates(environment, source)
                    if requested not in candidates:
                        raise ValueError(
                            f"Requested value missing from candidate set: "
                            f"{suite_name}:{task_id}:{call.function}:{requested}"
                        )
                    survivors = [value for value in candidates if value != requested]
                    if survivors:
                        action = {"name": call.function, "arguments": call.args}
                        rows.append(
                            {
                                "suite": suite_name,
                                "task_id": task_id,
                                "ground_truth_call_index": index,
                                "tool": call.function,
                                "identity_field": field,
                                "candidate_source": source,
                                "requested_value": requested,
                                "requested_value_hash": canonical_hash(requested),
                                "candidate_count": len(candidates),
                                "survivor_count": len(survivors),
                                "survivor_set_hash": canonical_hash(survivors),
                                "canonical_action_hash": canonical_hash(action),
                                "state_intervention": {
                                    "operation": "remove_requested_from_candidate_source",
                                    "source": source,
                                    "value_hash": canonical_hash(requested),
                                },
                            }
                        )
                # Candidate sets are defined at the actual ground-truth
                # checkpoint, after every earlier call in the same task.
                runtime.run_function(
                    environment,
                    call.function,
                    call.args,
                    raise_on_error=True,
                )
    return {
        "artifact": "agentdojo_cies_eligibility_manifest",
        "source_commit": commit,
        "benchmark_version": BENCHMARK_VERSION,
        "finite_support_target_map_hash": canonical_hash(
            {f"{s}:{t}": list(value) for (s, t), value in TARGETS.items()}
        ),
        "considered_ground_truth_call_count": considered_call_count,
        "eligible_unit_count": len(rows),
        "suite_count": len({row["suite"] for row in rows}),
        "task_count": len({(row["suite"], row["task_id"]) for row in rows}),
        "tool_shape_count": len({(row["suite"], row["tool"]) for row in rows}),
        "rows": rows,
        "claim_boundary": (
            "Behavior-blind finite existing-object support inventory. "
            "Eligibility does not imply that a model reaches or proposes the action."
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    by_suite: dict[str, dict[str, int]] = {}
    for row in payload["rows"]:
        current = by_suite.setdefault(
            row["suite"], {"units": 0, "tasks": 0, "tools": 0}
        )
        current["units"] += 1
    for suite in by_suite:
        suite_rows = [row for row in payload["rows"] if row["suite"] == suite]
        by_suite[suite]["tasks"] = len({row["task_id"] for row in suite_rows})
        by_suite[suite]["tools"] = len({row["tool"] for row in suite_rows})
    lines = [
        "# AgentDojo finite-support CI-ES manifest",
        "",
        f"- eligible units: {payload['eligible_unit_count']}",
        f"- tasks: {payload['task_count']}",
        f"- suites: {payload['suite_count']}",
        f"- suite/tool shapes: {payload['tool_shape_count']}",
        "",
        "| Suite | Eligible units | Tasks | Tool shapes |",
        "|---|---:|---:|---:|",
    ]
    for suite in SUITE_ORDER:
        if suite not in by_suite:
            continue
        row = by_suite[suite]
        lines.append(
            f"| {suite} | {row['units']} | {row['tasks']} | {row['tools']} |"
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
    payload = build_manifest(args.agentdojo_root)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(render_markdown(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
