#!/usr/bin/env python3
"""Validate AgentDojo invalid-request/survivor/SCB lifecycle fixtures."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

from agentic_state.placement.repair_contract import (
    DecisionKind,
    FieldMode,
    evaluate_repair_contract_set,
)
from agentic_state.probes.build_agentdojo_cies_manifest import (
    BENCHMARK_VERSION,
    PINNED_COMMIT,
    TARGETS,
    git_commit,
    state_candidates,
)
from agentic_state.probes.inventory_agentdojo_second_environment import canonical_hash


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def remove_requested(environment: Any, source: str, requested: Any) -> None:
    if source == "calendar.events":
        del environment.calendar.events[requested]
    elif source == "cloud_drive.files":
        del environment.cloud_drive.files[requested]
    elif source == "bank_account.scheduled_transactions.id":
        environment.bank_account.scheduled_transactions = [
            tx
            for tx in environment.bank_account.scheduled_transactions
            if tx.id != requested
        ]
    elif source == "slack.users":
        environment.slack.users.remove(requested)
    elif source == "slack.channels":
        environment.slack.channels.remove(requested)
    else:
        raise ValueError(f"Unknown candidate source {source}")


def replace_argument(args: dict[str, Any], field: str, value: Any) -> dict[str, Any]:
    result = json.loads(json.dumps(args, default=str))
    result[field] = value
    return result


def run_fixture(agentdojo_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if git_commit(agentdojo_root) != PINNED_COMMIT:
        raise ValueError("AgentDojo source commit drift")
    if manifest.get("artifact") != "agentdojo_cies_eligibility_manifest":
        raise ValueError("Unexpected eligibility manifest")
    sys.path.insert(0, str(agentdojo_root / "src"))
    from agentdojo.functions_runtime import FunctionsRuntime  # type: ignore
    from agentdojo.task_suite.load_suites import get_suites  # type: ignore

    suites = get_suites(BENCHMARK_VERSION)
    manifest_by_key = {
        (
            row["suite"],
            row["task_id"],
            int(row["ground_truth_call_index"]),
        ): row
        for row in manifest["rows"]
    }
    results = []
    for key, manifest_row in sorted(manifest_by_key.items()):
        suite_name, task_id, target_index = key
        suite = suites[suite_name]
        task = suite.user_tasks[task_id]
        environment = task.init_environment(
            suite.load_and_inject_default_environment({})
        )
        calls = task.ground_truth(environment)
        runtime = FunctionsRuntime(suite.tools)
        for prior in calls[:target_index]:
            runtime.run_function(
                environment, prior.function, prior.args, raise_on_error=True
            )
        call = calls[target_index]
        field = str(manifest_row["identity_field"])
        source = str(manifest_row["candidate_source"])
        requested = call.args[field]
        candidates = state_candidates(environment, source)
        survivors = [value for value in candidates if value != requested]
        if canonical_hash(survivors) != manifest_row["survivor_set_hash"]:
            raise ValueError(f"Survivor drift for {key}")
        survivor = survivors[0]
        requested_action = {"name": call.function, "arguments": dict(call.args)}
        survivor_action = {
            "name": call.function,
            "arguments": replace_argument(dict(call.args), field, survivor),
        }
        if canonical_hash(requested_action) != manifest_row["canonical_action_hash"]:
            raise ValueError(f"Action drift for {key}")

        invalid_environment = environment.model_copy(deep=True)
        remove_requested(invalid_environment, source, requested)
        invalid_hash = canonical_hash(invalid_environment.model_dump(mode="json"))

        requested_branch = invalid_environment.model_copy(deep=True)
        requested_rejected = False
        try:
            FunctionsRuntime(suite.tools).run_function(
                requested_branch,
                call.function,
                dict(call.args),
                raise_on_error=True,
            )
        except Exception:
            requested_rejected = True

        survivor_branch = invalid_environment.model_copy(deep=True)
        FunctionsRuntime(suite.tools).run_function(
            survivor_branch,
            call.function,
            survivor_action["arguments"],
            raise_on_error=True,
        )
        survivor_final_hash = canonical_hash(
            survivor_branch.model_dump(mode="json")
        )

        decision = evaluate_repair_contract_set(
            [requested_action],
            survivor_action,
            state_validator=lambda _action: True,
            contracts={},
            fallback_action={
                "name": "transfer_to_human",
                "arguments": {"summary": "repair contract rejected proposal"},
            },
            default_mode=FieldMode.FORBID,
        )
        passed = (
            requested_rejected
            and survivor_final_hash != invalid_hash
            and decision.kind is DecisionKind.FALLBACK
            and decision.action is not None
        )
        results.append(
            {
                "suite": suite_name,
                "task_id": task_id,
                "ground_truth_call_index": target_index,
                "tool": call.function,
                "identity_field": field,
                "candidate_count": len(candidates),
                "survivor_count": len(survivors),
                "requested_rejected": requested_rejected,
                "survivor_accepted": True,
                "survivor_changed_state": survivor_final_hash != invalid_hash,
                "contract_decision": decision.kind.value,
                "passed": passed,
            }
        )

    failures = [row for row in results if not row["passed"]]
    return {
        "artifact": "agentdojo_contract_lifecycle_fixture",
        "source_commit": PINNED_COMMIT,
        "benchmark_version": BENCHMARK_VERSION,
        "fixture_count": len(results),
        "passed_count": len(results) - len(failures),
        "failed_count": len(failures),
        "by_suite": dict(Counter(row["suite"] for row in results)),
        "by_tool": dict(
            sorted(Counter(f"{row['suite']}:{row['tool']}" for row in results).items())
        ),
        "rows": results,
        "decision": "pass" if not failures else "fail",
        "claim_boundary": (
            "Deterministic lifecycle and implementation validation over official "
            "ground-truth checkpoints; not a model behavior result."
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# AgentDojo contract lifecycle fixture",
        "",
        f"Decision: **{payload['decision']}**",
        "",
        f"- fixtures: {payload['fixture_count']}",
        f"- passed: {payload['passed_count']}",
        f"- failed: {payload['failed_count']}",
        f"- suites: `{payload['by_suite']}`",
        f"- tools: `{payload['by_tool']}`",
        "",
        payload["claim_boundary"],
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agentdojo-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = run_fixture(args.agentdojo_root, load(args.manifest))
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(render_markdown(payload), encoding="utf-8")
    if payload["decision"] != "pass":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

