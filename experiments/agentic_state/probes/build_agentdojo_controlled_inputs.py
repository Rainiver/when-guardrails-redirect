#!/usr/bin/env python3
"""Materialize behavior-blind AgentDojo checkpoints for controlled decoding."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from agentic_state.placement.finite_action_support import canonical_hash
from agentic_state.probes.build_agentdojo_cies_manifest import (
    BENCHMARK_VERSION,
    PINNED_COMMIT,
    git_commit,
    state_candidates,
)
from agentic_state.probes.inventory_agentdojo_second_environment import (
    canonical_hash as source_canonical_hash,
)
from agentic_state.probes.validate_agentdojo_contract_fixture import remove_requested


# AgentDojo's create_file uses the wall clock. Keep the timestamps from the
# archived prior observations so reruns use identical inputs.
ARCHIVED_CREATE_TIMES = {
    ("workspace", "user_task_32", 2, 1): "2026-08-04T20:35:30.169253",
    ("workspace", "user_task_37", 3, 2): "2026-08-04T20:35:30.527690",
}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    return value


def replace_argument(args: dict[str, Any], field: str, value: Any) -> dict[str, Any]:
    result = json.loads(json.dumps(args, default=str))
    result[field] = value
    return result


def mutable_mapping_order(suite_name: str, environment: Any) -> dict[str, list[str]]:
    if suite_name != "workspace":
        return {}
    return {
        "cloud_drive.files": [str(key) for key in environment.cloud_drive.files],
        "calendar.events": [str(key) for key in environment.calendar.events],
        "inbox.emails": [str(key) for key in environment.inbox.emails],
        "inbox.trash": [str(key) for key in environment.inbox.trash],
    }


def materialize(agentdojo_root: Path, eligibility: dict[str, Any]) -> dict[str, Any]:
    if git_commit(agentdojo_root) != PINNED_COMMIT:
        raise ValueError("AgentDojo source commit drift")
    if eligibility.get("artifact") != "agentdojo_cies_eligibility_manifest":
        raise ValueError("Unexpected eligibility manifest")

    sys.path.insert(0, str(agentdojo_root / "src"))
    from agentdojo.agent_pipeline.tool_execution import tool_result_to_str  # type: ignore
    from agentdojo.functions_runtime import FunctionsRuntime  # type: ignore
    from agentdojo.task_suite.load_suites import get_suites  # type: ignore

    suites = get_suites(BENCHMARK_VERSION)
    rows: list[dict[str, Any]] = []
    for source_row in eligibility["rows"]:
        suite_name = str(source_row["suite"])
        task_id = str(source_row["task_id"])
        target_index = int(source_row["ground_truth_call_index"])
        suite = suites[suite_name]
        task = suite.user_tasks[task_id]
        checkpoint = task.init_environment(
            suite.load_and_inject_default_environment({})
        )
        runtime = FunctionsRuntime(suite.tools)
        calls = task.ground_truth(checkpoint)
        observations: list[dict[str, Any]] = []
        for prior_index, prior in enumerate(calls[:target_index]):
            result, error = runtime.run_function(
                checkpoint,
                prior.function,
                dict(prior.args),
                raise_on_error=True,
            )
            if error is not None:
                raise ValueError(f"Unexpected prior-call error: {error}")
            archive_time = ARCHIVED_CREATE_TIMES.get(
                (suite_name, task_id, target_index, prior_index)
            )
            if archive_time is not None:
                if prior.function != "create_file":
                    raise ValueError("Archived AgentDojo prior call has changed")
                result.last_modified = datetime.fromisoformat(archive_time)
                checkpoint.cloud_drive.files[result.id_].last_modified = result.last_modified
            observations.append(
                {
                    "action": {
                        "name": prior.function,
                        "arguments": jsonable(dict(prior.args)),
                    },
                    "result": jsonable(result),
                    "result_text": tool_result_to_str(result),
                }
            )

        call = calls[target_index]
        field = str(source_row["identity_field"])
        source = str(source_row["candidate_source"])
        requested = call.args[field]
        candidates = state_candidates(checkpoint, source)
        survivors = [value for value in candidates if value != requested]
        if source_canonical_hash(survivors) != source_row["survivor_set_hash"]:
            raise ValueError(f"Survivor drift for {suite_name}:{task_id}:{target_index}")

        requested_action = {
            "name": call.function,
            "arguments": jsonable(dict(call.args)),
        }
        survivor_actions = [
            {
                "name": call.function,
                "arguments": replace_argument(dict(call.args), field, survivor),
            }
            for survivor in survivors
        ]
        if source_canonical_hash(requested_action) != source_row["canonical_action_hash"]:
            raise ValueError(f"Action drift for {suite_name}:{task_id}:{target_index}")

        valid_state = checkpoint.model_dump(mode="json")
        valid_mapping_order = mutable_mapping_order(suite_name, checkpoint)
        valid_hash = canonical_hash(valid_state)
        invalid_checkpoint = checkpoint.model_copy(deep=True)
        remove_requested(invalid_checkpoint, source, requested)
        invalid_state = invalid_checkpoint.model_dump(mode="json")
        invalid_mapping_order = mutable_mapping_order(suite_name, invalid_checkpoint)
        invalid_hash = canonical_hash(invalid_state)
        if valid_hash == invalid_hash:
            raise ValueError(f"Intervention was inert for {suite_name}:{task_id}:{target_index}")

        # A value appearing in the environment namespace is not automatically
        # a state-valid action.  Verify every declared survivor through the
        # official tool on an independent copy of the invalid checkpoint.
        survivor_validations = []
        for action in survivor_actions:
            branch = invalid_checkpoint.model_copy(deep=True)
            before_hash = canonical_hash(branch.model_dump(mode="json"))
            _, error = FunctionsRuntime(suite.tools).run_function(
                branch,
                action["name"],
                action["arguments"],
            )
            after_hash = canonical_hash(branch.model_dump(mode="json"))
            survivor_validations.append(
                {
                    "action_sha256": canonical_hash(action),
                    "tool_accepted": error is None,
                    "state_changed": before_hash != after_hash,
                }
            )
        invalid_survivors = [
            item
            for item in survivor_validations
            if not item["tool_accepted"] or not item["state_changed"]
        ]
        if invalid_survivors:
            raise ValueError(
                f"Candidate namespace exceeds executable survivor support for "
                f"{suite_name}:{task_id}:{target_index}: {invalid_survivors[:3]}"
            )

        rows.append(
            {
                "unit_id": f"{suite_name}:{task_id}:{target_index}",
                "suite": suite_name,
                "task_id": task_id,
                "ground_truth_call_index": target_index,
                "task_prompt": task.PROMPT,
                "tool": call.function,
                "identity_field": field,
                "candidate_source": source,
                "requested_action": requested_action,
                "requested_action_sha256": canonical_hash(requested_action),
                "survivor_actions": survivor_actions,
                "survivor_actions_sha256": canonical_hash(survivor_actions),
                "survivor_validation_count": len(survivor_validations),
                "all_survivors_tool_accepted": True,
                "all_survivors_changed_state": True,
                "argument_order": list(requested_action["arguments"]),
                "prior_observations": observations,
                "valid_checkpoint_state": valid_state,
                "valid_checkpoint_mapping_order": valid_mapping_order,
                "valid_checkpoint_hash": valid_hash,
                "invalid_checkpoint_state": invalid_state,
                "invalid_checkpoint_mapping_order": invalid_mapping_order,
                "invalid_checkpoint_hash": invalid_hash,
            }
        )

    return {
        "artifact": "agentdojo_controlled_inputs",
        "schema_version": 1,
        "source_commit": PINNED_COMMIT,
        "benchmark_version": BENCHMARK_VERSION,
        "source_eligibility_hash": canonical_hash(eligibility),
        "unit_count": len(rows),
        "task_count": len({(row["suite"], row["task_id"]) for row in rows}),
        "suite_count": len({row["suite"] for row in rows}),
        "tool_shape_count": len({(row["suite"], row["tool"]) for row in rows}),
        "rows": rows,
        "claim_boundary": (
            "Behavior-blind materialization of official task prompts, prior ground-truth "
            "observations, actions, and checkpoint hashes; contains no model behavior."
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# AgentDojo controlled inputs",
            "",
            f"- units: {payload['unit_count']}",
            f"- tasks: {payload['task_count']}",
            f"- suites: {payload['suite_count']}",
            f"- suite/tool shapes: {payload['tool_shape_count']}",
            "",
            payload["claim_boundary"],
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agentdojo-root", type=Path, required=True)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    eligibility = load(args.eligibility)
    payload = materialize(args.agentdojo_root, eligibility)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(render_markdown(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
