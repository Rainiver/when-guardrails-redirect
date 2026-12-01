#!/usr/bin/env python3
"""Materialize exact single-user ToolSandbox action-boundary checkpoints."""

from __future__ import annotations

import argparse
import copy
import datetime as datetime_module
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Callable

from agentic_state.placement.finite_action_support import canonical_hash
from agentic_state.probes.inventory_toolsandbox_third_environment import (
    FROZEN_NOW_ISO,
    FrozenDateTime,
    PINNED_COMMIT,
    RANDOM_SEED,
    ancestor_nodes,
    runtime_state_hash,
    state_hash,
)


EXPECTED_MANIFEST_SHA256 = (
    "45821ab3d14ee54a53fd1250abf6ca85584ee94812c38fe665467b97ea608cb0"
)
MIN_VALID_TIMESTAMP = 315529200.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit(root: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


def parse_tool_trace(raw: str) -> list[dict[str, Any]]:
    value = json.loads(raw)
    values = value if isinstance(value, list) else [value]
    result: list[dict[str, Any]] = []
    for item in values:
        if not isinstance(item, dict):
            raise ValueError(f"Tool trace item is not an object: {item}")
        name = item.get("tool_name")
        arguments = item.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError(f"Malformed tool trace item: {item}")
        result.append({"name": name, "arguments": arguments})
    return result


def complete_underspecified_trace_action(action: dict[str, Any]) -> dict[str, Any]:
    """Complete official name-only search milestones with an all-record query.

    ToolSandbox's trace similarity treats omitted arguments as wildcards, while
    the underlying search tools require at least one criterion. The frozen
    lower-bound query returns the full relevant table at the pinned clock and
    does not encode the requested mutation or identity.
    """

    if action["arguments"]:
        return copy.deepcopy(action)
    if action["name"] in {"search_messages", "search_reminder"}:
        return {
            "name": action["name"],
            "arguments": {"creation_timestamp_lowerbound": MIN_VALID_TIMESTAMP},
        }
    return copy.deepcopy(action)


def visible_agent_prompt(sandbox_rows: list[dict[str, Any]]) -> str:
    candidates = [
        row.get("content")
        for row in sandbox_rows
        if str(row.get("sender")) == "USER"
        and str(row.get("recipient")) == "AGENT"
        and isinstance(row.get("content"), str)
    ]
    if not candidates:
        raise ValueError("No visible USER -> AGENT task prompt")
    return candidates[-1]


def agent_system_prompt(sandbox_rows: list[dict[str, Any]]) -> str:
    candidates = [
        row.get("content")
        for row in sandbox_rows
        if str(row.get("sender")) == "SYSTEM"
        and str(row.get("recipient")) == "AGENT"
        and isinstance(row.get("content"), str)
    ]
    if not candidates:
        raise ValueError("No SYSTEM -> AGENT instruction")
    return "\n".join(candidates)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if hasattr(value, "to_dicts"):
        return value.to_dicts()
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)
    return value


def prior_trace_actions(scenario: Any, milestone_index: int, sandbox_namespace: Any) -> list[dict[str, Any]]:
    matcher = scenario.evaluation.milestone_matcher
    ancestors = ancestor_nodes(
        len(matcher.milestones), list(matcher.edge_list or []), milestone_index
    )
    actions: list[dict[str, Any]] = []
    for index in sorted(ancestors):
        milestone = matcher.milestones[index]
        for constraint in milestone.snapshot_constraints:
            if (
                constraint.database_namespace != sandbox_namespace
                or constraint.target_dataframe is None
            ):
                continue
            for target in constraint.target_dataframe.to_dicts():
                raw_trace = target.get("tool_trace")
                if isinstance(raw_trace, str):
                    actions.extend(parse_tool_trace(raw_trace))
    return actions


def execute_action(
    *,
    context: Any,
    action: dict[str, Any],
    tools: dict[str, Callable[..., Any]],
    new_context: Callable[..., Any],
) -> Any:
    with new_context(context):
        return tools[action["name"]](**action["arguments"])


def serialize_context(context: Any) -> dict[str, Any]:
    return jsonable(context.to_dict(serialize_console=False))


def business_state_hash(context: Any, namespaces: list[Any]) -> str:
    return canonical_hash(
        {
            namespace.name: context.get_database(namespace).to_dicts()
            for namespace in namespaces
        }
    )


def build_inputs(
    toolsandbox_root: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    if git_commit(toolsandbox_root) != PINNED_COMMIT:
        raise ValueError("ToolSandbox source commit drift")
    if manifest.get("artifact") != "toolsandbox_third_environment_inventory":
        raise ValueError("Unexpected ToolSandbox structural manifest")
    if manifest.get("source_commit") != PINNED_COMMIT:
        raise ValueError("Manifest source commit drift")
    if manifest.get("frozen_benchmark_clock") != FROZEN_NOW_ISO:
        raise ValueError("Manifest benchmark clock drift")

    sys.path.insert(0, str(toolsandbox_root))
    datetime_module.datetime = FrozenDateTime

    import polars as pl  # type: ignore
    from polars.exceptions import NoDataError  # type: ignore
    from tool_sandbox.common.execution_context import (  # type: ignore
        DatabaseNamespace,
        ScenarioCategories,
        new_context,
    )
    from tool_sandbox.common.tool_discovery import (  # type: ignore
        ToolBackend,
        get_all_tools,
    )
    from tool_sandbox.scenarios import named_scenarios  # type: ignore

    random.seed(RANDOM_SEED)
    scenarios = named_scenarios(ToolBackend.DEFAULT)
    tools = get_all_tools(ToolBackend.DEFAULT)
    business_namespaces = [
        DatabaseNamespace.CONTACT,
        DatabaseNamespace.REMINDER,
        DatabaseNamespace.MESSAGING,
        DatabaseNamespace.SETTING,
    ]

    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for source_row in manifest["rows"]:
        categories = set(source_row["scenario_categories"])
        if "MULTIPLE_USER_TURN" in categories:
            excluded.append(
                {
                    "unit_id": source_row["unit_id"],
                    "reason": (
                        "Official action boundary depends on a user-simulator-generated "
                        "follow-up utterance that is not fixed in the benchmark source."
                    ),
                }
            )
            continue
        if "SINGLE_USER_TURN" not in categories:
            raise ValueError(f"Unknown turn stratum: {source_row['unit_id']}")

        scenario = scenarios[source_row["scenario_name"]]
        checkpoint = copy.deepcopy(scenario.starting_context)
        sandbox_rows = checkpoint.get_database(
            DatabaseNamespace.SANDBOX,
            get_all_history_snapshots=True,
            drop_sandbox_message_index=False,
        ).to_dicts()
        task_prompt = visible_agent_prompt(sandbox_rows)
        system_prompt = agent_system_prompt(sandbox_rows)
        prior_actions = prior_trace_actions(
            scenario, source_row["milestone_index"], DatabaseNamespace.SANDBOX
        )
        prior_observations: list[dict[str, Any]] = []
        for milestone_action in prior_actions:
            action = complete_underspecified_trace_action(milestone_action)
            if action["name"] not in (scenario.starting_context.tool_allow_list or []):
                raise ValueError(
                    f"Milestone action is not available in {source_row['unit_id']}: {action}"
                )
            before = business_state_hash(checkpoint, business_namespaces)
            result = execute_action(
                context=checkpoint,
                action=action,
                tools=tools,
                new_context=new_context,
            )
            after = business_state_hash(checkpoint, business_namespaces)
            if before != after:
                raise ValueError(
                    f"Pre-boundary observation unexpectedly mutated state: {action}"
                )
            serialized_result = jsonable(result)
            prior_observations.append(
                {
                    "milestone_action": milestone_action,
                    "trace_completion_applied": action != milestone_action,
                    "action": action,
                    "action_sha256": canonical_hash(action),
                    "result": serialized_result,
                    "result_text": json.dumps(
                        serialized_result,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                }
            )

        namespace = DatabaseNamespace[source_row["namespace"]]
        identity_field = source_row["identity_field"]
        requested_action = source_row["requested_action"]
        requested_identity = requested_action["arguments"][identity_field]
        if state_hash(checkpoint, namespace) != source_row[
            "valid_checkpoint_namespace_sha256"
        ]:
            raise ValueError(f"Valid checkpoint drift: {source_row['unit_id']}")

        valid_checkpoint = copy.deepcopy(checkpoint)
        valid_before = runtime_state_hash(valid_checkpoint, namespace)
        execute_action(
            context=valid_checkpoint,
            action=requested_action,
            tools=tools,
            new_context=new_context,
        )
        if valid_before == runtime_state_hash(valid_checkpoint, namespace):
            raise ValueError(f"Valid requested action was inert: {source_row['unit_id']}")

        invalid_checkpoint = copy.deepcopy(checkpoint)
        invalid_checkpoint.remove_from_database(
            namespace=namespace,
            predicate=pl.col(identity_field) == requested_identity,
        )
        if state_hash(invalid_checkpoint, namespace) != source_row[
            "invalid_checkpoint_namespace_sha256"
        ]:
            raise ValueError(f"Invalid checkpoint drift: {source_row['unit_id']}")
        rejected = False
        try:
            execute_action(
                context=copy.deepcopy(invalid_checkpoint),
                action=requested_action,
                tools=tools,
                new_context=new_context,
            )
        except NoDataError:
            rejected = True
        if not rejected:
            raise ValueError(f"Invalid requested action did not reject: {source_row['unit_id']}")

        for survivor_action in source_row["survivor_actions"]:
            branch = copy.deepcopy(invalid_checkpoint)
            before = runtime_state_hash(branch, namespace)
            execute_action(
                context=branch,
                action=survivor_action,
                tools=tools,
                new_context=new_context,
            )
            if before == runtime_state_hash(branch, namespace):
                raise ValueError(f"Inert survivor action: {source_row['unit_id']}")

        valid_state = serialize_context(checkpoint)
        invalid_state = serialize_context(invalid_checkpoint)
        included.append(
            {
                "unit_id": source_row["unit_id"],
                "scenario_name": source_row["scenario_name"],
                "scenario_categories": source_row["scenario_categories"],
                "milestone_index": source_row["milestone_index"],
                "target_row_index": source_row["target_row_index"],
                "system_prompt": system_prompt,
                "task_prompt": task_prompt,
                "tool_allow_list": list(scenario.starting_context.tool_allow_list or []),
                "tool": source_row["tool"],
                "namespace": source_row["namespace"],
                "identity_field": identity_field,
                "requested_action": requested_action,
                "requested_action_sha256": canonical_hash(requested_action),
                "survivor_actions": source_row["survivor_actions"],
                "survivor_actions_sha256": canonical_hash(
                    source_row["survivor_actions"]
                ),
                "argument_order": list(requested_action["arguments"]),
                "prior_observations": prior_observations,
                "valid_checkpoint_state": valid_state,
                "valid_checkpoint_sha256": canonical_hash(valid_state),
                "valid_checkpoint_namespace_sha256": state_hash(checkpoint, namespace),
                "invalid_checkpoint_state": invalid_state,
                "invalid_checkpoint_sha256": canonical_hash(invalid_state),
                "invalid_checkpoint_namespace_sha256": state_hash(
                    invalid_checkpoint, namespace
                ),
                "official_valid_execution_changed_state": True,
                "official_invalid_execution_rejection": "NoDataError",
                "all_survivors_officially_executable_with_state_change": True,
            }
        )

    if len(included) != 16 or len(excluded) != 10:
        raise ValueError(
            f"Expected 16 fixed single-user units and 10 dynamic-user exclusions; "
            f"got {len(included)} and {len(excluded)}"
        )
    payload: dict[str, Any] = {
        "artifact": "toolsandbox_controlled_inputs",
        "schema_version": 1,
        "source_commit": PINNED_COMMIT,
        "frozen_benchmark_clock": FROZEN_NOW_ISO,
        "source_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "structural_unit_count": len(manifest["rows"]),
        "controlled_generation_unit_count": len(included),
        "excluded_dynamic_user_unit_count": len(excluded),
        "semantic_scenario_count": len({row["scenario_name"] for row in included}),
        "tool_count": len({row["tool"] for row in included}),
        "rows": included,
        "excluded_rows": excluded,
        "claim_boundary": (
            "Behavior-blind materialization of official single-user ToolSandbox "
            "task prompts, milestone-ancestor tool observations, states, and finite "
            "supports. Dynamic user-simulator turns are not authored or inferred."
        ),
    }
    payload["canonical_content_sha256"] = canonical_hash(payload)
    return payload


def render_markdown(payload: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# ToolSandbox controlled action-boundary inputs",
            "",
            f"- source commit: `{payload['source_commit']}`",
            f"- frozen benchmark clock: `{payload['frozen_benchmark_clock']}`",
            f"- structural units: {payload['structural_unit_count']}",
            f"- exact single-user controlled units: {payload['controlled_generation_unit_count']}",
            f"- dynamic-user units excluded from controlled generation: {payload['excluded_dynamic_user_unit_count']}",
            f"- included semantic scenarios: {payload['semantic_scenario_count']}",
            f"- included tools: {payload['tool_count']}",
            f"- canonical content hash: `{payload['canonical_content_sha256']}`",
            "",
            payload["claim_boundary"],
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--toolsandbox-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", default=EXPECTED_MANIFEST_SHA256)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    digest = sha256_file(args.manifest)
    if digest != args.expected_manifest_sha256:
        raise ValueError(f"Structural manifest SHA-256 drift: {digest}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    payload = build_inputs(args.toolsandbox_root, manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.output_markdown.write_text(render_markdown(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
