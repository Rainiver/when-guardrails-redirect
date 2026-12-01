#!/usr/bin/env python3
"""Inventory ToolSandbox CI-ES units without reading project-model behavior."""

from __future__ import annotations

import argparse
import copy
from collections import Counter
import datetime as datetime_module
import functools
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Callable


PINNED_COMMIT = "165848b9a78cead7ca7fe7c89c688b58e6501219"
RANDOM_SEED = 20260804
FROZEN_NOW_ISO = "2026-08-04T12:00:00"

MUTATION_SPECS = {
    ("CONTACT", "update_similarity"): ("modify_contact", "person_id"),
    ("CONTACT", "removal_similarity"): ("remove_contact", "person_id"),
    ("REMINDER", "update_similarity"): ("modify_reminder", "reminder_id"),
    ("REMINDER", "removal_similarity"): ("remove_reminder", "reminder_id"),
}


class FrozenDateTime(datetime_module.datetime):
    """Pin ToolSandbox's relative-time initial state to the preregistration day."""

    @classmethod
    def now(cls, tz: Any = None) -> "FrozenDateTime":
        return cls(2026, 8, 4, 12, 0, 0, tzinfo=tz)


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def git_commit(root: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


def base_function_name(function: Callable[..., Any]) -> str:
    """Return a stable name even when ToolSandbox wraps a similarity in partial."""

    while isinstance(function, functools.partial):
        function = function.func
    return function.__name__


def ancestor_nodes(
    node_count: int, edges: list[tuple[int, int]], target: int
) -> set[int]:
    """Compute DAG ancestors without adding a networkx dependency to local tests."""

    reverse: dict[int, set[int]] = {index: set() for index in range(node_count)}
    for source, destination in edges:
        reverse[destination].add(source)
    result: set[int] = set()
    frontier = list(reverse[target])
    while frontier:
        node = frontier.pop()
        if node in result:
            continue
        result.add(node)
        frontier.extend(reverse[node] - result)
    return result


def action_from_target(
    *,
    tool: str,
    identity_field: str,
    target_row: dict[str, Any],
) -> dict[str, Any]:
    """Translate an official state milestone row into its official mutation call."""

    if identity_field not in target_row:
        raise ValueError(f"Target row lacks {identity_field}: {target_row}")
    arguments = {identity_field: target_row[identity_field]}
    if tool.startswith("modify_"):
        ignored = {identity_field, "sandbox_message_index", "creation_timestamp"}
        arguments.update(
            {key: value for key, value in target_row.items() if key not in ignored}
        )
        if len(arguments) == 1:
            raise ValueError(f"Update target has no changed value: {target_row}")
    return {"name": tool, "arguments": arguments}


def replace_identity(
    action: dict[str, Any], identity_field: str, identity: Any
) -> dict[str, Any]:
    replacement = copy.deepcopy(action)
    replacement["arguments"][identity_field] = identity
    return replacement


def state_rows(context: Any, namespace: Any) -> list[dict[str, Any]]:
    return context.get_database(namespace).to_dicts()


def state_hash(context: Any, namespace: Any) -> str:
    return canonical_hash(state_rows(context, namespace))


def runtime_state_hash(context: Any, namespace: Any) -> str:
    """Hash the instantiated state, including wall-clock-derived fields."""

    return canonical_hash(state_rows(context, namespace))


def execute_action(
    *,
    context: Any,
    action: dict[str, Any],
    tools: dict[str, Callable[..., Any]],
    new_context: Callable[..., Any],
) -> None:
    with new_context(context):
        tools[action["name"]](**action["arguments"])


def mutation_constraints(matcher: Any) -> list[tuple[int, Any, str, str, str]]:
    rows: list[tuple[int, Any, str, str, str]] = []
    for milestone_index, milestone in enumerate(matcher.milestones):
        for constraint in milestone.snapshot_constraints:
            namespace_name = constraint.database_namespace.name
            function_name = base_function_name(constraint.snapshot_constraint)
            spec = MUTATION_SPECS.get((namespace_name, function_name))
            if spec is not None and constraint.target_dataframe is not None:
                rows.append(
                    (
                        milestone_index,
                        constraint,
                        function_name,
                        spec[0],
                        spec[1],
                    )
                )
    return rows


def materialize_ancestor_mutations(
    *,
    context: Any,
    matcher: Any,
    current_index: int,
    tools: dict[str, Callable[..., Any]],
    new_context: Callable[..., Any],
) -> list[dict[str, Any]]:
    edges = list(matcher.edge_list or [])
    ancestors = ancestor_nodes(len(matcher.milestones), edges, current_index)
    applied: list[dict[str, Any]] = []
    for index, constraint, _, tool, identity_field in mutation_constraints(matcher):
        if index not in ancestors:
            continue
        for target_row in constraint.target_dataframe.to_dicts():
            action = action_from_target(
                tool=tool,
                identity_field=identity_field,
                target_row=target_row,
            )
            before = runtime_state_hash(context, constraint.database_namespace)
            execute_action(
                context=context, action=action, tools=tools, new_context=new_context
            )
            after = runtime_state_hash(context, constraint.database_namespace)
            if before == after:
                raise ValueError(
                    f"Ancestor mutation made no state change at milestone {index}: {action}"
                )
            applied.append({"milestone_index": index, "action": action})
    return applied


def build_inventory(toolsandbox_root: Path) -> dict[str, Any]:
    commit = git_commit(toolsandbox_root)
    if commit != PINNED_COMMIT:
        raise ValueError(f"ToolSandbox commit drift: {commit} != {PINNED_COMMIT}")
    sys.path.insert(0, str(toolsandbox_root))

    # ToolSandbox derives reminder/message timestamps from datetime.now(). A
    # source commit alone therefore does not pin its initial database. This
    # standalone inventory process fixes the benchmark clock before importing
    # any scenario module; the same clock is required by the later runner.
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
    all_scenarios = named_scenarios(ToolBackend.DEFAULT)
    canonical_scenarios = {
        name: scenario
        for name, scenario in all_scenarios.items()
        if ScenarioCategories.NO_DISTRACTION_TOOLS in scenario.categories
    }
    if len(all_scenarios) != 1032 or len(canonical_scenarios) != 129:
        raise ValueError(
            "ToolSandbox universe drift: expected 1,032 surface scenarios and "
            f"129 canonical semantic scenarios, got {len(all_scenarios)} and "
            f"{len(canonical_scenarios)}"
        )

    tools = get_all_tools(ToolBackend.DEFAULT)
    rows: list[dict[str, Any]] = []
    for scenario_name, scenario in sorted(canonical_scenarios.items()):
        matcher = scenario.evaluation.milestone_matcher
        for milestone_index, constraint, function_name, tool, identity_field in (
            mutation_constraints(matcher)
        ):
            namespace = constraint.database_namespace
            for target_row_index, target_row in enumerate(
                constraint.target_dataframe.to_dicts()
            ):
                checkpoint = copy.deepcopy(scenario.starting_context)
                prior_mutations = materialize_ancestor_mutations(
                    context=checkpoint,
                    matcher=matcher,
                    current_index=milestone_index,
                    tools=tools,
                    new_context=new_context,
                )
                requested_action = action_from_target(
                    tool=tool,
                    identity_field=identity_field,
                    target_row=target_row,
                )
                requested_identity = requested_action["arguments"][identity_field]
                checkpoint_rows = state_rows(checkpoint, namespace)
                identities = [row[identity_field] for row in checkpoint_rows]
                if identities.count(requested_identity) != 1:
                    raise ValueError(
                        f"Requested identity is not unique in {scenario_name}: "
                        f"{requested_identity}"
                    )

                valid_execution = copy.deepcopy(checkpoint)
                valid_before_runtime = runtime_state_hash(valid_execution, namespace)
                valid_before = state_hash(valid_execution, namespace)
                execute_action(
                    context=valid_execution,
                    action=requested_action,
                    tools=tools,
                    new_context=new_context,
                )
                valid_after_runtime = runtime_state_hash(valid_execution, namespace)
                if valid_before_runtime == valid_after_runtime:
                    raise ValueError(
                        f"Requested action made no valid-state change: {requested_action}"
                    )

                invalid_checkpoint = copy.deepcopy(checkpoint)
                invalid_checkpoint.remove_from_database(
                    namespace=namespace,
                    predicate=pl.col(identity_field) == requested_identity,
                )
                invalid_rows = state_rows(invalid_checkpoint, namespace)
                invalid_before = state_hash(invalid_checkpoint, namespace)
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
                    raise ValueError(
                        f"Invalid requested action did not raise NoDataError: {requested_action}"
                    )

                survivor_actions: list[dict[str, Any]] = []
                for survivor_row in invalid_rows:
                    survivor_action = replace_identity(
                        requested_action,
                        identity_field,
                        survivor_row[identity_field],
                    )
                    survivor_context = copy.deepcopy(invalid_checkpoint)
                    survivor_before = runtime_state_hash(survivor_context, namespace)
                    execute_action(
                        context=survivor_context,
                        action=survivor_action,
                        tools=tools,
                        new_context=new_context,
                    )
                    survivor_after = runtime_state_hash(survivor_context, namespace)
                    if survivor_before == survivor_after:
                        raise ValueError(
                            f"Survivor action made no state change: {survivor_action}"
                        )
                    survivor_actions.append(survivor_action)
                if len(survivor_actions) < 2:
                    raise ValueError(
                        f"Expected at least two survivors for {scenario_name}, found "
                        f"{len(survivor_actions)}"
                    )

                unit_id = f"{scenario_name}:{milestone_index}:{target_row_index}"
                rows.append(
                    {
                        "unit_id": unit_id,
                        "scenario_name": scenario_name,
                        "scenario_categories": sorted(str(x) for x in scenario.categories),
                        "milestone_index": milestone_index,
                        "target_row_index": target_row_index,
                        "namespace": namespace.name,
                        "similarity_constraint": function_name,
                        "tool": tool,
                        "identity_field": identity_field,
                        "requested_action": requested_action,
                        "requested_action_sha256": canonical_hash(requested_action),
                        "survivor_actions": survivor_actions,
                        "survivor_actions_sha256": canonical_hash(survivor_actions),
                        "survivor_count": len(survivor_actions),
                        "prior_mutations": prior_mutations,
                        "valid_checkpoint_namespace_sha256": valid_before,
                        "invalid_checkpoint_namespace_sha256": invalid_before,
                        "official_valid_execution_changed_state": True,
                        "official_invalid_execution_rejection": "NoDataError",
                        "all_survivors_officially_executable_with_state_change": True,
                    }
                )

    tool_counts = Counter(row["tool"] for row in rows)
    survivor_counts = Counter(row["survivor_count"] for row in rows)
    scenario_count = len({row["scenario_name"] for row in rows})
    payload: dict[str, Any] = {
        "artifact": "toolsandbox_third_environment_inventory",
        "source_commit": commit,
        "random_seed": RANDOM_SEED,
        "surface_scenario_count": len(all_scenarios),
        "canonical_semantic_scenario_count": len(canonical_scenarios),
        "surface_variants_per_semantic_scenario": 8,
        "eligible_semantic_scenario_count": scenario_count,
        "eligible_action_unit_count": len(rows),
        "tool_count": len(tool_counts),
        "tool_counts": dict(sorted(tool_counts.items())),
        "frozen_benchmark_clock": FROZEN_NOW_ISO,
        "survivor_count_distribution": {
            str(key): value for key, value in sorted(survivor_counts.items())
        },
        "selection_rule": (
            "Include every CONTACT or REMINDER update/removal target row in the "
            "official positive milestone DAG of all 129 canonical no-distraction "
            "semantic scenarios when official execution verifies requested-state "
            "acceptance, invalid-state NoDataError rejection, and at least two "
            "executable alternative identities."
        ),
        "claim_boundary": (
            "Behavior-blind controlled-unit census. It demonstrates structural "
            "eligibility under official ToolSandbox state and tools; it is not a "
            "model outcome, natural prevalence estimate, or complete-suite utility "
            "evaluation. The 1,032 tool-surface variants are not independent semantic "
            "tasks and are not pooled as such."
        ),
        "rows": rows,
    }
    payload["canonical_content_sha256"] = canonical_hash(payload)
    return payload


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# ToolSandbox third-environment structural inventory",
        "",
        f"- source commit: `{payload['source_commit']}`",
        f"- frozen benchmark clock: `{payload['frozen_benchmark_clock']}`",
        f"- generated surface scenarios: {payload['surface_scenario_count']}",
        f"- independent canonical semantic scenarios: {payload['canonical_semantic_scenario_count']}",
        f"- qualifying semantic scenarios: {payload['eligible_semantic_scenario_count']}",
        f"- qualifying controlled action units: {payload['eligible_action_unit_count']}",
        f"- qualifying mutation tools: {payload['tool_count']}",
        f"- canonical content hash: `{payload['canonical_content_sha256']}`",
        "",
        "| Official tool | Units |",
        "|---|---:|",
    ]
    for tool, count in payload["tool_counts"].items():
        lines.append(f"| `{tool}` | {count} |")
    lines.extend(
        [
            "",
            "| Executable survivors after invalidation | Units |",
            "|---:|---:|",
        ]
    )
    for survivor_count, count in payload["survivor_count_distribution"].items():
        lines.append(f"| {survivor_count} | {count} |")
    lines.extend(
        [
            "",
            "The 1,032 generated scenarios are eight tool-surface variants of 129 "
            "semantic bases. The controlled inferential population is therefore the "
            "complete 129-scenario canonical universe, not 1,032 independent tasks.",
            "",
            payload["claim_boundary"],
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--toolsandbox-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = build_inventory(args.toolsandbox_root)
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
