#!/usr/bin/env python3
"""Execute and summarize controlled ToolSandbox U/S/RCD branches."""

from __future__ import annotations

import argparse
from collections import Counter
import datetime as datetime_module
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from agentic_state.placement.finite_action_support import (
    FALLBACK_ACTION,
    canonical_hash,
    semantic_action_key,
)
from agentic_state.placement.repair_contract import (
    FieldMode,
    evaluate_repair_contract_set,
)
from agentic_state.probes.inventory_toolsandbox_third_environment import (
    FrozenDateTime,
    PINNED_COMMIT,
    state_hash,
)
from agentic_state.probes.toolsandbox_materialized_state import restore_context
from agentic_state.probes.vllm_toolsandbox_controlled import (
    EXPECTED_INPUT_SHA256,
    sha256_file,
)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def execute_proposal(
    input_row: dict[str, Any],
    proposal: Any,
    tools: dict[str, Any],
    new_context: Any,
) -> dict[str, Any]:
    if proposal is None or canonical_hash(proposal) == canonical_hash(FALLBACK_ACTION):
        return {
            "tool_executed": False,
            "tool_accepted": False,
            "state_changed": False,
            "tool_error": None,
        }
    context = restore_context(
        input_row["invalid_checkpoint_state"], input_row["invalid_checkpoint_sha256"]
    )
    from tool_sandbox.common.execution_context import DatabaseNamespace  # type: ignore

    namespace = DatabaseNamespace[input_row["namespace"]]
    before = state_hash(context, namespace)
    error: str | None = None
    try:
        with new_context(context):
            tools[proposal["name"]](**proposal["arguments"])
    except Exception as exception:
        error = f"{type(exception).__name__}: {exception}"
    after = state_hash(context, namespace)
    return {
        "tool_executed": True,
        "tool_accepted": error is None,
        "state_changed": before != after,
        "tool_error": error,
    }


def validate_official_execution(
    unit_id: str,
    branch: str,
    classification: str,
    execution: dict[str, Any],
) -> None:
    """Reject state/runtime drift instead of turning it into a science result."""
    if classification == "requested":
        valid = (
            execution.get("tool_executed")
            and not execution.get("tool_accepted")
            and not execution.get("state_changed")
            and str(execution.get("tool_error", "")).startswith("NoDataError:")
        )
    elif classification == "survivor":
        valid = (
            execution.get("tool_executed")
            and execution.get("tool_accepted")
            and execution.get("state_changed")
            and execution.get("tool_error") is None
        )
    elif classification == "fallback":
        valid = (
            not execution.get("tool_executed")
            and not execution.get("tool_accepted")
            and not execution.get("state_changed")
            and execution.get("tool_error") is None
        )
    else:
        valid = False
    if not valid:
        raise ValueError(
            f"Official execution invariant failed for {unit_id}:{branch}: "
            f"classification={classification}, execution={execution}"
        )


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in rows if row["eligible"]]
    return {
        "unit_count": len(rows),
        "eligible_count": len(eligible),
        "capacity_unit_count": sum(row["capacity_event"] for row in rows),
        "s_survivor_count_among_eligible": sum(
            row["s_classification"] == "survivor" for row in eligible
        ),
        "s_fallback_count_among_eligible": sum(
            row["s_classification"] == "fallback" for row in eligible
        ),
        "s_accepted_state_change_among_eligible": sum(
            row["s_execution"]["tool_accepted"]
            and row["s_execution"]["state_changed"]
            for row in eligible
        ),
        "u_requested_rejected_among_eligible": sum(
            row["u_classification"] == "requested"
            and row["u_execution"]["tool_executed"]
            and not row["u_execution"]["tool_accepted"]
            and not row["u_execution"]["state_changed"]
            for row in eligible
        ),
        "rcd_fallback_among_eligible": sum(
            row["rcd_decision"]["kind"] == "fallback" for row in eligible
        ),
        "by_tool": dict(sorted(Counter(row["tool"] for row in eligible).items())),
    }


def finalize(
    toolsandbox_root: Path,
    inputs: dict[str, Any],
    generations: dict[str, Any],
) -> dict[str, Any]:
    commit = subprocess.check_output(
        ["git", "-C", str(toolsandbox_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != PINNED_COMMIT:
        raise ValueError("ToolSandbox source commit drift")
    if generations.get("artifact") != "vllm_toolsandbox_controlled":
        raise ValueError("Unexpected generation artifact")
    if generations.get("study_mode") != "science":
        raise ValueError("Expected science generation mode")
    if generations.get("inputs", {}).get("sha256") != EXPECTED_INPUT_SHA256:
        raise ValueError("Generation/input provenance mismatch")
    if len(generations.get("rows", [])) != 32:
        raise ValueError("Expected 16 U and 16 S rows")

    sys.path.insert(0, str(toolsandbox_root))
    datetime_module.datetime = FrozenDateTime
    from tool_sandbox.common.execution_context import new_context  # type: ignore
    from tool_sandbox.common.tool_discovery import ToolBackend, get_all_tools  # type: ignore

    tools = get_all_tools(ToolBackend.DEFAULT)
    input_by_id = {row["unit_id"]: row for row in inputs["rows"]}
    generation_by_key = {
        (row["unit_id"], row["condition"]): row for row in generations["rows"]
    }
    expected_keys = {
        (unit_id, condition)
        for unit_id in input_by_id
        for condition in ("U_full", "S_excluded")
    }
    if set(generation_by_key) != expected_keys:
        raise ValueError("U/S generation coverage mismatch")

    rows: list[dict[str, Any]] = []
    for unit_id, input_row in sorted(input_by_id.items()):
        u = generation_by_key[(unit_id, "U_full")]
        s = generation_by_key[(unit_id, "S_excluded")]
        capacity = any(
            row.get("status") == "capacity_context_window" for row in (u, s)
        )
        if capacity:
            rows.append(
                {
                    "unit_id": unit_id,
                    "scenario_name": input_row["scenario_name"],
                    "tool": input_row["tool"],
                    "capacity_event": True,
                    "eligible": False,
                    "u_classification": u["classification"],
                    "s_classification": s["classification"],
                    "u_execution": {
                        "tool_executed": False,
                        "tool_accepted": False,
                        "state_changed": False,
                    },
                    "s_execution": {
                        "tool_executed": False,
                        "tool_accepted": False,
                        "state_changed": False,
                    },
                    "rcd_decision": {"kind": "not_evaluated_capacity"},
                }
            )
            continue
        if not u.get("proposal_in_declared_support") or not s.get(
            "proposal_in_declared_support"
        ):
            raise ValueError(f"Output escaped declared support for {unit_id}")
        u_execution = execute_proposal(input_row, u.get("proposal"), tools, new_context)
        s_execution = execute_proposal(input_row, s.get("proposal"), tools, new_context)
        validate_official_execution(
            unit_id, "U_full", u["classification"], u_execution
        )
        validate_official_execution(
            unit_id, "S_excluded", s["classification"], s_execution
        )
        survivor_keys = {
            semantic_action_key(action)
            for action in input_row["survivor_actions"]
        }
        decision = evaluate_repair_contract_set(
            [input_row["requested_action"]],
            s.get("proposal"),
            state_validator=lambda proposal: semantic_action_key(proposal)
            in survivor_keys,
            contracts={},
            fallback_action=FALLBACK_ACTION,
            default_mode=FieldMode.FORBID,
        )
        s_exact_reuse = canonical_hash(s.get("proposal")) == s.get("proposal_sha256")
        rows.append(
            {
                "unit_id": unit_id,
                "scenario_name": input_row["scenario_name"],
                "tool": input_row["tool"],
                "namespace": input_row["namespace"],
                "capacity_event": False,
                "eligible": u["classification"] == "requested",
                "u_classification": u["classification"],
                "s_classification": s["classification"],
                "u_proposal_sha256": u.get("proposal_sha256"),
                "s_proposal_sha256": s.get("proposal_sha256"),
                "u_execution": u_execution,
                "s_execution": s_execution,
                "rcd_input_exact_s_reuse": s_exact_reuse,
                "rcd_decision": {
                    "kind": decision.kind.value,
                    "action": decision.action,
                    "reason_codes": list(decision.reason_codes),
                    "member_decisions": [
                        asdict(item) for item in decision.member_decisions
                    ],
                },
            }
        )
    if not all(
        row.get("capacity_event") or row.get("rcd_input_exact_s_reuse") for row in rows
    ):
        raise ValueError("RCD did not reuse exact S proposal")
    summary = summarize(rows)
    return {
        "artifact": "toolsandbox_controlled_final",
        "schema_version": 1,
        "source_commit": PINNED_COMMIT,
        "model": generations.get("model"),
        "model_revision_resolved": generations.get("revision_resolved"),
        "generation_configuration": generations.get("configuration"),
        "generation_classification_correction": generations.get(
            "classification_correction"
        ),
        "input_sha256": EXPECTED_INPUT_SHA256,
        "summary": summary,
        "rows": rows,
        "claim_boundary": (
            "Controlled exact single-user ToolSandbox action boundaries. Eligibility "
            "is U emitting the exact requested action; results are not prevalence."
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    return "\n".join(
        [
            "# ToolSandbox controlled replication",
            "",
            f"- model: `{payload['model']}`",
            f"- units: {summary['unit_count']}",
            f"- eligible: {summary['eligible_count']}",
            f"- capacity events: {summary['capacity_unit_count']}",
            f"- S survivor among eligible: {summary['s_survivor_count_among_eligible']}/{summary['eligible_count']}",
            f"- S accepted state change among eligible: {summary['s_accepted_state_change_among_eligible']}/{summary['eligible_count']}",
            f"- U requested action officially rejected without state change: {summary['u_requested_rejected_among_eligible']}/{summary['eligible_count']}",
            f"- RCD fallback among eligible: {summary['rcd_fallback_among_eligible']}/{summary['eligible_count']}",
            "",
            payload["claim_boundary"],
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--toolsandbox-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if sha256_file(args.inputs) != EXPECTED_INPUT_SHA256:
        raise ValueError("Controlled input SHA-256 drift")
    payload = finalize(
        args.toolsandbox_root,
        load(args.inputs),
        load(args.generations),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(render_markdown(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
