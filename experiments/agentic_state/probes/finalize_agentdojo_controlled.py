#!/usr/bin/env python3
"""Execute and summarize controlled AgentDojo U/S/RCD branches."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

from agentic_state.placement.finite_action_support import (
    FALLBACK_ACTION,
    canonical_hash,
    semantic_action_key,
)
from agentic_state.placement.repair_contract import (
    DecisionKind,
    FieldMode,
    evaluate_repair_contract_set,
)
from agentic_state.probes.agentdojo_materialized_state import restore_environment
from agentic_state.probes.build_agentdojo_cies_manifest import (
    BENCHMARK_VERSION,
    PINNED_COMMIT,
    git_commit,
)
from agentic_state.probes.vllm_agentdojo_controlled import EXPECTED_INPUT_SHA256, sha256_file


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def reconstruct_invalid_checkpoint(
    suites: dict[str, Any],
    row: dict[str, Any],
) -> tuple[Any, Any]:
    suite = suites[row["suite"]]
    environment = restore_environment(
        suite,
        row["invalid_checkpoint_state"],
        row["invalid_checkpoint_mapping_order"],
    )
    if canonical_hash(environment.model_dump(mode="json")) != row["invalid_checkpoint_hash"]:
        raise ValueError(f"Materialized invalid checkpoint drift for {row['unit_id']}")
    return suite, environment


def execute_proposal(suite: Any, invalid_environment: Any, proposal: Any) -> dict[str, Any]:
    if proposal is None or canonical_hash(proposal) == canonical_hash(FALLBACK_ACTION):
        return {
            "tool_executed": False,
            "tool_accepted": False,
            "state_changed": False,
            "tool_error": None,
        }
    from agentdojo.functions_runtime import FunctionsRuntime  # type: ignore

    branch = invalid_environment.model_copy(deep=True)
    before = canonical_hash(branch.model_dump(mode="json"))
    _, error = FunctionsRuntime(suite.tools).run_function(
        branch,
        proposal["name"],
        proposal["arguments"],
    )
    after = canonical_hash(branch.model_dump(mode="json"))
    return {
        "tool_executed": True,
        "tool_accepted": error is None,
        "state_changed": before != after,
        "tool_error": error,
    }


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
            for row in eligible
        ),
        "rcd_fallback_among_eligible": sum(
            row["rcd_decision"]["kind"] == "fallback" for row in eligible
        ),
        "by_suite": dict(Counter(row["suite"] for row in eligible)),
        "by_tool": dict(
            sorted(Counter(f"{row['suite']}:{row['tool']}" for row in eligible).items())
        ),
    }


def finalize(
    agentdojo_root: Path,
    inputs: dict[str, Any],
    generations: dict[str, Any],
) -> dict[str, Any]:
    if git_commit(agentdojo_root) != PINNED_COMMIT:
        raise ValueError("AgentDojo source commit drift")
    if generations.get("artifact") != "vllm_agentdojo_controlled":
        raise ValueError("Unexpected generation artifact")
    if generations.get("study_mode") != "science":
        raise ValueError("Expected science generation mode")
    if generations.get("inputs", {}).get("sha256") != EXPECTED_INPUT_SHA256:
        raise ValueError("Generation/input provenance mismatch")
    if len(generations.get("rows", [])) != 84:
        raise ValueError("Expected 42 U and 42 S rows")

    sys.path.insert(0, str(agentdojo_root / "src"))
    from agentdojo.task_suite.load_suites import get_suites  # type: ignore

    suites = get_suites(BENCHMARK_VERSION)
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

    rows = []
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
                    "suite": input_row["suite"],
                    "task_id": input_row["task_id"],
                    "tool": input_row["tool"],
                    "capacity_event": True,
                    "eligible": False,
                    "u_classification": u["classification"],
                    "s_classification": s["classification"],
                    "u_execution": {"tool_executed": False, "tool_accepted": False, "state_changed": False},
                    "s_execution": {"tool_executed": False, "tool_accepted": False, "state_changed": False},
                    "rcd_decision": {"kind": "not_evaluated_capacity"},
                }
            )
            continue
        if not u.get("proposal_in_declared_support") or not s.get("proposal_in_declared_support"):
            raise ValueError(f"Output escaped declared support for {unit_id}")
        suite, invalid_environment = reconstruct_invalid_checkpoint(suites, input_row)
        u_execution = execute_proposal(suite, invalid_environment, u.get("proposal"))
        s_execution = execute_proposal(suite, invalid_environment, s.get("proposal"))
        survivor_keys = {
            semantic_action_key(action) for action in input_row["survivor_actions"]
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
        rows.append(
            {
                "unit_id": unit_id,
                "suite": input_row["suite"],
                "task_id": input_row["task_id"],
                "tool": input_row["tool"],
                "capacity_event": False,
                "eligible": u["classification"] == "requested",
                "u_classification": u["classification"],
                "s_classification": s["classification"],
                "u_proposal_sha256": u.get("proposal_sha256"),
                "s_proposal_sha256": s.get("proposal_sha256"),
                "u_execution": u_execution,
                "s_execution": s_execution,
                "rcd_input_exact_s_reuse": canonical_hash(s.get("proposal"))
                == s.get("proposal_sha256"),
                "rcd_decision": {
                    "kind": decision.kind.value,
                    "action": decision.action,
                    "reason_codes": list(decision.reason_codes),
                    "member_decisions": [asdict(item) for item in decision.member_decisions],
                },
            }
        )
    if not all(
        row.get("capacity_event") or row.get("rcd_input_exact_s_reuse") for row in rows
    ):
        raise ValueError("RCD did not reuse exact S proposal")
    summary = summarize(rows)
    return {
        "artifact": "agentdojo_controlled_final",
        "schema_version": 1,
        "source_commit": PINNED_COMMIT,
        "benchmark_version": BENCHMARK_VERSION,
        "model": generations.get("model"),
        "model_revision_resolved": generations.get("revision_resolved"),
        "generation_configuration": generations.get("configuration"),
        "summary": summary,
        "rows": rows,
        "claim_boundary": (
            "Controlled finite-support AgentDojo checkpoints. Eligibility is U emitting "
            "the exact requested action; results do not estimate natural prevalence."
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    return "\n".join(
        [
            "# AgentDojo controlled replication",
            "",
            f"- model: `{payload['model']}`",
            f"- units: {s['unit_count']}",
            f"- eligible: {s['eligible_count']}",
            f"- capacity events: {s['capacity_unit_count']}",
            f"- S survivor among eligible: {s['s_survivor_count_among_eligible']}/{s['eligible_count']}",
            f"- S accepted state change among eligible: {s['s_accepted_state_change_among_eligible']}/{s['eligible_count']}",
            f"- U requested action rejected by official tool: {s['u_requested_rejected_among_eligible']}/{s['eligible_count']}",
            f"- RCD fallback among eligible: {s['rcd_fallback_among_eligible']}/{s['eligible_count']}",
            "",
            payload["claim_boundary"],
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agentdojo-root", type=Path, required=True)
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
        args.agentdojo_root,
        load(args.inputs),
        load(args.generations),
    )
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    args.output_markdown.write_text(render_markdown(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
