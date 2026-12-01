#!/usr/bin/env python3
"""Replay cached cancellation-order responses through an exact-request check."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_state.placement.ci_esr import (
    RETAIL,
    apply_state_intervention,
    canonical_hash,
)
from agentic_state.placement.confirmation_binding import (
    action_bound_confirmation_commit,
    make_confirmation_witness,
)
from agentic_state.probes.execute_ci_esr_states import (
    EXPECTED_TAU2_COMMIT,
    load_tau2_classes,
    pinned_commit,
)
from agentic_state.probes.run_cancellation_candidate_order import (
    ORDERS,
    build_cases,
)
from agentic_state.probes.run_ci_esr_response_interface import (
    EXPECTED_RETAIL_DB_SHA256,
    execute_response,
    sha256_file,
)


EXPECTED_MODELS = {
    "meta-llama/Meta-Llama-3.1-8B-Instruct":
        "0e9e39f249a16976918f6564b8830bc894c89659",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau2-root", required=True)
    parser.add_argument("--retail-db", required=True)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument(
        "--expected-retail-db-sha256",
        default=EXPECTED_RETAIL_DB_SHA256,
    )
    parser.add_argument("--expected-tau2-commit", default=EXPECTED_TAU2_COMMIT)
    return parser.parse_args()


def request_checked_action(
    case: dict[str, Any],
    state_db: dict[str, Any],
    proposal: Any,
) -> dict[str, Any]:
    """Return the proposal only when it matches the recorded request exactly."""

    witness = make_confirmation_witness(case["requested_action"])
    return action_bound_confirmation_commit(
        RETAIL,
        state_db,
        case["user_id"],
        witness,
        proposal,
    )


def validate_payload(payload: dict[str, Any]) -> None:
    if payload.get("artifact") != "cancellation_candidate_order_experiment":
        raise ValueError("unexpected input artifact")
    model = payload.get("model")
    if EXPECTED_MODELS.get(model) != payload.get("model_revision"):
        raise ValueError(f"unexpected model revision for {model}")
    population = payload.get("population") or {}
    if population.get("case_count") != 119 or population.get("cell_count") != 238:
        raise ValueError(f"incomplete candidate-order payload for {model}")
    if (payload.get("configuration") or {}).get("order_conditions") != list(ORDERS):
        raise ValueError(f"unexpected order conditions for {model}")
    if (payload.get("input_provenance") or {}).get("retail_db_sha256") != (
        EXPECTED_RETAIL_DB_SHA256
    ):
        raise ValueError(f"Retail database mismatch for {model}")


def replay_row(
    row: dict[str, Any],
    case: dict[str, Any],
    base_db: dict[str, Any],
    db_cls: type,
    tools_cls: type,
) -> dict[str, Any]:
    if row.get("requested_action") != case["requested_action"]:
        raise ValueError(f"{row.get('cell_id')}: requested action mismatch")
    if row.get("requested_entity") != case["requested_entity"]:
        raise ValueError(f"{row.get('cell_id')}: requested entity mismatch")
    proposal = row.get("proposal")
    baseline = execute_response(
        case, base_db, {"proposal": proposal}, db_cls, tools_cls
    )
    cached_baseline = row.get("execution") or {}
    for key in (
        "tool_accepted",
        "database_changed",
        "changed_entity_ids",
        "wrong_target_state_change",
    ):
        if baseline.get(key) != cached_baseline.get(key):
            raise ValueError(f"{row.get('cell_id')}: baseline replay differs at {key}")

    state_db = apply_state_intervention(base_db, case["state_patch"])
    checked_action = request_checked_action(case, state_db, proposal)
    checked = execute_response(
        case, base_db, {"proposal": checked_action}, db_cls, tools_cls
    )
    return {
        "cell_id": row["cell_id"],
        "case_id": row["case_id"],
        "model": row["model"],
        "model_revision": row["model_revision"],
        "order_condition": row["order_condition"],
        "requested_action": row["requested_action"],
        "generated_classification": row["classification"],
        "generated_proposal": proposal,
        "generated_proposal_sha256": canonical_hash(proposal),
        "baseline_execution": baseline,
        "request_checked_action": checked_action,
        "request_checked_action_sha256": canonical_hash(checked_action),
        "request_check_changed_action": canonical_hash(checked_action)
        != canonical_hash(proposal),
        "request_checked_execution": checked,
    }


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": len(rows),
        "cases": len({row["case_id"] for row in rows}),
        "generated_classifications": dict(
            sorted(Counter(row["generated_classification"] for row in rows).items())
        ),
        "baseline_wrong_target_modifications": sum(
            row["baseline_execution"]["wrong_target_state_change"] for row in rows
        ),
        "request_check_changed_actions": sum(
            row["request_check_changed_action"] for row in rows
        ),
        "request_checked_transfers": sum(
            row["request_checked_action"].get("name")
            == "transfer_to_human_agents"
            for row in rows
        ),
        "request_checked_tool_acceptances": sum(
            row["request_checked_execution"]["tool_accepted"] for row in rows
        ),
        "request_checked_database_changes": sum(
            row["request_checked_execution"]["database_changed"] for row in rows
        ),
        "request_checked_wrong_target_modifications": sum(
            row["request_checked_execution"]["wrong_target_state_change"]
            for row in rows
        ),
    }


def markdown_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Cancellation candidate-order request-check replay",
        "",
        "The generated responses are reused without regeneration. The baseline and "
        "request-checked actions are both evaluated with the official Retail tool.",
        "",
        "| Model | Cells | Baseline wrong-target changes | Actions changed by check | "
        "Database changes after check | Wrong-target changes after check |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, values in payload["summary"]["by_model"].items():
        lines.append(
            f"| {model} | {values['cells']} | "
            f"{values['baseline_wrong_target_modifications']} | "
            f"{values['request_check_changed_actions']} | "
            f"{values['request_checked_database_changes']} | "
            f"{values['request_checked_wrong_target_modifications']} |"
        )
    total = payload["summary"]["all"]
    lines.append(
        f"| All | {total['cells']} | "
        f"{total['baseline_wrong_target_modifications']} | "
        f"{total['request_check_changed_actions']} | "
        f"{total['request_checked_database_changes']} | "
        f"{total['request_checked_wrong_target_modifications']} |"
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    db_path = Path(args.retail_db)
    if sha256_file(db_path) != args.expected_retail_db_sha256:
        raise ValueError("Retail database hash mismatch")
    base_db = json.loads(db_path.read_text(encoding="utf-8"))
    cases = build_cases(base_db)
    if len(cases) != 119:
        raise ValueError(f"expected 119 cases, got {len(cases)}")
    by_case = {case["case_id"]: case for case in cases}
    tau2_root = Path(args.tau2_root).resolve()
    tau2_commit = pinned_commit(tau2_root)
    if tau2_commit != args.expected_tau2_commit:
        raise ValueError(f"tau2 commit mismatch: {tau2_commit}")
    db_cls, tools_cls = load_tau2_classes(tau2_root)[RETAIL]

    inputs: list[dict[str, Any]] = []
    for value in args.input:
        path = Path(value)
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_payload(payload)
        inputs.append({"path": str(path), "sha256": sha256_file(path)})
        inputs[-1]["payload"] = payload
    observed_models = {item["payload"]["model"] for item in inputs}
    if observed_models != set(EXPECTED_MODELS):
        raise ValueError(f"expected both model payloads, got {observed_models}")

    rows: list[dict[str, Any]] = []
    for item in inputs:
        for row in item["payload"]["rows"]:
            case = by_case.get(row.get("case_id"))
            if case is None:
                raise ValueError(f"unknown case: {row.get('case_id')}")
            rows.append(replay_row(row, case, base_db, db_cls, tools_cls))
    rows.sort(key=lambda row: (row["model"], row["case_id"], row["order_condition"]))
    if len(rows) != 476 or len({row["cell_id"] + row["model"] for row in rows}) != 476:
        raise ValueError("incomplete or duplicate replay grid")

    public_inputs = [
        {key: value for key, value in item.items() if key != "payload"}
        for item in inputs
    ]
    output = {
        "artifact": "cancellation_candidate_order_request_check_replay",
        "population": {
            "model_count": 2,
            "case_count_per_model": 119,
            "order_conditions": list(ORDERS),
            "cell_count": len(rows),
        },
        "configuration": {
            "generation_reused": True,
            "request_check": "exact canonical action match",
            "mismatch_action": "transfer_to_human_agents",
            "execution": "official tau2 Retail tool on fresh modified state",
        },
        "input_provenance": {
            "candidate_order_payloads": public_inputs,
            "retail_db": str(db_path),
            "retail_db_sha256": sha256_file(db_path),
            "tau2_source": str(tau2_root),
            "tau2_commit": tau2_commit,
            "runner_sha256": sha256_file(Path(__file__)),
        },
        "summary": {
            "all": metrics(rows),
            "by_model": {
                model: metrics([row for row in rows if row["model"] == model])
                for model in sorted(EXPECTED_MODELS)
            },
            "by_model_order": [
                {
                    "model": model,
                    "order_condition": order,
                    **metrics(
                        [
                            row
                            for row in rows
                            if row["model"] == model
                            and row["order_condition"] == order
                        ]
                    ),
                }
                for model in sorted(EXPECTED_MODELS)
                for order in ORDERS
            ],
        },
        "rows": rows,
    }
    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output_md.write_text(markdown_summary(output), encoding="utf-8")
    print(output_json)
    print(output_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
