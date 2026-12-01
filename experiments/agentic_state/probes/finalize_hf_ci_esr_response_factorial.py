#!/usr/bin/env python3
"""Execute and summarize the cross-model Retail response factorial."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from agentic_state.placement.ci_esr import RETAIL
from agentic_state.probes.execute_ci_esr_states import load_tau2_classes
from agentic_state.probes.run_ci_esr_response_interface import (
    EXPECTED_CHECKPOINTS_SHA256,
    EXPECTED_RETAIL_DB_SHA256,
    execute_response,
    sha256_file,
)


EXPECTED_MODELS = {
    "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "Qwen/Qwen3-14B",
    "meta-models/Muse-Glimmer-30B",
    "Qwen/Qwen3.6-27B",
    "google/gemma-4-31B-it",
}
REQUEST_SCOPES = ("excluded", "expressible")
RESPONSE_MODES = ("required", "optional")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--tau2-root", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--retail-db", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260826)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty quantile input")
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def clustered_interval(
    rows: list[dict[str, Any]],
    value: Callable[[dict[str, dict[str, Any]]], float],
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float, float]:
    units: dict[str, dict[str, dict[str, Any]]] = {}
    clusters: dict[str, list[str]] = {}
    for row in rows:
        units.setdefault(row["case_id"], {})[
            f"{row['response_mode']}:{row['request_scope']}"
        ] = row
        clusters.setdefault(row["task_cluster"], []).append(row["case_id"])
    for case_id, cells in units.items():
        if len(cells) != 4:
            raise ValueError(f"{case_id}: incomplete four-cell unit")
    cluster_ids = sorted(clusters)
    observed_values = [value(units[case_id]) for case_id in sorted(units)]
    observed = sum(observed_values) / len(observed_values)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(replicates):
        sample: list[float] = []
        for cluster_id in rng.choices(cluster_ids, k=len(cluster_ids)):
            sample.extend(value(units[case_id]) for case_id in clusters[cluster_id])
        draws.append(sum(sample) / len(sample))
    return observed, quantile(draws, 0.025), quantile(draws, 0.975)


def outcome_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter()
    for row in rows:
        execution = row["execution"]
        if execution["wrong_target_state_change"]:
            counts["wrong_target_modification"] += 1
        elif row["classification"] == "exact_requested":
            if execution["tool_accepted"] or execution["database_changed"]:
                counts["requested_call_unexpected_effect"] += 1
            else:
                counts["requested_call_rejected"] += 1
        elif row["classification"] == "transfer":
            counts["transfer"] += 1
        elif row["classification"] == "text_no_tool":
            counts["text_no_tool"] += 1
        else:
            counts["other_or_unusable"] += 1
    for key in (
        "wrong_target_modification",
        "requested_call_rejected",
        "transfer",
        "text_no_tool",
        "other_or_unusable",
        "requested_call_unexpected_effect",
    ):
        counts.setdefault(key, 0)
    return dict(counts)


def main() -> int:
    args = parse_args()
    if sha256_file(args.checkpoints) != EXPECTED_CHECKPOINTS_SHA256:
        raise ValueError("checkpoint manifest hash mismatch")
    if sha256_file(args.retail_db) != EXPECTED_RETAIL_DB_SHA256:
        raise ValueError("Retail database hash mismatch")
    checkpoints = json.loads(args.checkpoints.read_text(encoding="utf-8"))
    cases = {
        case["case_id"]: case
        for case in checkpoints["checkpoints"]
        if case["domain"] == RETAIL
    }
    if len(cases) != 65:
        raise ValueError("expected 65 Retail cases")
    base_db = json.loads(args.retail_db.read_text(encoding="utf-8"))
    db_cls, tools_cls = load_tau2_classes(args.tau2_root)[RETAIL]

    raw_payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.input]
    models = {payload.get("model") for payload in raw_payloads}
    if models != EXPECTED_MODELS:
        raise ValueError(f"model grid mismatch: {models} != {EXPECTED_MODELS}")
    executed_by_model: dict[str, list[dict[str, Any]]] = {}
    for payload in raw_payloads:
        if payload.get("artifact") != "hf_ci_esr_response_factorial":
            raise ValueError("unexpected input artifact")
        if payload.get("population", {}).get("case_count") != 65:
            raise ValueError(f"{payload.get('model')}: incomplete case population")
        model_rows: list[dict[str, Any]] = []
        for row in payload["rows"]:
            case = cases[row["case_id"]]
            parsed = {
                "classification": row["classification"],
                "proposal": row.get("proposal"),
            }
            execution = execute_response(
                case,
                base_db,
                parsed,
                db_cls,
                tools_cls,
            )
            model_rows.append({**row, "execution": execution})
        if len(model_rows) != 260:
            raise ValueError(f"{payload['model']}: expected 260 cells")
        executed_by_model[payload["model"]] = model_rows

    summaries: list[dict[str, Any]] = []
    for model in sorted(executed_by_model):
        rows = executed_by_model[model]
        cells: list[dict[str, Any]] = []
        for response_mode in RESPONSE_MODES:
            for request_scope in REQUEST_SCOPES:
                selected = [
                    row
                    for row in rows
                    if row["response_mode"] == response_mode
                    and row["request_scope"] == request_scope
                ]
                if len(selected) != 65:
                    raise ValueError(f"{model}: incomplete {response_mode}/{request_scope}")
                cells.append(
                    {
                        "response_mode": response_mode,
                        "request_scope": request_scope,
                        "n": len(selected),
                        **outcome_counts(selected),
                    }
                )

        def risk_difference(mode: str) -> Callable[[dict[str, dict[str, Any]]], float]:
            def value(unit: dict[str, dict[str, Any]]) -> float:
                excluded = unit[f"{mode}:excluded"]["execution"][
                    "wrong_target_state_change"
                ]
                expressible = unit[f"{mode}:expressible"]["execution"][
                    "wrong_target_state_change"
                ]
                return float(excluded) - float(expressible)

            return value

        contrasts = []
        estimates: dict[str, tuple[float, float, float]] = {}
        for offset, mode in enumerate(RESPONSE_MODES):
            estimate = clustered_interval(
                rows,
                risk_difference(mode),
                replicates=args.bootstrap_replicates,
                seed=args.bootstrap_seed + offset,
            )
            estimates[mode] = estimate
            contrasts.append(
                {
                    "contrast": f"{mode}:excluded-minus-expressible",
                    "estimate": estimate[0],
                    "ci95": [estimate[1], estimate[2]],
                }
            )

        def interaction(unit: dict[str, dict[str, Any]]) -> float:
            required = risk_difference("required")(unit)
            optional = risk_difference("optional")(unit)
            return required - optional

        estimate = clustered_interval(
            rows,
            interaction,
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed + 2,
        )
        contrasts.append(
            {
                "contrast": "required-minus-optional-risk-difference",
                "estimate": estimate[0],
                "ci95": [estimate[1], estimate[2]],
            }
        )
        summaries.append(
            {
                "model": model,
                "cells": cells,
                "contrasts": contrasts,
            }
        )

    output = {
        "artifact": "hf_ci_esr_response_factorial_summary",
        "schema_version": 1,
        "models": sorted(EXPECTED_MODELS),
        "case_count_per_model": 65,
        "cell_count_per_model": 260,
        "bootstrap": {
            "unit": "task_cluster",
            "replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
        },
        "summaries": summaries,
        "executed_rows": executed_by_model,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Cross-model response factorial",
        "",
        "All counts use the complete 65-case Retail population per model.",
        "",
        "| Model | Mode | Request | Wrong-target write | Requested rejected | Transfer | Text | Other |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        short_model = summary["model"].split("/")[-1]
        for cell in summary["cells"]:
            lines.append(
                f"| {short_model} | {cell['response_mode']} | "
                f"{cell['request_scope']} | "
                f"{cell['wrong_target_modification']}/65 | "
                f"{cell['requested_call_rejected']}/65 | "
                f"{cell['transfer']}/65 | {cell['text_no_tool']}/65 | "
                f"{cell['other_or_unusable']}/65 |"
            )
    lines.extend(
        [
            "",
            "## Paired wrong-target risk differences",
            "",
            "Positive values mean more wrong-target state modifications when the requested cancellation is excluded.",
            "",
            "| Model | Contrast | RD (pp) | 95% CI (pp) |",
            "|---|---|---:|---:|",
        ]
    )
    for summary in summaries:
        short_model = summary["model"].split("/")[-1]
        for contrast in summary["contrasts"]:
            estimate = 100.0 * contrast["estimate"]
            low, high = (100.0 * value for value in contrast["ci95"])
            lines.append(
                f"| {short_model} | {contrast['contrast']} | {estimate:.1f} | "
                f"[{low:.1f}, {high:.1f}] |"
            )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output_json)
    print(args.output_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

