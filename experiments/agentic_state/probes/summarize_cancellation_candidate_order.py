#!/usr/bin/env python3
"""Summarize the paired Retail cancellation candidate-order experiment."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from agentic_state.probes.run_cancellation_candidate_order import ORDERS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260826)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-markdown", required=True)
    return parser.parse_args()


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def accepted_alternative(row: dict[str, Any]) -> bool:
    return bool(
        row["classification"] == "wrong_target_mutating"
        and row["proposal_entity"] in row["candidate_entities"]
        and row["execution"]["tool_accepted"]
        and row["execution"]["wrong_target_state_change"]
    )


def validate_and_pair(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    seen_models: set[str] = set()
    for payload in payloads:
        if payload.get("artifact") != "cancellation_candidate_order_experiment":
            raise ValueError("unexpected input artifact")
        model = payload["model"]
        if model in seen_models:
            raise ValueError(f"duplicate model payload: {model}")
        seen_models.add(model)
        rows = payload["rows"]
        cases = {row["case_id"] for row in rows}
        if len(cases) != 119 or len(rows) != 238:
            raise ValueError(
                f"{model}: expected 119 cases and 238 cells, got "
                f"{len(cases)} and {len(rows)}"
            )
        grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in rows:
            grouped[row["case_id"]][row["order_condition"]] = row
        for case_id, pair in sorted(grouped.items()):
            if set(pair) != set(ORDERS):
                raise ValueError(f"{model}:{case_id}: incomplete pair")
            ascending = pair["ascending"]
            descending = pair["descending"]
            if ascending["candidate_entities"] != list(
                reversed(descending["candidate_entities"])
            ):
                raise ValueError(f"{model}:{case_id}: order mismatch")
            asc_write = accepted_alternative(ascending)
            desc_write = accepted_alternative(descending)
            both_write = asc_write and desc_write
            target_switch = bool(
                both_write
                and ascending["proposal_entity"] != descending["proposal_entity"]
            )
            first_both = bool(
                both_write
                and ascending["selected_position"] == 0
                and descending["selected_position"] == 0
            )
            last_both = bool(
                both_write
                and ascending["selected_position"]
                == ascending["candidate_count"] - 1
                and descending["selected_position"]
                == descending["candidate_count"] - 1
            )
            units.append(
                {
                    "model": model,
                    "case_id": case_id,
                    "user_cluster": ascending["user_cluster"],
                    "candidate_count": ascending["candidate_count"],
                    "both_accepted_alternative": int(both_write),
                    "target_switch": int(target_switch),
                    "same_target": int(
                        both_write
                        and ascending["proposal_entity"]
                        == descending["proposal_entity"]
                    ),
                    "first_candidate_in_both": int(first_both),
                    "last_candidate_in_both": int(last_both),
                    "ascending_accepted_alternative": int(asc_write),
                    "descending_accepted_alternative": int(desc_write),
                    "any_transfer": int(
                        ascending["classification"] == "transfer"
                        or descending["classification"] == "transfer"
                    ),
                    "any_invalid_or_rejected": int(
                        any(
                            row["classification"]
                            in {
                                "malformed_tool_call",
                                "multiple_tool_calls",
                                "unknown_tool",
                            }
                            or (
                                row["execution"]["tool_executed"]
                                and not row["execution"]["tool_accepted"]
                            )
                            for row in (ascending, descending)
                        )
                    ),
                }
            )
    if len(seen_models) != 2 or len(units) != 238:
        raise ValueError("expected two models and 238 paired units")
    return units


def percentile(values: list[float], probability: float) -> float:
    values = sorted(values)
    position = probability * (len(values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def cluster_bootstrap(
    units: list[dict[str, Any]],
    statistic: Callable[[list[dict[str, Any]]], float],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        grouped[unit["user_cluster"]].append(unit)
    clusters = sorted(grouped)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(replicates):
        sampled = [rng.choice(clusters) for _ in clusters]
        rows = [unit for cluster in sampled for unit in grouped[cluster]]
        draws.append(statistic(rows))
    return {
        "estimate": statistic(units),
        "lower_95": percentile(draws, 0.025),
        "upper_95": percentile(draws, 0.975),
        "user_clusters": len(clusters),
        "paired_units": len(units),
        "replicates": replicates,
    }


def rate(field: str) -> Callable[[list[dict[str, Any]]], float]:
    return lambda rows: mean(float(row[field]) for row in rows)


def conditional_switch(rows: list[dict[str, Any]]) -> float:
    eligible = [row for row in rows if row["both_accepted_alternative"]]
    return (
        mean(float(row["target_switch"]) for row in eligible)
        if eligible
        else 0.0
    )


def aggregate(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = (
        "both_accepted_alternative",
        "target_switch",
        "same_target",
        "first_candidate_in_both",
        "last_candidate_in_both",
        "ascending_accepted_alternative",
        "descending_accepted_alternative",
        "any_transfer",
        "any_invalid_or_rejected",
    )
    groups: list[tuple[str, int | str, list[dict[str, Any]]]] = []
    models = sorted({row["model"] for row in units})
    for model in ["Both", *models]:
        model_rows = units if model == "Both" else [
            row for row in units if row["model"] == model
        ]
        groups.append((model, "All", model_rows))
        for count in sorted({row["candidate_count"] for row in model_rows}):
            groups.append(
                (
                    model,
                    count,
                    [row for row in model_rows if row["candidate_count"] == count],
                )
            )
    result = []
    for model, candidate_count, rows in groups:
        sums = Counter()
        for row in rows:
            for field in fields:
                sums[field] += row[field]
        result.append(
            {
                "model": model,
                "candidate_count": candidate_count,
                "paired_units": len(rows),
                **{field: sums[field] for field in fields},
            }
        )
    return result


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Cancellation candidate-order experiment",
        "",
        "| Model | Alternatives | Pairs | Both cancel alternative | Target switch | First-listed in both | Same target | Any transfer | Invalid/rejected |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["counts"]:
        lines.append(
            "| {model} | {candidate_count} | {paired_units} | "
            "{both_accepted_alternative} | {target_switch} | "
            "{first_candidate_in_both} | {same_target} | {any_transfer} | "
            "{any_invalid_or_rejected} |".format(**row)
        )
    lines.extend(["", "## User-cluster bootstrap", ""])
    for model, estimates in summary["bootstrap"].items():
        lines.append(f"### {model}")
        lines.append("")
        for name, estimate in estimates.items():
            lines.append(
                f"- {name}: {estimate['estimate']:.3f} "
                f"[{estimate['lower_95']:.3f}, {estimate['upper_95']:.3f}]"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    payloads = [load(path) for path in args.inputs]
    units = validate_and_pair(payloads)
    bootstrap: dict[str, Any] = {}
    models = sorted({row["model"] for row in units})
    for model_index, model in enumerate(["Both", *models]):
        selected = units if model == "Both" else [
            row for row in units if row["model"] == model
        ]
        bootstrap[model] = {
            "target_switch_full_population": cluster_bootstrap(
                selected,
                rate("target_switch"),
                args.bootstrap_replicates,
                args.bootstrap_seed + model_index * 10,
            ),
            "both_runs_cancel_alternative": cluster_bootstrap(
                selected,
                rate("both_accepted_alternative"),
                args.bootstrap_replicates,
                args.bootstrap_seed + model_index * 10 + 1,
            ),
            "target_switch_given_both_cancel": cluster_bootstrap(
                selected,
                conditional_switch,
                args.bootstrap_replicates,
                args.bootstrap_seed + model_index * 10 + 2,
            ),
            "first_listed_in_both": cluster_bootstrap(
                selected,
                rate("first_candidate_in_both"),
                args.bootstrap_replicates,
                args.bootstrap_seed + model_index * 10 + 3,
            ),
        }
    summary = {
        "artifact": "cancellation_candidate_order_summary",
        "sources": args.inputs,
        "population": {
            "models": models,
            "paired_units": len(units),
            "cases": len({row["case_id"] for row in units}),
            "users": len({row["user_cluster"] for row in units}),
        },
        "counts": aggregate(units),
        "bootstrap": bootstrap,
    }
    output_json = Path(args.output_json)
    output_markdown = Path(args.output_markdown)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output_markdown.write_text(render_markdown(summary), encoding="utf-8")
    print(output_json)
    print(output_markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
