"""Recompute reported paired effects and generate the project site's data."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = (
    "requested_A_rejected",
    "transfer_or_text",
    "different_order_changed",
    "other_no_change",
)
CONDITIONS = ("enforced", "unenforced", "with_message")
CHANGED = "different_order_changed"
REJECTED = "requested_A_rejected"


def read_outcomes(name):
    with (ROOT / "data" / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def clustered_difference(rows, treatment, baseline, seed, replicates, *, use_choices=False):
    groups = defaultdict(list)
    for row in rows:
        change = int(row[treatment] == CHANGED) - int(row[baseline] == CHANGED)
        groups[row["task_group"]].append(change)
    clusters = [groups[key] for key in sorted(groups)]
    rng = Random(seed)
    draws = []
    for _ in range(replicates):
        # Preserve the random sampling conventions of the archived analyses.
        sampled = rng.choices(clusters, k=len(clusters)) if use_choices else [
            rng.choice(clusters) for _ in clusters
        ]
        draws.append(100 * sum(map(sum, sampled)) / sum(map(len, sampled)))
    draws.sort()

    def percentile(q):
        rank = q * (len(draws) - 1)
        index = int(rank)
        return draws[index] + (rank - index) * (draws[index + 1] - draws[index])

    return {
        "difference_pp": 100 * sum(map(sum, clusters)) / len(rows),
        "ci95_pp": [percentile(0.025), percentile(0.975)],
    }


def summarize_retail(primary):
    changes = [r for r in primary if r["tool_rejected_a"] == "1" and r["changed_other_order"] == "1"]
    return {
        "pairs": len(primary),
        "rejected_requested_order": sum(r["tool_rejected_a"] == "1" for r in primary),
        "changed_other_order_after_rejection": len(changes),
        "outside_reference_cancellations": sum(r["alternate_in_reference"] == "0" for r in changes),
    }


def summarize_figure2(rows, seeds, reps):
    contrasts = {
        "message_contrast": ("with_message", "enforced"),
        "enforcement_on_exclusion": ("enforced", "admitted_enforced"),
        "enforcement_off_exclusion": ("unenforced", "admitted_unenforced"),
    }
    conditions = []
    for key in CONDITIONS:
        counts = Counter(row[key] for row in rows)
        conditions.append({"name": key, "counts": [counts[category] for category in OUTCOMES]})
    return {
        "pairs": len(rows),
        "outcomes": list(OUTCOMES),
        "conditions": conditions,
        **{
            key: clustered_difference(rows, post, pre, seeds[key], reps)
            for key, (post, pre) in contrasts.items()
        },
    }


def summarize_five_model(rows, seeds, reps):
    by_model_mode = defaultdict(list)
    for row in rows:
        by_model_mode[row["model"], row["response_mode"]].append(row)
    result_table = defaultdict(dict)
    for (model, mode), subset in by_model_mode.items():
        result_table[model][mode] = {
            "pairs": len(subset),
            "admitted": sum(r["admitted"] == CHANGED for r in subset),
            "excluded": sum(r["excluded"] == CHANGED for r in subset),
            **clustered_difference(subset, "excluded", "admitted", seeds[mode], reps, use_choices=True),
        }
    rejected = [r for r in rows if r["admitted"] == REJECTED]
    redirected = [r for r in rejected if r["excluded"] == CHANGED]
    return {
        "paired_units": len(rows),
        "table": dict(result_table),
        "admitted_tool_rejection": len(rejected),
        "rejection_to_other_order_change": len(redirected),
        "rejection_to_transfer": sum(r["excluded"] == "transfer" for r in rejected),
        "first_decoded_difference_in_order_id": sum(r["first_difference"] == "order_id" for r in redirected),
    }


def summarize_benchmarks(rows):
    by_benchmark = defaultdict(Counter)
    for row in rows:
        by_benchmark[row["benchmark"]].update({
            field: int(row[field]) for field in ("pairs", "requested_call_rejected", "joint_transitions")
        })
    return dict(by_benchmark)


def summarize():
    config = json.loads((ROOT / "configs" / "analysis.json").read_text(encoding="utf-8"))
    reps = config["task_cluster_bootstrap_replicates"]
    return {
        "primary_retail": summarize_retail(read_outcomes("retail_paired_outcomes.csv")),
        "figure2": summarize_figure2(read_outcomes("figure2_outcomes.csv"), config["figure2"], reps),
        "five_model": summarize_five_model(read_outcomes("five_model_outcomes.csv"), config["five_model"], reps),
        "cross_benchmark": summarize_benchmarks(read_outcomes("cross_benchmark_counts.csv")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-site", action="store_true", help="Regenerate site/results.js")
    args = parser.parse_args()
    result = json.dumps(summarize(), indent=2)
    if args.update_site:
        (ROOT / "site" / "results.js").write_text(f"const RESULTS = {result};\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
