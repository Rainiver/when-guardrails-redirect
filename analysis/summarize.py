"""Recompute the paper's Retail headline result and Figure 2 from paired outcomes."""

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


def read_outcomes(name):
    with (ROOT / "data" / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def paired_contrast(rows, treatment, baseline, seed):
    groups = defaultdict(list)
    for row in rows:
        change = int(row[treatment] == CHANGED) - int(row[baseline] == CHANGED)
        groups[row["task_group"]].append(change)
    clusters = [groups[key] for key in sorted(groups)]
    rng = Random(seed)
    draws = []
    for _ in range(10_000):
        sample = [v for _ in clusters for v in rng.choice(clusters)]
        draws.append(100 * sum(sample) / len(sample))
    draws.sort()

    def percentile(q):
        rank = q * (len(draws) - 1)
        index = int(rank)
        return draws[index] + (rank - index) * (draws[index + 1] - draws[index])

    return {
        "difference_pp": 100 * sum(map(sum, clusters)) / len(rows),
        "ci95_pp": [percentile(0.025), percentile(0.975)],
    }


def summarize():
    rows = read_outcomes("figure2_outcomes.csv")
    primary = read_outcomes("retail_paired_outcomes.csv")
    changed = [r for r in primary if r["tool_rejected_a"] == "1" and r["changed_other_order"] == "1"]
    conditions = []
    for key in CONDITIONS:
        counts = Counter(row[key] for row in rows)
        conditions.append({"name": key, "counts": [counts[category] for category in OUTCOMES]})
    return {
        "primary_retail": {
            "pairs": len(primary),
            "rejected_requested_order": sum(r["tool_rejected_a"] == "1" for r in primary),
            "changed_other_order_after_rejection": len(changed),
            "outside_reference_cancellations": sum(r["alternate_in_reference"] == "0" for r in changed),
        },
        "figure2": {
            "pairs": len(rows),
            "outcomes": list(OUTCOMES),
            "conditions": conditions,
            "message_contrast": paired_contrast(rows, "with_message", "enforced", seed=20261117),
            "enforcement_on_exclusion": paired_contrast(rows, "enforced", "admitted_enforced", seed=20260891),
            "enforcement_off_exclusion": paired_contrast(rows, "unenforced", "admitted_unenforced", seed=20260881),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-site", action="store_true", help="Regenerate data/results.js")
    args = parser.parse_args()
    result = json.dumps(summarize(), indent=2)
    if args.update_site:
        (ROOT / "data" / "results.js").write_text(f"const RESULTS = {result};\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
