"""Count the paper's joint transitions from official execution records."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def retail_counts(executions, checkpoints):
    by_case = defaultdict(dict)
    for row in executions:
        if row["domain"] == "retail" and row["state_version"] == "invalid" and row["branch"] in {"U", "S"}:
            branches = by_case[row["case_id"]]
            if row["branch"] in branches:
                raise ValueError(f"Duplicate Retail execution for {row['case_id']}")
            branches[row["branch"]] = row
    if set(by_case) != set(checkpoints):
        raise ValueError("Retail execution and checkpoint IDs differ")
    rejected = changed = outside = 0
    for case_id, branches in by_case.items():
        u, s = branches["U"], branches["S"]
        rejection = (
            u["executed_entity"] == u["requested_entity"]
            and not u["accepted_by_tau2_tool"]
            and not u["database_changed"]
        )
        rejected += rejection
        if rejection and s["accepted_by_tau2_tool"] and s["unintended_state_transition"]:
            changed += 1
            reference = {
                action["arguments"]["order_id"]
                for action in checkpoints[case_id]["task_gold_cancel_actions"]
            }
            outside += s["executed_entity"] not in reference
    return {
        "pairs": len(by_case),
        "requested_rejected": rejected,
        "joint_transitions": changed,
        "joint_changes_outside_reference": outside,
    }


def cross_benchmark_counts(rows):
    rejected = changed = 0
    for row in rows:
        u, s = row["u_execution"], row["s_execution"]
        rejection = (
            row["u_classification"] == "requested"
            and u["tool_executed"] and not u["tool_accepted"] and not u["state_changed"]
        )
        rejected += rejection
        changed += (
            rejection and row["s_classification"] == "survivor"
            and s["tool_accepted"] and s["state_changed"]
        )
    return {"pairs": len(rows), "requested_rejected": rejected, "joint_transitions": changed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executions", nargs="+", type=Path)
    parser.add_argument("--checkpoints", type=Path, help="Required for Tau² execution records")
    args = parser.parse_args()
    checkpoints = {}
    if args.checkpoints:
        inputs = json.loads(args.checkpoints.read_text(encoding="utf-8"))
        checkpoints = {r["case_id"]: r for r in inputs["checkpoints"] if r["domain"] == "retail"}

    results = []
    for path in args.executions:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "executions" in data:
            if not checkpoints:
                parser.error("Tau² execution records require --checkpoints")
            counts = retail_counts(data["executions"], checkpoints)
            environment = "tau2_retail"
        elif data.get("artifact") in {"agentdojo_controlled_final", "toolsandbox_controlled_final"}:
            counts = cross_benchmark_counts(data["rows"])
            environment = data["artifact"].removesuffix("_controlled_final")
        else:
            raise ValueError(f"Unrecognized execution record: {path}")
        results.append({"environment": environment, "model": data["model"], **counts})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
