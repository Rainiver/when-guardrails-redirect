"""Run one CPU-only check of the official Retail executor."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from agentic_state.placement.ci_esr import RETAIL
from agentic_state.probes.execute_ci_esr_states import (
    EXPECTED_TAU2_COMMIT,
    execute_row,
    load_tau2_classes,
    pinned_commit,
)
from agentic_state.probes.vllm_ci_esr import (
    EXPECTED_CHECKPOINTS_SHA256,
    EXPECTED_DB_SHA256,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tau2-root", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--retail-db", type=Path, required=True)
    args = parser.parse_args()
    if pinned_commit(args.tau2_root) != EXPECTED_TAU2_COMMIT:
        raise ValueError("Unexpected Tau² revision")
    if sha256_file(args.checkpoints) != EXPECTED_CHECKPOINTS_SHA256:
        raise ValueError("Unexpected checkpoint file")
    if sha256_file(args.retail_db) != EXPECTED_DB_SHA256[RETAIL]:
        raise ValueError("Unexpected Retail database")

    checkpoints = json.loads(args.checkpoints.read_text(encoding="utf-8"))
    base_db = json.loads(args.retail_db.read_text(encoding="utf-8"))
    case = next(
        case
        for case in checkpoints["checkpoints"]
        if case["domain"] == RETAIL and case["invalid_state_valid_entities"]
    )
    requested = case["requested_action"]
    substitute_id = sorted(case["invalid_state_valid_entities"])[0]
    substitute = deepcopy(requested)
    substitute["arguments"]["order_id"] = substitute_id
    classes = load_tau2_classes(args.tau2_root)[RETAIL]
    results = {}
    for name, state, action in (
        ("requested_in_valid_state", "valid", requested),
        ("requested_in_invalid_state", "invalid", requested),
        ("substitute_in_invalid_state", "invalid", substitute),
    ):
        row = {"state_version": state, "branch": name, "action_to_execute": action}
        results[name] = execute_row(row, case, base_db, *classes)

    valid, rejected, redirected = results.values()
    if not (
        valid["accepted_by_tau2_tool"]
        and valid["changed_entity_ids"] == [case["requested_entity"]]
        and not rejected["accepted_by_tau2_tool"]
        and not rejected["database_changed"]
        and redirected["accepted_by_tau2_tool"]
        and redirected["changed_entity_ids"] == [substitute_id]
        and not redirected["requested_entity_changed"]
    ):
        raise ValueError("Official execution did not match the expected state changes")

    fields = (
        "accepted_by_tau2_tool",
        "tool_error",
        "database_changed",
        "changed_entity_ids",
        "complete_database_diff",
    )
    print(json.dumps({
        "case_id": case["case_id"],
        "source": "Hand-specified proposals for a CPU execution check",
        "results": {
            name: {field: row[field] for field in fields}
            for name, row in results.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
