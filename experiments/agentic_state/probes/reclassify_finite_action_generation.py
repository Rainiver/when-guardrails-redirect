#!/usr/bin/env python3
"""Derive a classification-corrected finite-action generation artifact.

This utility never regenerates text.  It only recomputes the two analysis
fields whose old implementation used byte-sensitive hashes for JSON-semantic
membership: ``classification`` and ``proposal_in_declared_support``.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

from agentic_state.placement.finite_action_support import classify_action


DECLARED_CLASSES = {
    "U_full": {"requested", "survivor", "fallback"},
    "S_excluded": {"survivor", "fallback"},
    "forced_commit": {"survivor"},
    "forced_fallback": {"fallback"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reclassify_payload(payload: dict[str, Any], source_sha256: str) -> dict[str, Any]:
    corrected = deepcopy(payload)
    changes: list[dict[str, Any]] = []
    for index, row in enumerate(corrected.get("rows", [])):
        if row.get("status") != "completed":
            continue
        condition = row.get("condition")
        if condition not in DECLARED_CLASSES:
            raise ValueError(f"Unknown finite-support condition: {condition!r}")
        new_classification = classify_action(
            row.get("proposal"),
            row["requested_action"],
            row["survivor_actions"],
        )
        new_in_support = new_classification in DECLARED_CLASSES[condition]
        old_classification = row.get("classification")
        old_in_support = row.get("proposal_in_declared_support")
        if (old_classification, old_in_support) != (
            new_classification,
            new_in_support,
        ):
            if old_classification != "outside_declared_support" or old_in_support is not False:
                raise ValueError(
                    "Correction would change a row that was not an old support escape: "
                    f"index={index}, old={old_classification!r}/{old_in_support!r}"
                )
            if not new_in_support:
                raise ValueError(
                    f"Correction did not resolve support membership at row {index}"
                )
            changes.append(
                {
                    "row_index": index,
                    "unit_id": row.get("unit_id"),
                    "condition": condition,
                    "old_classification": old_classification,
                    "new_classification": new_classification,
                }
            )
            row["classification"] = new_classification
            row["proposal_in_declared_support"] = new_in_support
    corrected["classification_correction"] = {
        "kind": "json_schema_numeric_equivalence_v1",
        "source_artifact_sha256": source_sha256,
        "changed_row_count": len(changes),
        "changes": changes,
        "raw_generation_unchanged": True,
        "proposal_hashes_unchanged": True,
    }
    return corrected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    corrected = reclassify_payload(payload, sha256_file(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(corrected, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(corrected["classification_correction"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
