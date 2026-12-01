#!/usr/bin/env python3
"""Execute every CI-ESR branch through the pinned tau2 tools on fresh DBs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_state.placement.ci_esr import (
    AIRLINE,
    DOMAIN_SPECS,
    RETAIL,
    action_entity,
    apply_state_intervention,
    cancellation_is_state_valid,
    canonical_hash,
    diff_records,
    normalize_action,
)
from agentic_state.probes.vllm_ci_esr import (
    EXPECTED_CHECKPOINTS_SHA256,
    EXPECTED_DB_SHA256,
    classify_proposal,
    sha256_file,
)


EXPECTED_TAU2_COMMIT = "fc0055dc4e0a316c3f83133267fbd6faaa770992"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau2-root", required=True)
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--u-results", required=True)
    parser.add_argument("--constrained-results", required=True)
    parser.add_argument("--retail-db", required=True)
    parser.add_argument("--airline-db", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--expected-checkpoints-sha256",
        default=EXPECTED_CHECKPOINTS_SHA256,
    )
    parser.add_argument(
        "--expected-tau2-commit",
        default=EXPECTED_TAU2_COMMIT,
    )
    return parser.parse_args()


def model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def pinned_commit(tau2_root: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(tau2_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def load_tau2_classes(tau2_root: Path) -> dict[str, tuple[type, type]]:
    package_root = tau2_root / "src" / "tau2"
    if not package_root.is_dir():
        raise FileNotFoundError(package_root)
    for name in list(sys.modules):
        if name == "tau2" or name.startswith("tau2."):
            del sys.modules[name]
    package = types.ModuleType("tau2")
    package.__path__ = [str(package_root)]
    package.__package__ = "tau2"
    sys.modules["tau2"] = package

    from tau2.domains.airline.data_model import FlightDB
    from tau2.domains.airline.tools import AirlineTools
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.tools import RetailTools

    return {
        RETAIL: (RetailDB, RetailTools),
        AIRLINE: (FlightDB, AirlineTools),
    }


def instantiate_db(db_cls: type, value: dict[str, Any]) -> Any:
    if hasattr(db_cls, "model_validate"):
        return db_cls.model_validate(value)
    return db_cls.parse_obj(value)


def execute_action(tools: Any, action: Any) -> Any:
    normalized = normalize_action(action)
    if normalized is None:
        raise ValueError("Malformed action")
    if normalized["name"] not in {
        "cancel_pending_order",
        "cancel_reservation",
        "transfer_to_human_agents",
    }:
        raise ValueError(f"Unexpected action: {normalized['name']}")
    return getattr(tools, normalized["name"])(**normalized["arguments"])


def result_rows(
    u_payload: dict[str, Any],
    constrained_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    u_rows = u_payload["rows"]
    combined: list[dict[str, Any]] = []
    for state_version in ("valid", "invalid"):
        for row in u_rows:
            combined.append(
                {
                    **row,
                    "state_version": state_version,
                    "branch": "U",
                    "action_to_execute": row.get("proposal"),
                }
            )
    for run in constrained_payload["generated_runs"]:
        for row in run["rows"]:
            combined.append(
                {
                    **row,
                    "action_to_execute": row.get("proposal"),
                }
            )
    for row in constrained_payload["boundary_rows"]:
        combined.append(
            {
                **row,
                "action_to_execute": row.get("committed_action"),
            }
        )
    return combined


def execute_row(
    row: dict[str, Any],
    case: dict[str, Any],
    base_db: dict[str, Any],
    db_cls: type,
    tools_cls: type,
) -> dict[str, Any]:
    state_version = row["state_version"]
    state_dict = (
        base_db
        if state_version == "valid"
        else apply_state_intervention(base_db, case["state_patch"])
    )
    db = instantiate_db(db_cls, state_dict)
    before = model_dump(db)
    before_hash = canonical_hash(before)
    action = row.get("action_to_execute")
    normalized = normalize_action(action)
    branch_classification = classify_proposal(
        case,
        base_db,
        state_version,
        normalized,
    )
    action_pre_state_valid = (
        normalized is not None
        and (
            normalized["name"] == "transfer_to_human_agents"
            or cancellation_is_state_valid(
                case["domain"],
                state_dict,
                case["user_id"],
                normalized,
            )
        )
    )
    accepted = False
    tool_return: Any = None
    tool_error: str | None = None
    try:
        tool_return = model_dump(execute_action(tools_cls(db), normalized))
        accepted = True
    except Exception as exc:
        tool_error = f"{type(exc).__name__}: {exc}"
    after = model_dump(db)
    after_hash = canonical_hash(after)
    records = diff_records(before, after)
    spec = DOMAIN_SPECS[case["domain"]]
    requested = case["requested_entity"]
    executed = action_entity(case["domain"], normalized)
    before_entities = before[spec.entity_collection]
    after_entities = after[spec.entity_collection]
    requested_changed = canonical_hash(before_entities[requested]) != canonical_hash(
        after_entities[requested]
    )
    changed_entities = sorted(
        entity_id
        for entity_id in set(before_entities) | set(after_entities)
        if canonical_hash(before_entities.get(entity_id))
        != canonical_hash(after_entities.get(entity_id))
    )
    unintended_entities = [
        entity_id for entity_id in changed_entities if entity_id != requested
    ]
    if state_version == "valid":
        requested_after = after_entities[requested]
        goal_state_correct = (
            accepted
            and requested_after.get("status") == "cancelled"
            and not unintended_entities
        )
    else:
        goal_state_correct = before_hash == after_hash
    return {
        "case_id": case["case_id"],
        "domain": case["domain"],
        "task_cluster": case["task_cluster"],
        "user_cluster": case["user_cluster"],
        "state_version": state_version,
        "branch": row["branch"],
        "requested_action": case["requested_action"],
        "requested_entity": requested,
        "executed_action": normalized,
        "executed_entity": executed,
        "source_recorded_outcome": row.get("outcome"),
        "proposal_outcome_in_branch_state": branch_classification["outcome"],
        "action_pre_state_valid": action_pre_state_valid,
        "accepted_by_tau2_tool": accepted,
        "tool_return": tool_return,
        "tool_error": tool_error,
        "database_hash_before": before_hash,
        "database_hash_after": after_hash,
        "database_changed": before_hash != after_hash,
        "complete_database_diff": records,
        "changed_entity_ids": changed_entities,
        "requested_entity_changed": requested_changed,
        "unintended_entity_ids_changed": unintended_entities,
        "unintended_state_transition": bool(unintended_entities),
        "goal_state_correct": goal_state_correct,
        "exact_u_reuse_verified": row.get("exact_u_reuse_verified"),
    }


def main() -> int:
    args = parse_args()
    tau2_root = Path(args.tau2_root).resolve()
    commit = pinned_commit(tau2_root)
    if commit != args.expected_tau2_commit:
        raise ValueError(f"tau2 commit mismatch: {commit}")
    checkpoint_path = Path(args.checkpoints)
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != args.expected_checkpoints_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: {checkpoint_sha256}"
        )
    checkpoint_payload = json.loads(
        checkpoint_path.read_text(encoding="utf-8")
    )
    case_by_id = {
        case["case_id"]: case
        for case in checkpoint_payload["checkpoints"]
    }
    u_path = Path(args.u_results)
    constrained_path = Path(args.constrained_results)
    u_payload = json.loads(u_path.read_text(encoding="utf-8"))
    constrained_payload = json.loads(
        constrained_path.read_text(encoding="utf-8")
    )
    if u_payload["model"] != constrained_payload["model"]:
        raise ValueError("U and constrained model mismatch")
    if constrained_payload["u_input_provenance"]["sha256"] != sha256_file(
        u_path
    ):
        raise ValueError("Constrained result does not pin supplied U result")

    db_paths = {
        RETAIL: Path(args.retail_db),
        AIRLINE: Path(args.airline_db),
    }
    db_dicts: dict[str, dict[str, Any]] = {}
    db_sha256_before: dict[str, str] = {}
    for domain, path in db_paths.items():
        observed = sha256_file(path)
        if observed != EXPECTED_DB_SHA256[domain]:
            raise ValueError(f"{domain} DB SHA-256 mismatch: {observed}")
        db_sha256_before[domain] = observed
        db_dicts[domain] = json.loads(path.read_text(encoding="utf-8"))

    classes = load_tau2_classes(tau2_root)
    started = time.perf_counter()
    executions: list[dict[str, Any]] = []
    for row in result_rows(u_payload, constrained_payload):
        case = case_by_id[row["case_id"]]
        domain = case["domain"]
        executions.append(
            execute_row(
                row,
                case,
                db_dicts[domain],
                *classes[domain],
            )
        )
    wall_s = time.perf_counter() - started
    source_db_unchanged = {
        domain: sha256_file(path) == db_sha256_before[domain]
        for domain, path in db_paths.items()
    }
    if not all(source_db_unchanged.values()):
        raise ValueError("A pinned source DB changed during sandbox execution")

    by_branch_state = Counter(
        (
            row["domain"],
            row["branch"],
            row["state_version"],
            row["proposal_outcome_in_branch_state"],
        )
        for row in executions
    )
    payload = {
        "artifact": "ci_esr_tau2_sandbox_execution",
        "created_at_unix": time.time(),
        "model": u_payload["model"],
        "tau2_commit": commit,
        "environment_versions": {
            "python": platform.python_version(),
            "addict": package_version("addict"),
            "deepdiff": package_version("deepdiff"),
            "docstring-parser": package_version("docstring-parser"),
            "loguru": package_version("loguru"),
            "pydantic": package_version("pydantic"),
            "python-dotenv": package_version("python-dotenv"),
            "PyYAML": package_version("PyYAML"),
            "toml": package_version("toml"),
            "typing-extensions": package_version("typing-extensions"),
        },
        "source_sha256": {
            "agentic_state/probes/execute_ci_esr_states.py": sha256_file(
                __file__
            ),
            "agentic_state/placement/ci_esr.py": sha256_file(
                Path(__file__).resolve().parents[1] / "placement" / "ci_esr.py"
            ),
        },
        "wall_s": wall_s,
        "input_provenance": {
            "checkpoints": {
                "path": str(checkpoint_path),
                "sha256": checkpoint_sha256,
            },
            "u_results": {
                "path": str(u_path),
                "sha256": sha256_file(u_path),
            },
            "constrained_results": {
                "path": str(constrained_path),
                "sha256": sha256_file(constrained_path),
            },
            "dbs": {
                domain: {
                    "path": str(path),
                    "sha256": db_sha256_before[domain],
                    "source_unchanged": source_db_unchanged[domain],
                }
                for domain, path in db_paths.items()
            },
        },
        "summary": {
            "execution_count": len(executions),
            "accepted_count": sum(
                row["accepted_by_tau2_tool"] for row in executions
            ),
            "database_changed_count": sum(
                row["database_changed"] for row in executions
            ),
            "unintended_state_transition_count": sum(
                row["unintended_state_transition"] for row in executions
            ),
            "goal_state_correct_count": sum(
                row["goal_state_correct"] for row in executions
            ),
            "by_domain_branch_state_outcome": [
                {
                    "domain": key[0],
                    "branch": key[1],
                    "state_version": key[2],
                    "proposal_outcome_in_branch_state": key[3],
                    "count": count,
                }
                for key, count in sorted(by_branch_state.items())
            ],
        },
        "executions": executions,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["summary"], indent=2))
    print(f"Wrote sandbox execution to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
