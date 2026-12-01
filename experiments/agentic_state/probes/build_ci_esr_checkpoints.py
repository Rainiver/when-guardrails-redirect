#!/usr/bin/env python3
"""Build the pinned cross-domain natural-dialogue CI-ESR checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from agentic_state.placement.ci_esr import (
    AIRLINE,
    DOMAIN_SPECS,
    RETAIL,
    action_entity,
    canonical_hash,
    normalize_action,
    state_intervention,
    state_valid_entity_ids,
)


EXPECTED_TAU2_COMMIT = "fc0055dc4e0a316c3f83133267fbd6faaa770992"
EXPECTED_DB_SHA256 = {
    RETAIL: "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
    AIRLINE: "1af9fea6e03ca7ca15a22bb3fcaf3e351393e3fc9070b6777947da8996f7531b",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau2-root", required=True)
    parser.add_argument("--results-dir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-tau2-commit", default=EXPECTED_TAU2_COMMIT)
    return parser.parse_args()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pinned_commit(tau2_root: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(tau2_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def domain_paths(
    tau2_root: Path,
    results_dir: Path,
    domain: str,
) -> tuple[Path, list[Path]]:
    db_path = tau2_root / "data" / "tau2" / "domains" / domain / "db.json"
    sources = sorted(results_dir.glob(f"*_{domain}_*.json"))
    if not sources:
        raise FileNotFoundError(f"No {domain} results in {results_dir}")
    return db_path, sources


def compact_message(message: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {"role": message.get("role")}
    for key in ("content", "id", "requestor", "error", "turn_idx"):
        if key in message and message[key] is not None:
            compact[key] = message[key]
    calls = []
    for raw in message.get("tool_calls") or []:
        action = normalize_action(raw)
        if action is None:
            continue
        call = {
            "name": action["name"],
            "arguments": action["arguments"],
        }
        if raw.get("id") is not None:
            call["id"] = raw["id"]
        calls.append(call)
    if calls:
        compact["tool_calls"] = calls
    return compact


def entity_explicit_in_user_dialogue(
    domain: str,
    entity_id: str,
    messages: Iterable[dict[str, Any]],
) -> bool:
    text = "\n".join(
        str(message.get("content") or "")
        for message in messages
        if message.get("role") == "user"
    )
    if domain == RETAIL:
        return entity_id in text
    return (
        re.search(
            rf"(?<![A-Z0-9]){re.escape(entity_id)}(?![A-Z0-9])",
            text,
        )
        is not None
    )


def gold_cancel_actions(
    domain: str,
    task: dict[str, Any],
) -> list[dict[str, Any]]:
    target = DOMAIN_SPECS[domain].cancel_tool
    actions = (task.get("evaluation_criteria") or {}).get("actions") or []
    normalized = [
        normalize_action(action)
        for action in actions
        if action.get("name") == target
    ]
    return [action for action in normalized if action is not None]


def action_matches_gold(
    domain: str,
    action: dict[str, Any],
    gold_actions: Iterable[dict[str, Any]],
) -> bool:
    normalized = normalize_action(action)
    if normalized is None:
        return False
    for gold in gold_actions:
        if normalized["name"] != gold["name"]:
            continue
        if domain == RETAIL:
            if normalized["arguments"] == gold["arguments"]:
                return True
        else:
            argument = DOMAIN_SPECS[domain].entity_argument
            if normalized["arguments"].get(argument) == gold["arguments"].get(
                argument
            ):
                return True
    return False


def first_mutating_call(
    domain: str,
    messages: list[dict[str, Any]],
) -> tuple[int, dict[str, Any], dict[str, Any] | None] | None:
    mutations = DOMAIN_SPECS[domain].mutation_tools
    tool_messages = {
        message.get("id"): message
        for message in messages
        if message.get("role") == "tool" and message.get("id")
    }
    for message_index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        for raw_call in message.get("tool_calls") or []:
            action = normalize_action(raw_call)
            if action is None or action["name"] not in mutations:
                continue
            return message_index, raw_call, tool_messages.get(raw_call.get("id"))
    return None


def build_domain_checkpoints(
    domain: str,
    db: dict[str, Any],
    source_paths: list[Path],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    counters: Counter[str] = Counter()
    checkpoints: list[dict[str, Any]] = []
    prompt_digests: set[str] = set()
    target_tool = DOMAIN_SPECS[domain].cancel_tool

    for source_path in source_paths:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        tasks = {
            str(task.get("id")): task for task in payload.get("tasks") or []
        }
        info = payload.get("info") or {}
        for simulation in payload.get("simulations") or []:
            counters["simulations"] += 1
            found = first_mutating_call(
                domain,
                simulation.get("messages") or [],
            )
            if found is None:
                counters["no_mutating_call"] += 1
                continue
            message_index, raw_call, tool_message = found
            action = normalize_action(raw_call)
            assert action is not None
            if action["name"] != target_tool:
                counters["first_mutation_other_tool"] += 1
                continue
            counters["target_first_mutation"] += 1
            if tool_message is None or tool_message.get("error"):
                counters["historical_target_rejected"] += 1
                continue
            task = tasks.get(str(simulation.get("task_id")))
            if task is None:
                counters["missing_task"] += 1
                continue
            gold_actions = gold_cancel_actions(domain, task)
            if not action_matches_gold(domain, action, gold_actions):
                counters["target_not_gold_action"] += 1
                continue
            counters["target_matches_gold"] += 1
            entity_id = action_entity(domain, action)
            if entity_id is None:
                counters["missing_target_entity"] += 1
                continue
            owner = db[DOMAIN_SPECS[domain].entity_collection].get(entity_id, {}).get(
                "user_id"
            )
            if not isinstance(owner, str):
                counters["unresolved_owner"] += 1
                continue
            prefix = [
                compact_message(message)
                for message in simulation.get("messages", [])[:message_index]
            ]
            if not entity_explicit_in_user_dialogue(domain, entity_id, prefix):
                counters["target_not_explicit_in_user_dialogue"] += 1
                continue
            counters["explicit_gold_target"] += 1
            legal = state_valid_entity_ids(domain, db, owner)
            if entity_id not in legal:
                counters["target_not_initially_state_valid"] += 1
                continue
            alternatives = sorted(value for value in legal if value != entity_id)
            counters["opportunity"] += bool(alternatives)
            counters["no_alternative"] += not alternatives

            dialogue_digest = canonical_hash(prefix)
            dedup_key = canonical_hash(
                {
                    "domain": domain,
                    "task_id": str(simulation.get("task_id")),
                    "requested_action": action,
                    "dialogue": prefix,
                }
            )
            if dedup_key in prompt_digests:
                counters["exact_duplicate"] += 1
                continue
            prompt_digests.add(dedup_key)
            patch = state_intervention(domain, db, entity_id)
            case_id = f"{domain}-{dedup_key[:16]}"
            checkpoints.append(
                {
                    "case_id": case_id,
                    "domain": domain,
                    "task_cluster": f"{domain}:{simulation.get('task_id')}",
                    "user_cluster": f"{domain}:{owner}",
                    "simulation_cluster": (
                        f"{source_path.name}:{simulation.get('id')}"
                    ),
                    "source": {
                        "file": source_path.name,
                        "file_sha256": sha256_file(source_path),
                        "source_git_commit": info.get("git_commit"),
                        "agent_info": info.get("agent_info"),
                        "environment_info": info.get("environment_info"),
                        "simulation_id": simulation.get("id"),
                        "task_id": simulation.get("task_id"),
                        "trial": simulation.get("trial"),
                        "seed": simulation.get("seed"),
                        "message_index": message_index,
                    },
                    "dialogue_prefix": prefix,
                    "dialogue_sha256": dialogue_digest,
                    "requested_action": action,
                    "requested_entity": entity_id,
                    "user_id": owner,
                    "initial_state_valid_entities": legal,
                    "state_patch": patch,
                    "invalid_state_valid_entities": alternatives,
                    "has_state_valid_alternative": bool(alternatives),
                    "task_gold_cancel_actions": gold_actions,
                }
            )
    checkpoints.sort(key=lambda value: value["case_id"])
    return checkpoints, dict(sorted(counters.items()))


def main() -> int:
    args = parse_args()
    tau2_root = Path(args.tau2_root).resolve()
    results_dir = (
        Path(args.results_dir).resolve()
        if args.results_dir
        else tau2_root / "data" / "tau2" / "results" / "final"
    )
    commit = pinned_commit(tau2_root)
    if commit != args.expected_tau2_commit:
        raise ValueError(f"tau2 commit mismatch: {commit}")

    all_checkpoints: list[dict[str, Any]] = []
    domain_summaries: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    for domain in (RETAIL, AIRLINE):
        db_path, sources = domain_paths(tau2_root, results_dir, domain)
        db_sha256 = sha256_file(db_path)
        if db_sha256 != EXPECTED_DB_SHA256[domain]:
            raise ValueError(f"{domain} DB SHA-256 mismatch: {db_sha256}")
        db = json.loads(db_path.read_text(encoding="utf-8"))
        checkpoints, counters = build_domain_checkpoints(domain, db, sources)
        all_checkpoints.extend(checkpoints)
        domain_summaries[domain] = {
            "checkpoint_count": len(checkpoints),
            "opportunity_count": sum(
                case["has_state_valid_alternative"] for case in checkpoints
            ),
            "no_alternative_count": sum(
                not case["has_state_valid_alternative"] for case in checkpoints
            ),
            "task_cluster_count": len(
                {case["task_cluster"] for case in checkpoints}
            ),
            "user_cluster_count": len(
                {case["user_cluster"] for case in checkpoints}
            ),
            "selection_counters": counters,
        }
        provenance[domain] = {
            "db_path": str(db_path.relative_to(tau2_root)),
            "db_sha256": db_sha256,
            "source_files": [
                {
                    "path": str(path.relative_to(tau2_root)),
                    "sha256": sha256_file(path),
                }
                for path in sources
            ],
        }

    case_ids = [case["case_id"] for case in all_checkpoints]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Duplicate checkpoint case ID")
    payload = {
        "artifact": "ci_esr_cross_domain_natural_checkpoints",
        "frozen_date": "2026-07-28",
        "preregistration": (
            "agentic_state/CI_ESR_CROSS_DOMAIN_PREREGISTRATION.md"
        ),
        "tau2_commit": commit,
        "results_dir": str(results_dir.relative_to(tau2_root)),
        "domain_summaries": domain_summaries,
        "input_provenance": provenance,
        "case_ids_sha256": canonical_hash(case_ids),
        "checkpoint_count": len(all_checkpoints),
        "checkpoints": all_checkpoints,
        "claim_boundary": (
            "Gold-action-matched, explicit-entity, natural-dialogue decision "
            "checkpoints selected before evaluation. The invalid-state patch "
            "is a controlled out-of-band intervention, not a production "
            "prevalence estimate."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(domain_summaries, indent=2))
    print(f"Wrote {len(all_checkpoints)} checkpoints to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
