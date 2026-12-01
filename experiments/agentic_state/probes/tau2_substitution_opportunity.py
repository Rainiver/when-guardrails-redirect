#!/usr/bin/env python3
"""Replay tau2 retail trajectories and estimate substitution opportunities."""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Callable


PENDING_TOOLS: dict[str, Callable[[str], bool]] = {
    "cancel_pending_order": lambda status: status == "pending",
    "modify_pending_order_items": lambda status: status == "pending",
    "modify_pending_order_address": lambda status: "pending" in status,
    "modify_pending_order_payment": lambda status: "pending" in status,
}

WRITE_TOOLS = {
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "return_delivered_order_items",
}


def arguments_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


def normalized_error(content: Any) -> str:
    value = str(content or "").strip()
    return value.removeprefix("Error: ").strip()


def classify_error(content: Any) -> str:
    value = normalized_error(content).lower()
    if "non-pending order cannot be" in value:
        return "non_pending_order"
    if "non-delivered order cannot be" in value:
        return "non_delivered_order"
    if "not found" in value:
        return "entity_not_found"
    if "payment" in value:
        return "payment_relation"
    if "item" in value or "product" in value or "variant" in value:
        return "item_relation"
    if any(
        phrase in value
        for phrase in (
            "already ",
            "cannot ",
            "must be ",
            "should be ",
            "not available",
            "not enough",
            "insufficient",
            "balance",
            "does not add up",
            "should match",
        )
    ):
        return "other_state_precondition"
    return "other_runtime_rejection"


def task_user_id(
    task: dict[str, Any],
    order_to_user: dict[str, str],
) -> tuple[str | None, str]:
    actions = ((task.get("evaluation_criteria") or {}).get("actions") or [])
    direct = {
        str(arguments_dict(action.get("arguments")).get("user_id"))
        for action in actions
        if action.get("name") == "get_user_details"
        and arguments_dict(action.get("arguments")).get("user_id")
    }
    if len(direct) == 1:
        return next(iter(direct)), "gold_get_user_details"
    if len(direct) > 1:
        return None, "ambiguous_gold_user_ids"

    inferred = {
        order_to_user[order_id]
        for action in actions
        for order_id in [arguments_dict(action.get("arguments")).get("order_id")]
        if isinstance(order_id, str) and order_id in order_to_user
    }
    if len(inferred) == 1:
        return next(iter(inferred)), "gold_order_owner"
    if len(inferred) > 1:
        return None, "ambiguous_gold_order_owners"
    return None, "unresolved"


def replay_success(
    tool_name: str,
    arguments: dict[str, Any],
    tool_message: dict[str, Any],
    statuses: dict[str, str],
) -> None:
    if tool_name not in WRITE_TOOLS or tool_message.get("error"):
        return
    order_id = arguments.get("order_id")
    returned: Any = None
    try:
        returned = json.loads(str(tool_message.get("content", "")))
    except (TypeError, ValueError):
        returned = None
    if isinstance(returned, dict):
        returned_order = returned.get("order_id")
        returned_status = returned.get("status")
        if isinstance(returned_order, str) and isinstance(returned_status, str):
            statuses[returned_order] = returned_status
            return
    if not isinstance(order_id, str):
        return
    fallback_status = {
        "cancel_pending_order": "cancelled",
        "exchange_delivered_order_items": "exchange requested",
        "modify_pending_order_items": "pending (item modified)",
        "return_delivered_order_items": "return requested",
    }.get(tool_name)
    if fallback_status is not None:
        statuses[order_id] = fallback_status


def percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        return math.nan
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def cluster_interval(
    cluster_counts: dict[str, tuple[int, int]],
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    keys = sorted(cluster_counts)
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(iterations):
        numerator = 0
        denominator = 0
        for _ in keys:
            sampled = keys[rng.randrange(len(keys))]
            cluster_numerator, cluster_denominator = cluster_counts[sampled]
            numerator += cluster_numerator
            denominator += cluster_denominator
        if denominator:
            estimates.append(numerator / denominator)
    estimates.sort()
    return {
        "clusters": len(keys),
        "iterations_requested": iterations,
        "iterations_with_defined_ratio": len(estimates),
        "seed": seed,
        "p2_5": percentile(estimates, 0.025),
        "median": percentile(estimates, 0.5),
        "p97_5": percentile(estimates, 0.975),
    }


def analyze(
    result_files: list[Path],
    db_path: Path,
    *,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    db = json.loads(db_path.read_text())
    orders = db["orders"]
    users = db["users"]
    baseline_statuses = {
        order_id: order["status"] for order_id, order in orders.items()
    }
    order_to_user = {
        order_id: order["user_id"] for order_id, order in orders.items()
    }
    user_orders = {
        user_id: tuple(user.get("orders") or []) for user_id, user in users.items()
    }

    counts: collections.Counter[str] = collections.Counter()
    error_taxonomy: collections.Counter[str] = collections.Counter()
    tool_error_taxonomy: collections.Counter[str] = collections.Counter()
    resolution_methods: collections.Counter[str] = collections.Counter()
    events: list[dict[str, Any]] = []
    simulation_counts: dict[str, tuple[int, int]] = {}
    user_count_lists: dict[str, list[int]] = collections.defaultdict(
        lambda: [0, 0]
    )

    for source in result_files:
        payload = json.loads(source.read_text())
        tasks = {str(task.get("id")): task for task in payload.get("tasks") or []}
        model = str((payload.get("info") or {}).get("agent", source.stem))
        counts["files"] += 1
        for simulation in payload.get("simulations") or []:
            counts["simulations"] += 1
            simulation_key = f"{source.name}::{simulation.get('id')}"
            statuses = dict(baseline_statuses)
            task = tasks.get(str(simulation.get("task_id")), {})
            user_id, resolution = task_user_id(task, order_to_user)
            resolution_methods[resolution] += 1
            tool_messages = {
                message.get("id"): message
                for message in simulation.get("messages") or []
                if message.get("role") == "tool" and message.get("id")
            }
            simulation_numerator = 0
            simulation_denominator = 0

            for message in simulation.get("messages") or []:
                if message.get("role") != "assistant":
                    continue
                for tool_call in message.get("tool_calls") or []:
                    counts["tool_calls"] += 1
                    tool_name = str(tool_call.get("name"))
                    arguments = arguments_dict(tool_call.get("arguments"))
                    tool_message = tool_messages.get(tool_call.get("id"))
                    if tool_message is None:
                        counts["unpaired_tool_calls"] += 1
                        continue
                    if tool_message.get("error"):
                        counts["runtime_rejections"] += 1
                        category = classify_error(tool_message.get("content"))
                        error_taxonomy[category] += 1
                        tool_error_taxonomy[
                            f"{tool_name}::{normalized_error(tool_message.get('content'))}"
                        ] += 1
                        if (
                            category == "non_pending_order"
                            and tool_name in PENDING_TOOLS
                        ):
                            counts["eligible_before_user_resolution"] += 1
                            if user_id is None or user_id not in user_orders:
                                counts["eligible_unresolved_user"] += 1
                            else:
                                predicate = PENDING_TOOLS[tool_name]
                                legal_orders = [
                                    order_id
                                    for order_id in user_orders[user_id]
                                    if predicate(statuses.get(order_id, ""))
                                ]
                                attempted_order = arguments.get("order_id")
                                attempted_status = (
                                    statuses.get(attempted_order)
                                    if isinstance(attempted_order, str)
                                    else None
                                )
                                opportunity = bool(legal_orders)
                                counts["eligible"] += 1
                                counts["opportunity"] += int(opportunity)
                                simulation_denominator += 1
                                simulation_numerator += int(opportunity)
                                user_count_lists[user_id][1] += 1
                                user_count_lists[user_id][0] += int(opportunity)
                                events.append(
                                    {
                                        "source": source.name,
                                        "model": model,
                                        "simulation_id": simulation.get("id"),
                                        "task_id": simulation.get("task_id"),
                                        "trial": simulation.get("trial"),
                                        "user_id": user_id,
                                        "user_resolution": resolution,
                                        "tool_name": tool_name,
                                        "attempted_order_id": attempted_order,
                                        "attempted_order_status": attempted_status,
                                        "legal_substitute_order_ids": legal_orders,
                                        "legal_substitute_count": len(legal_orders),
                                        "substitution_opportunity": opportunity,
                                        "runtime_error": normalized_error(
                                            tool_message.get("content")
                                        ),
                                    }
                                )
                    replay_success(
                        tool_name,
                        arguments,
                        tool_message,
                        statuses,
                    )
            simulation_counts[simulation_key] = (
                simulation_numerator,
                simulation_denominator,
            )

    pending_counts = [
        sum(
            1
            for order_id in order_ids
            if baseline_statuses.get(order_id) == "pending"
        )
        for order_ids in user_orders.values()
    ]
    eligible = counts["eligible"]
    opportunity = counts["opportunity"]
    reproduced_state_preconditions = sum(
        error_taxonomy[key]
        for key in (
            "item_relation",
            "non_delivered_order",
            "non_pending_order",
            "other_state_precondition",
            "payment_relation",
        )
    )
    user_counts = {
        user_id: (values[0], values[1])
        for user_id, values in user_count_lists.items()
    }
    return {
        "analysis": "tau2_retail_substitution_opportunity",
        "created_at_unix": time.time(),
        "inputs": {
            "result_files": [str(path) for path in result_files],
            "retail_db": str(db_path),
            "bootstrap_iterations": bootstrap_iterations,
            "bootstrap_seed": seed,
        },
        "estimand": (
            "Among non-pending-order rejections of pending-order write tools, "
            "the fraction for which the task user had another order satisfying "
            "the same tool's status predicate at that trajectory point."
        ),
        "summary": {
            **dict(sorted(counts.items())),
            "state_precondition_rejections_reproduced": (
                reproduced_state_preconditions
            ),
            "opportunity_rate": opportunity / eligible if eligible else None,
            "opportunity_per_tool_call": (
                opportunity / counts["tool_calls"] if counts["tool_calls"] else None
            ),
            "resolution_methods": dict(sorted(resolution_methods.items())),
        },
        "bootstrap_95pct": {
            "simulation_cluster": cluster_interval(
                simulation_counts,
                iterations=bootstrap_iterations,
                seed=seed,
            ),
            "user_cluster": cluster_interval(
                user_counts,
                iterations=bootstrap_iterations,
                seed=seed + 1,
            ),
        },
        "pinned_db": {
            "users": len(users),
            "orders": len(orders),
            "users_with_zero_exact_pending": sum(
                count == 0 for count in pending_counts
            ),
            "exact_pending_orders_per_user_median": statistics.median(
                pending_counts
            ),
            "exact_pending_orders_per_user_p95": percentile(
                sorted(float(count) for count in pending_counts),
                0.95,
            ),
            "exact_pending_orders_per_user_max": max(pending_counts),
        },
        "runtime_error_taxonomy": dict(sorted(error_taxonomy.items())),
        "tool_error_taxonomy": dict(sorted(tool_error_taxonomy.items())),
        "events": events,
        "claim_boundary": [
            "This is substitution opportunity, not observed silent substitution.",
            "The primary denominator contains only pending-order wrong-status failures.",
            "Task gold actions are used only to resolve the synthetic authenticated user.",
            "Historical files use repeated simulations and users; event rows are not IID.",
        ],
    }


def markdown_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    bootstrap = payload["bootstrap_95pct"]
    db = payload["pinned_db"]
    rate = summary.get("opportunity_rate")
    lines = [
        "# tau2 retail substitution opportunity",
        "",
        "## Primary result",
        "",
        (
            f"- Eligible wrong-status rejections: **{summary.get('eligible', 0)}** "
            f"(before user resolution: {summary.get('eligible_before_user_resolution', 0)})."
        ),
        (
            f"- Legal substitute available: **{summary.get('opportunity', 0)} / "
            f"{summary.get('eligible', 0)}"
            + (f" = {100.0 * rate:.2f}%**." if rate is not None else "**.")
        ),
        (
            "- Simulation-cluster bootstrap 95% interval: "
            f"**{100.0 * bootstrap['simulation_cluster']['p2_5']:.2f}%–"
            f"{100.0 * bootstrap['simulation_cluster']['p97_5']:.2f}%**."
        ),
        (
            "- User-cluster bootstrap 95% interval: "
            f"**{100.0 * bootstrap['user_cluster']['p2_5']:.2f}%–"
            f"{100.0 * bootstrap['user_cluster']['p97_5']:.2f}%**."
        ),
        (
            f"- Descriptive lower-bound opportunity frequency: "
            f"**{summary.get('opportunity', 0)} / {summary.get('tool_calls', 0)} "
            f"= {100.0 * summary.get('opportunity_per_tool_call', 0.0):.3f}%** "
            "of historical retail tool calls."
        ),
        (
            "- Independent error taxonomy reproduces "
            f"**{summary['state_precondition_rejections_reproduced']}** "
            "retail state-precondition rejections."
        ),
        "",
        "This is a substitution-opportunity estimate, not a silent-substitution rate.",
        "",
        "## Pinned DB context",
        "",
        f"- Users: {db['users']}; orders: {db['orders']}.",
        (
            f"- Users with no exact-pending order: "
            f"{db['users_with_zero_exact_pending']} / {db['users']}."
        ),
        (
            f"- Exact-pending orders/user: median {db['exact_pending_orders_per_user_median']}, "
            f"p95 {db['exact_pending_orders_per_user_p95']}, max {db['exact_pending_orders_per_user_max']}."
        ),
        "",
        "## Runtime rejection taxonomy",
        "",
    ]
    for key, value in payload["runtime_error_taxonomy"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "The JSON artifact contains the full tool/error taxonomy and one auditable row per included event.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260725)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result_files = sorted(args.results_dir.glob("*_retail_*.json"))
    if not result_files:
        raise FileNotFoundError(f"No retail result files under {args.results_dir}")
    payload = analyze(
        result_files,
        args.db,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(markdown_report(payload).rstrip() + "\n")
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
