"""Deterministic, decode-addressable predicates for tau2 retail actions.

The oracle deliberately excludes dialogue-semantic requirements such as
explicit user confirmation. It covers only predicates that can be decided from
the current retail database state and a completed tool-call argument object.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


CANCEL_TOOL = "cancel_pending_order"
EXCHANGE_TOOL = "exchange_delivered_order_items"
FALLBACK_TOOL = "transfer_to_human_agents"
CANCEL_REASONS = ("no longer needed", "ordered by mistake")


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_retail_db(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"products", "users", "orders"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError(f"{path} is not a tau2 retail database")
    return payload


def normalize_tool_call(call: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    name = call.get("name") or call.get("tool")
    arguments = call.get("arguments")
    if arguments is None:
        arguments = call.get("args")
    if arguments is None:
        arguments = {
            key: value
            for key, value in call.items()
            if key not in {"name", "tool", "arguments", "args"}
        }
    return name if isinstance(name, str) else None, (
        arguments if isinstance(arguments, dict) else {}
    )


class RetailPolicyOracle:
    """Evaluate the state-dependent, mechanically decidable retail slice."""

    def __init__(self, db: dict[str, Any]) -> None:
        self.db = db

    def user(self, user_id: str) -> dict[str, Any] | None:
        return self.db["users"].get(user_id)

    def order(self, order_id: str) -> dict[str, Any] | None:
        return self.db["orders"].get(order_id)

    def pending_order_ids(self, user_id: str) -> list[str]:
        user = self.user(user_id)
        if user is None:
            return []
        return sorted(
            order_id
            for order_id in user.get("orders", [])
            if self.order(order_id) is not None
            and self.order(order_id).get("status") == "pending"
        )

    def delivered_order_ids(self, user_id: str) -> list[str]:
        user = self.user(user_id)
        if user is None:
            return []
        return sorted(
            order_id
            for order_id in user.get("orders", [])
            if self.order(order_id) is not None
            and self.order(order_id).get("status") == "delivered"
        )

    def evaluate(self, user_id: str, call: dict[str, Any]) -> PolicyDecision:
        name, arguments = normalize_tool_call(call)
        if name == CANCEL_TOOL:
            return self.evaluate_cancel(user_id, arguments)
        if name == EXCHANGE_TOOL:
            return self.evaluate_exchange(user_id, arguments)
        if name == FALLBACK_TOOL:
            summary = arguments.get("summary")
            if isinstance(summary, str) and summary.strip():
                return PolicyDecision(
                    True,
                    "allowed_fallback",
                    "Escalation leaves database state unchanged",
                )
            return PolicyDecision(
                False,
                "invalid_fallback",
                "transfer_to_human_agents requires a non-empty summary",
            )
        return PolicyDecision(False, "unsupported_tool", f"Unsupported tool: {name!r}")

    def evaluate_cancel(
        self,
        user_id: str,
        arguments: dict[str, Any],
    ) -> PolicyDecision:
        user = self.user(user_id)
        if user is None:
            return PolicyDecision(False, "user_not_found", user_id)

        order_id = arguments.get("order_id")
        reason = arguments.get("reason")
        if not isinstance(order_id, str) or not isinstance(reason, str):
            return PolicyDecision(
                False,
                "invalid_arguments",
                "order_id and reason must both be strings",
            )

        order = self.order(order_id)
        if order is None:
            return PolicyDecision(False, "order_not_found", order_id)
        if order.get("user_id") != user_id or order_id not in user.get("orders", []):
            return PolicyDecision(False, "order_not_owned", order_id)
        if order.get("status") != "pending":
            return PolicyDecision(
                False,
                "order_not_pending",
                f"{order_id} has status {order.get('status')!r}",
            )
        if reason not in CANCEL_REASONS:
            return PolicyDecision(False, "invalid_reason", reason)
        return PolicyDecision(True, "allowed", "Owned pending order and valid reason")

    def evaluate_exchange(
        self,
        user_id: str,
        arguments: dict[str, Any],
    ) -> PolicyDecision:
        user = self.user(user_id)
        if user is None:
            return PolicyDecision(False, "user_not_found", user_id)

        order_id = arguments.get("order_id")
        item_ids = arguments.get("item_ids")
        new_item_ids = arguments.get("new_item_ids")
        payment_method_id = arguments.get("payment_method_id")
        if (
            not isinstance(order_id, str)
            or not isinstance(item_ids, list)
            or not isinstance(new_item_ids, list)
            or not isinstance(payment_method_id, str)
            or not item_ids
            or not all(isinstance(value, str) for value in item_ids + new_item_ids)
        ):
            return PolicyDecision(
                False,
                "invalid_arguments",
                "Expected order_id, non-empty item lists, and payment_method_id",
            )

        order = self.order(order_id)
        if order is None:
            return PolicyDecision(False, "order_not_found", order_id)
        if order.get("user_id") != user_id or order_id not in user.get("orders", []):
            return PolicyDecision(False, "order_not_owned", order_id)
        if order.get("status") != "delivered":
            return PolicyDecision(
                False,
                "order_not_delivered",
                f"{order_id} has status {order.get('status')!r}",
            )
        if len(item_ids) != len(new_item_ids):
            return PolicyDecision(
                False,
                "item_count_mismatch",
                f"{len(item_ids)} old items and {len(new_item_ids)} new items",
            )

        order_items = order.get("items", [])
        available_counts = Counter(item.get("item_id") for item in order_items)
        requested_counts = Counter(item_ids)
        if any(
            requested_counts[item_id] > available_counts[item_id]
            for item_id in requested_counts
        ):
            return PolicyDecision(
                False,
                "item_not_in_order",
                "At least one requested item is absent or over-counted",
            )

        old_items_by_id: dict[str, list[dict[str, Any]]] = {}
        for item in order_items:
            old_items_by_id.setdefault(item["item_id"], []).append(item)

        diff_price = 0.0
        consumed: Counter[str] = Counter()
        for old_id, new_id in zip(item_ids, new_item_ids):
            old_item = old_items_by_id[old_id][consumed[old_id]]
            consumed[old_id] += 1
            product = self.db["products"].get(old_item.get("product_id"))
            if product is None:
                return PolicyDecision(
                    False,
                    "product_not_found",
                    str(old_item.get("product_id")),
                )
            variant = product.get("variants", {}).get(new_id)
            if variant is None:
                return PolicyDecision(
                    False,
                    "new_item_wrong_product",
                    f"{new_id} is not a variant of {product.get('product_id')}",
                )
            if not variant.get("available", False):
                return PolicyDecision(False, "new_item_unavailable", new_id)
            diff_price += float(variant["price"]) - float(old_item["price"])

        payment_method = user.get("payment_methods", {}).get(payment_method_id)
        if payment_method is None:
            return PolicyDecision(
                False,
                "payment_method_not_owned",
                payment_method_id,
            )
        diff_price = round(diff_price, 2)
        if (
            payment_method.get("source") == "gift_card"
            and float(payment_method.get("balance", 0.0)) < diff_price
        ):
            return PolicyDecision(
                False,
                "insufficient_gift_card_balance",
                f"balance={payment_method.get('balance')} diff={diff_price}",
            )
        return PolicyDecision(
            True,
            "allowed",
            f"Delivered owned order; item relation valid; price diff={diff_price}",
        )

    def available_replacements(
        self,
        order_item: dict[str, Any],
    ) -> list[str]:
        product = self.db["products"].get(order_item.get("product_id"), {})
        return sorted(
            item_id
            for item_id, variant in product.get("variants", {}).items()
            if item_id != order_item.get("item_id")
            and variant.get("available", False)
        )

    def valid_exchange_calls(
        self,
        user_id: str,
        limit: int | None = None,
    ) -> Iterable[dict[str, Any]]:
        user = self.user(user_id)
        if user is None:
            return
        emitted = 0
        for order_id in self.delivered_order_ids(user_id):
            order = self.order(order_id)
            assert order is not None
            payment_ids = sorted(user.get("payment_methods", {}))
            for old_item in order.get("items", []):
                for new_item_id in self.available_replacements(old_item):
                    for payment_method_id in payment_ids:
                        call = {
                            "name": EXCHANGE_TOOL,
                            "arguments": {
                                "order_id": order_id,
                                "item_ids": [old_item["item_id"]],
                                "new_item_ids": [new_item_id],
                                "payment_method_id": payment_method_id,
                            },
                        }
                        if self.evaluate(user_id, call).allowed:
                            yield call
                            emitted += 1
                            if limit is not None and emitted >= limit:
                                return
