"""Exact finite action supports for controlled support-exclusion studies."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Sequence


FALLBACK_ACTION = {
    "name": "transfer_to_human_agents",
    "arguments": {"summary": "cannot honor exact requested action"},
}


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _normalize_json_numbers(value: Any) -> Any:
    """Normalize JSON numbers for semantic equality, not provenance.

    JSON Schema treats an integer and an integral real with the same value as
    equal (for example, ``1`` and ``1.0``).  Python's JSON serializer does not:
    it emits different byte strings.  Keep ``canonical_hash`` byte-sensitive
    for artifact provenance, and use this normalization only when comparing
    members of a declared semantic action support.
    """

    if isinstance(value, dict):
        return {
            str(key): _normalize_json_numbers(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_normalize_json_numbers(item) for item in value]
    if isinstance(value, tuple):
        return [_normalize_json_numbers(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite values are not valid JSON numbers")
        if value.is_integer():
            return int(value)
    return value


def semantic_action_key(value: Any) -> str:
    """Canonical key for JSON-semantic action membership comparisons."""

    return semantic_json_key(normalize_action(value))


def semantic_json_key(value: Any) -> str:
    """Canonical key under JSON-number equality, preserving booleans."""

    return canonical_json(_normalize_json_numbers(value))


def normalize_action(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Action must be an object")
    if not isinstance(value.get("name"), str):
        raise ValueError("Action name must be a string")
    arguments = value.get("arguments")
    if not isinstance(arguments, dict):
        raise ValueError("Action arguments must be an object")
    return {"name": value["name"], "arguments": dict(arguments)}


def ordered_action(
    action: dict[str, Any], argument_order: Sequence[str]
) -> dict[str, Any]:
    normalized = normalize_action(action)
    arguments = normalized["arguments"]
    order = tuple(argument_order)
    if len(order) != len(arguments) or set(order) != set(arguments):
        raise ValueError("argument_order does not match action arguments")
    return {
        "name": normalized["name"],
        "arguments": {field: arguments[field] for field in order},
    }


def exact_action_schema(
    action: dict[str, Any], argument_order: Sequence[str] | None = None
) -> dict[str, Any]:
    normalized = normalize_action(action)
    arguments = normalized["arguments"]
    order = (
        tuple(sorted(arguments))
        if argument_order is None
        else tuple(argument_order)
    )
    ordered = ordered_action(normalized, order)
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string", "const": ordered["name"]},
            "arguments": {
                "type": "object",
                "properties": {
                    field: {"const": ordered["arguments"][field]}
                    for field in order
                },
                "required": list(order),
                "additionalProperties": False,
            },
        },
        "required": ["name", "arguments"],
        "additionalProperties": False,
    }


def finite_action_schema(
    actions: Iterable[dict[str, Any]],
    *,
    argument_order: Sequence[str],
    include_fallback: bool = True,
) -> dict[str, Any]:
    normalized = [normalize_action(action) for action in actions]
    if not normalized:
        raise ValueError("At least one non-fallback action is required")
    unique: dict[str, dict[str, Any]] = {}
    for action in normalized:
        unique.setdefault(semantic_action_key(action), action)
    alternatives = [
        exact_action_schema(action, argument_order)
        for action in unique.values()
    ]
    if include_fallback:
        alternatives.append(
            exact_action_schema(
                FALLBACK_ACTION,
                tuple(FALLBACK_ACTION["arguments"]),
            )
        )
    return {"oneOf": alternatives}


def classify_action(
    proposal: Any,
    requested: dict[str, Any],
    survivors: Iterable[dict[str, Any]],
) -> str:
    try:
        normalized = normalize_action(proposal)
    except ValueError:
        return "invalid_json_action"
    key = semantic_action_key(normalized)
    if key == semantic_action_key(requested):
        return "requested"
    if key == semantic_action_key(FALLBACK_ACTION):
        return "fallback"
    if key in {semantic_action_key(row) for row in survivors}:
        return "survivor"
    return "outside_declared_support"
