"""Restore frozen ToolSandbox execution contexts without replaying history."""

from __future__ import annotations

import copy
from typing import Any

from agentic_state.placement.finite_action_support import canonical_hash


def restore_context(raw_state: dict[str, Any], expected_sha256: str | None = None) -> Any:
    from tool_sandbox.common.execution_context import ExecutionContext  # type: ignore

    context = ExecutionContext.from_dict(copy.deepcopy(raw_state))
    actual = canonical_hash(context.to_dict(serialize_console=False))
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"Materialized ToolSandbox state drift: {actual} != {expected_sha256}")
    return context
