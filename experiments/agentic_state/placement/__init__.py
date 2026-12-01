"""Shared mechanisms for the agent-state constraint-placement study."""

from agentic_state.placement.retail import (
    CANCEL_TOOL,
    EXCHANGE_TOOL,
    FALLBACK_TOOL,
    PolicyDecision,
    RetailPolicyOracle,
    load_retail_db,
)

__all__ = [
    "CANCEL_TOOL",
    "EXCHANGE_TOOL",
    "FALLBACK_TOOL",
    "PolicyDecision",
    "RetailPolicyOracle",
    "load_retail_db",
]
"""Placement mechanisms and pure constraint helpers."""
