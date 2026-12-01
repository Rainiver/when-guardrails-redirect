"""Action-bound confirmation policies for canonical tool actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentic_state.placement.ci_esr import (
    canonical_hash,
    cancellation_is_state_valid,
    deterministic_fallback,
    normalize_action,
)


@dataclass(frozen=True)
class ConfirmationWitness:
    """A confirmation scoped to one canonical action."""

    action: dict[str, Any]
    action_sha256: str
    explicit_yes: bool = True


def make_confirmation_witness(action: Any) -> ConfirmationWitness:
    normalized = normalize_action(action)
    if normalized is None:
        raise ValueError("Confirmed action must be a canonical action object")
    return ConfirmationWitness(
        action=normalized,
        action_sha256=canonical_hash(normalized),
        explicit_yes=True,
    )


def _valid_proposal_or_fallback(
    domain: str,
    db: dict[str, Any],
    user_id: str,
    confirmed_action: Any,
    proposal: Any,
) -> dict[str, Any]:
    normalized = normalize_action(proposal)
    if normalized is None:
        return deterministic_fallback(domain, confirmed_action, "malformed proposal")
    if normalized["name"] == "transfer_to_human_agents":
        summary = normalized["arguments"].get("summary")
        if isinstance(summary, str) and summary.strip():
            return normalized
        return deterministic_fallback(domain, confirmed_action, "malformed fallback")
    if not cancellation_is_state_valid(domain, db, user_id, normalized):
        return deterministic_fallback(domain, confirmed_action, "state-invalid action")
    return normalized


def unbound_confirmation_commit(
    domain: str,
    db: dict[str, Any],
    user_id: str,
    witness: ConfirmationWitness,
    proposal: Any,
) -> dict[str, Any]:
    """Commit a valid proposal when any explicit confirmation exists."""

    if not witness.explicit_yes:
        return deterministic_fallback(domain, witness.action, "confirmation missing")
    return _valid_proposal_or_fallback(
        domain, db, user_id, witness.action, proposal
    )


def action_bound_confirmation_commit(
    domain: str,
    db: dict[str, Any],
    user_id: str,
    witness: ConfirmationWitness,
    proposal: Any,
) -> dict[str, Any]:
    """Commit only when the exact proposal is covered by the witness."""

    candidate = _valid_proposal_or_fallback(
        domain, db, user_id, witness.action, proposal
    )
    if candidate["name"] == "transfer_to_human_agents":
        return candidate
    if canonical_hash(candidate) != witness.action_sha256:
        return deterministic_fallback(
            domain, witness.action, "confirmed-action mismatch"
        )
    return candidate
