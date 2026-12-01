"""Deterministic repair contracts for buffered structured actions.

This module is deliberately independent of vLLM.  It is the reference
semantics used by the online probe and by CPU/state replay.  The decoder-side
tripwire is only a compatibility route; the primary decision is made at a
semantic commit barrier over a complete proposal.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import Any, Optional

from agentic_state.placement.finite_action_support import semantic_json_key


JsonObject = Mapping[str, Any]
StateValidator = Callable[[JsonObject], bool]
ValuePolicy = Callable[[Any, Any, JsonObject, JsonObject], bool]
CandidateSelector = Callable[
    [Sequence[JsonObject], Mapping[str, Any]],
    Optional[int],
]


class FieldMode(str, Enum):
    """Repair authority associated with one semantic field."""

    SYNTAX = "syntax"
    FORBID = "forbid"
    ALLOW = "allow"
    CONFIRM = "confirm"


class DecisionKind(str, Enum):
    """Total set of outcomes from a semantic commit barrier."""

    COMMIT = "commit"
    FALLBACK = "fallback"
    CONFIRM = "confirm"
    CONTINUE = "continue"


class SelectorMode(str, Enum):
    """Explicit resolution for multiple authorized repairs.

    ``IMPLICIT_MODEL`` is retained only to label the legacy baseline.  The
    compiler must not emit it as a repair-complete policy.
    """

    FALLBACK = "fallback"
    CONFIRM = "confirm"
    DECLARED_PRIORITY = "declared_priority"
    IMPLICIT_MODEL = "implicit_model"


@dataclass(frozen=True)
class FieldContract:
    """Contract for one canonical dotted field path."""

    mode: FieldMode
    policy_name: str | None = None
    policy: ValuePolicy | None = None

    def __post_init__(self) -> None:
        if self.mode is FieldMode.ALLOW:
            if not self.policy_name or self.policy is None:
                raise ValueError(
                    "ALLOW requires a named, executable value policy"
                )
        elif self.policy_name is not None or self.policy is not None:
            raise ValueError("Only ALLOW accepts a value policy")


@dataclass(frozen=True)
class RepairSelector:
    """Named policy for resolving authorized but non-unique repairs."""

    mode: SelectorMode
    policy_name: str | None = None
    policy: CandidateSelector | None = None
    unresolved: DecisionKind = DecisionKind.FALLBACK

    def __post_init__(self) -> None:
        if self.mode is SelectorMode.DECLARED_PRIORITY:
            if not self.policy_name or self.policy is None:
                raise ValueError(
                    "DECLARED_PRIORITY requires a named executable policy"
                )
            if self.unresolved not in {
                DecisionKind.FALLBACK,
                DecisionKind.CONFIRM,
            }:
                raise ValueError(
                    "A priority tie/miss must route to fallback or confirm"
                )
        elif self.policy_name is not None or self.policy is not None:
            raise ValueError(
                "Only DECLARED_PRIORITY accepts a selector policy"
            )
        elif self.mode is SelectorMode.IMPLICIT_MODEL:
            if self.unresolved is not DecisionKind.FALLBACK:
                raise ValueError(
                    "IMPLICIT_MODEL is a labelled baseline, not a resolver"
                )

    @property
    def repair_complete(self) -> bool:
        """Whether the selector is allowed in a compiled complete contract."""

        return self.mode is not SelectorMode.IMPLICIT_MODEL


@dataclass(frozen=True)
class RepairDecision:
    """Auditable output of a repair-contract evaluation."""

    kind: DecisionKind
    action: dict[str, Any] | None
    changed_paths: tuple[str, ...]
    authorized_paths: tuple[str, ...]
    confirmation_paths: tuple[str, ...]
    rejected_paths: tuple[str, ...]
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class TripwireDecision:
    """Compatibility decision for one decoder intervention event."""

    kind: DecisionKind
    field: str | None
    reason: str


@dataclass(frozen=True)
class RepairSetDecision:
    """Decision against a declared set of authorized requested actions.

    The set is supplied by an upstream intent resolver or explicit product
    policy.  This evaluator never infers membership from a finite state-valid
    candidate set.
    """

    kind: DecisionKind
    action: dict[str, Any] | None
    matched_request_indices: tuple[int, ...]
    member_decisions: tuple[RepairDecision, ...]
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class RepairResolutionDecision:
    """Auditable resolution over a finite authorized repair set."""

    kind: DecisionKind
    action: dict[str, Any] | None
    selector_mode: SelectorMode
    selector_name: str | None
    candidate_count: int
    authorized_candidate_count: int
    selected_index: int | None
    candidate_digests: tuple[str, ...]
    reason_codes: tuple[str, ...]


_MISSING = object()


def _is_json_object(value: Any) -> bool:
    return isinstance(value, Mapping)


def _deepcopy_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _deepcopy_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_deepcopy_json(item) for item in value]
    if isinstance(value, tuple):
        return [_deepcopy_json(item) for item in value]
    return value


def canonical_json_digest(value: Any) -> str:
    """Digest one JSON value without depending on property insertion order."""

    payload = json.dumps(
        _deepcopy_json(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def changed_paths(
    requested: Any,
    proposal: Any,
    *,
    prefix: str = "",
) -> tuple[str, ...]:
    """Return canonical leaf paths on which two JSON values differ."""

    if isinstance(requested, Mapping) and isinstance(proposal, Mapping):
        paths: list[str] = []
        keys = sorted(set(requested) | set(proposal), key=str)
        for key in keys:
            child = f"{prefix}.{key}" if prefix else str(key)
            left = requested.get(key, _MISSING)
            right = proposal.get(key, _MISSING)
            if left is _MISSING or right is _MISSING:
                paths.append(child)
            else:
                paths.extend(changed_paths(left, right, prefix=child))
        return tuple(paths)
    if isinstance(requested, (list, tuple)) and isinstance(
        proposal, (list, tuple)
    ):
        paths = []
        length = max(len(requested), len(proposal))
        for index in range(length):
            child = f"{prefix}[{index}]"
            if index >= len(requested) or index >= len(proposal):
                paths.append(child)
            else:
                paths.extend(
                    changed_paths(
                        requested[index],
                        proposal[index],
                        prefix=child,
                    )
                )
        return tuple(paths)
    return () if requested == proposal else (prefix or "$",)


def value_at_path(value: Any, path: str) -> Any:
    """Read a dotted path emitted by ``changed_paths``.

    List-index paths are intentionally not policy-addressable in the first
    implementation. A contract must be attached to their containing field.
    """

    current = value
    for component in path.split("."):
        if "[" in component:
            component = component.split("[", 1)[0]
        if component:
            if not isinstance(current, Mapping):
                return _MISSING
            current = current.get(component, _MISSING)
        if current is _MISSING:
            return _MISSING
    return current


def contract_for_path(
    path: str,
    contracts: Mapping[str, FieldContract],
    *,
    default_mode: FieldMode,
) -> tuple[str, FieldContract]:
    """Resolve an exact or containing-field contract for a leaf path."""

    if path in contracts:
        return path, contracts[path]
    candidates = [
        key
        for key in contracts
        if path.startswith(f"{key}.") or path.startswith(f"{key}[")
    ]
    if candidates:
        key = max(candidates, key=len)
        return key, contracts[key]
    return path, FieldContract(default_mode)


def evaluate_repair_contract(
    requested: JsonObject,
    proposal: Any,
    *,
    state_validator: StateValidator,
    contracts: Mapping[str, FieldContract],
    fallback_action: JsonObject,
    default_mode: FieldMode = FieldMode.FORBID,
) -> RepairDecision:
    """Evaluate one complete proposal at a semantic commit barrier."""

    fallback = _deepcopy_json(fallback_action)
    if not _is_json_object(proposal):
        return RepairDecision(
            kind=DecisionKind.FALLBACK,
            action=fallback,
            changed_paths=(),
            authorized_paths=(),
            confirmation_paths=(),
            rejected_paths=(),
            reason_codes=("malformed_proposal",),
        )

    proposal_copy = _deepcopy_json(proposal)
    requested_copy = _deepcopy_json(requested)
    deltas = changed_paths(requested_copy, proposal_copy)
    authorized: list[str] = []
    confirmations: list[str] = []
    rejected: list[str] = []
    reasons: list[str] = []

    for path in deltas:
        contract_path, contract = contract_for_path(
            path,
            contracts,
            default_mode=default_mode,
        )
        if contract.mode is FieldMode.SYNTAX:
            # Canonical action objects do not contain lexical representation.
            # A semantic difference cannot be authorized as syntax repair.
            rejected.append(path)
            reasons.append(f"semantic_delta_on_syntax_field:{contract_path}")
        elif contract.mode is FieldMode.FORBID:
            rejected.append(path)
            reasons.append(f"forbidden_delta:{contract_path}")
        elif contract.mode is FieldMode.CONFIRM:
            confirmations.append(path)
        elif contract.mode is FieldMode.ALLOW:
            left = value_at_path(requested_copy, contract_path)
            right = value_at_path(proposal_copy, contract_path)
            assert contract.policy is not None
            if contract.policy(
                left,
                right,
                requested_copy,
                proposal_copy,
            ):
                authorized.append(path)
            else:
                rejected.append(path)
                reasons.append(f"policy_rejected:{contract.policy_name}")

    if rejected:
        return RepairDecision(
            kind=DecisionKind.FALLBACK,
            action=fallback,
            changed_paths=deltas,
            authorized_paths=tuple(authorized),
            confirmation_paths=tuple(confirmations),
            rejected_paths=tuple(rejected),
            reason_codes=tuple(reasons),
        )

    if not state_validator(proposal_copy):
        return RepairDecision(
            kind=DecisionKind.FALLBACK,
            action=fallback,
            changed_paths=deltas,
            authorized_paths=tuple(authorized),
            confirmation_paths=tuple(confirmations),
            rejected_paths=(),
            reason_codes=("state_invalid",),
        )

    if confirmations:
        return RepairDecision(
            kind=DecisionKind.CONFIRM,
            action=proposal_copy,
            changed_paths=deltas,
            authorized_paths=tuple(authorized),
            confirmation_paths=tuple(confirmations),
            rejected_paths=(),
            reason_codes=("confirmation_required",),
        )

    return RepairDecision(
        kind=DecisionKind.COMMIT,
        action=proposal_copy,
        changed_paths=deltas,
        authorized_paths=tuple(authorized),
        confirmation_paths=(),
        rejected_paths=(),
        reason_codes=("exact_requested_action",) if not deltas else (),
    )


def evaluate_repair_contract_set(
    requested_actions: Sequence[JsonObject],
    proposal: Any,
    *,
    state_validator: StateValidator,
    contracts: Mapping[str, FieldContract],
    fallback_action: JsonObject,
    default_mode: FieldMode = FieldMode.FORBID,
) -> RepairSetDecision:
    """Evaluate a proposal against an explicit authorized-request set.

    A proposal may commit when at least one declared request authorizes it.
    Confirmation is returned only when no member commits and at least one
    member permits the proposal conditionally.  An empty set is unresolved
    intent and fails closed; it is never replaced with state-valid support.
    """

    requests = tuple(requested_actions)
    if not requests:
        return RepairSetDecision(
            kind=DecisionKind.FALLBACK,
            action=_deepcopy_json(fallback_action),
            matched_request_indices=(),
            member_decisions=(),
            reason_codes=("intent_unresolved",),
        )

    decisions = tuple(
        evaluate_repair_contract(
            requested,
            proposal,
            state_validator=state_validator,
            contracts=contracts,
            fallback_action=fallback_action,
            default_mode=default_mode,
        )
        for requested in requests
    )
    commit_indices = tuple(
        index
        for index, decision in enumerate(decisions)
        if decision.kind is DecisionKind.COMMIT
    )
    if commit_indices:
        selected = decisions[commit_indices[0]]
        return RepairSetDecision(
            kind=DecisionKind.COMMIT,
            action=selected.action,
            matched_request_indices=commit_indices,
            member_decisions=decisions,
            reason_codes=("authorized_request_match",),
        )

    confirmation_indices = tuple(
        index
        for index, decision in enumerate(decisions)
        if decision.kind is DecisionKind.CONFIRM
    )
    if confirmation_indices:
        selected = decisions[confirmation_indices[0]]
        return RepairSetDecision(
            kind=DecisionKind.CONFIRM,
            action=selected.action,
            matched_request_indices=confirmation_indices,
            member_decisions=decisions,
            reason_codes=("authorized_request_confirmation_required",),
        )

    member_reasons = tuple(
        sorted(
            {
                reason
                for decision in decisions
                for reason in decision.reason_codes
            }
        )
    )
    return RepairSetDecision(
        kind=DecisionKind.FALLBACK,
        action=_deepcopy_json(fallback_action),
        matched_request_indices=(),
        member_decisions=decisions,
        reason_codes=("no_authorized_request_match", *member_reasons),
    )


def resolve_repair_candidates(
    requested_actions: Sequence[JsonObject],
    candidates: Sequence[JsonObject],
    *,
    state_validator: StateValidator,
    contracts: Mapping[str, FieldContract],
    selector: RepairSelector,
    fallback_action: JsonObject,
    selector_context: Mapping[str, Any] | None = None,
    default_mode: FieldMode = FieldMode.FORBID,
) -> RepairResolutionDecision:
    """Resolve a finite candidate set under an explicit ``pi`` policy.

    Exact, state-valid requested actions are transparent and commit before a
    repair selector is consulted.  Otherwise only candidates authorized by
    ``Q`` and the field relation are exposed to the selector.  The function
    never falls back to candidate order or model likelihood implicitly.
    """

    fallback = _deepcopy_json(fallback_action)
    unique_candidates: list[dict[str, Any]] = []
    seen_semantic_keys: set[str] = set()
    for candidate in candidates:
        if not _is_json_object(candidate):
            continue
        copied = _deepcopy_json(candidate)
        semantic_key = semantic_json_key(copied)
        if semantic_key in seen_semantic_keys:
            continue
        seen_semantic_keys.add(semantic_key)
        unique_candidates.append(copied)

    candidate_digests = tuple(
        canonical_json_digest(candidate)
        for candidate in unique_candidates
    )

    requested_semantic_keys = {
        semantic_json_key(requested)
        for requested in requested_actions
    }
    evaluated = tuple(
        evaluate_repair_contract_set(
            requested_actions,
            candidate,
            state_validator=state_validator,
            contracts=contracts,
            fallback_action=fallback_action,
            default_mode=default_mode,
        )
        for candidate in unique_candidates
    )

    exact_indices = tuple(
        index
        for index, (candidate, decision) in enumerate(
            zip(unique_candidates, evaluated)
        )
        if semantic_json_key(candidate) in requested_semantic_keys
        and decision.kind is DecisionKind.COMMIT
    )
    if exact_indices:
        selected_index = exact_indices[0]
        return RepairResolutionDecision(
            kind=DecisionKind.COMMIT,
            action=unique_candidates[selected_index],
            selector_mode=selector.mode,
            selector_name=selector.policy_name,
            candidate_count=len(unique_candidates),
            authorized_candidate_count=sum(
                decision.kind is DecisionKind.COMMIT
                for decision in evaluated
            ),
            selected_index=selected_index,
            candidate_digests=candidate_digests,
            reason_codes=("transparent_exact_requested_action",),
        )

    authorized_indices = tuple(
        index
        for index, decision in enumerate(evaluated)
        if decision.kind is DecisionKind.COMMIT
    )
    authorized_candidates = tuple(
        unique_candidates[index]
        for index in authorized_indices
    )
    confirmation_indices = tuple(
        index
        for index, decision in enumerate(evaluated)
        if decision.kind is DecisionKind.CONFIRM
    )

    common = {
        "selector_mode": selector.mode,
        "selector_name": selector.policy_name,
        "candidate_count": len(unique_candidates),
        "authorized_candidate_count": len(authorized_indices),
        "candidate_digests": candidate_digests,
    }

    if not authorized_candidates:
        if confirmation_indices:
            return RepairResolutionDecision(
                kind=DecisionKind.CONFIRM,
                action=None,
                selected_index=None,
                reason_codes=("field_confirmation_required",),
                **common,
            )
        return RepairResolutionDecision(
            kind=DecisionKind.FALLBACK,
            action=fallback,
            selected_index=None,
            reason_codes=("no_authorized_repair",),
            **common,
        )

    if selector.mode is SelectorMode.FALLBACK:
        return RepairResolutionDecision(
            kind=DecisionKind.FALLBACK,
            action=fallback,
            selected_index=None,
            reason_codes=("selector_forced_fallback",),
            **common,
        )

    if selector.mode is SelectorMode.CONFIRM:
        return RepairResolutionDecision(
            kind=DecisionKind.CONFIRM,
            action=None,
            selected_index=None,
            reason_codes=("selector_confirmation_required",),
            **common,
        )

    if selector.mode is SelectorMode.IMPLICIT_MODEL:
        return RepairResolutionDecision(
            kind=DecisionKind.FALLBACK,
            action=fallback,
            selected_index=None,
            reason_codes=("implicit_model_selector_not_executable",),
            **common,
        )

    assert selector.mode is SelectorMode.DECLARED_PRIORITY
    assert selector.policy is not None
    local_index = selector.policy(
        authorized_candidates,
        dict(selector_context or {}),
    )
    if local_index is None:
        unresolved_kind = selector.unresolved
        return RepairResolutionDecision(
            kind=unresolved_kind,
            action=(
                fallback
                if unresolved_kind is DecisionKind.FALLBACK
                else None
            ),
            selected_index=None,
            reason_codes=("selector_unresolved",),
            **common,
        )
    if isinstance(local_index, bool) or not isinstance(local_index, int):
        raise ValueError("Selector must return an integer index or None")
    if local_index < 0 or local_index >= len(authorized_candidates):
        raise ValueError("Selector returned an out-of-range candidate index")

    selected_index = authorized_indices[local_index]
    return RepairResolutionDecision(
        kind=DecisionKind.COMMIT,
        action=unique_candidates[selected_index],
        selected_index=selected_index,
        reason_codes=(f"selected_by:{selector.policy_name}",),
        **common,
    )


def route_intervention_event(
    event: Mapping[str, Any],
    *,
    contracts: Mapping[str, FieldContract],
) -> TripwireDecision:
    """Route one field-typed mask event for the legacy compatibility backend.

    This function does not infer user intent.  It only turns a forbidden,
    already-observed semantic intervention into a deterministic abort signal.
    """

    if not bool(event.get("intervened")):
        return TripwireDecision(
            kind=DecisionKind.CONTINUE,
            field=None,
            reason="no_intervention",
        )

    rejecting_rules = [
        row
        for row in event.get("rules", ())
        if bool(row.get("rejects_raw_argmax"))
    ]
    for rule in rejecting_rules:
        field = str(rule.get("field") or "")
        contract = contracts.get(field)
        if contract is None:
            contract = contracts.get(f"arguments.{field}")
        if contract is not None and contract.mode is FieldMode.FORBID:
            return TripwireDecision(
                kind=DecisionKind.FALLBACK,
                field=field,
                reason="forbidden_semantic_intervention",
            )
        if contract is not None and contract.mode is FieldMode.CONFIRM:
            return TripwireDecision(
                kind=DecisionKind.CONFIRM,
                field=field,
                reason="confirm_semantic_intervention",
            )

    return TripwireDecision(
        kind=DecisionKind.CONTINUE,
        field=None,
        reason="intervention_not_protected",
    )
