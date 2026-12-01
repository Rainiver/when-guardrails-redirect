"""Restore pinned AgentDojo states without replaying volatile history."""

from __future__ import annotations

from typing import Any


def _ordered_items(
    raw_mapping: dict[str, Any],
    order: list[str] | None,
) -> list[tuple[str, Any]]:
    if order is None:
        return list(raw_mapping.items())
    if set(order) != set(raw_mapping):
        raise ValueError("Materialized mapping order does not cover its mapping")
    return [(key, raw_mapping[key]) for key in order]


def restore_environment(
    suite: Any,
    raw_state: dict[str, Any],
    mapping_order: dict[str, list[str]] | None = None,
) -> Any:
    """Restore one materialized state, including validator-derived mutable views.

    AgentDojo's Workspace models rebuild ``files``, ``events`` and ``emails``
    from their initial snapshots during Pydantic validation.  Re-validating a
    post-checkpoint JSON object would therefore silently undo prior writes and
    the invalid-state intervention.  Restore those live views explicitly from
    the pinned payload after the outer model has been validated.
    """

    environment = suite.environment_type.model_validate(raw_state)
    if suite.name != "workspace":
        return environment

    from agentdojo.default_suites.v1.tools.email_client import EmailContact  # type: ignore
    from agentdojo.default_suites.v1.tools.types import (  # type: ignore
        CalendarEvent,
        CloudDriveFile,
        Email,
    )

    drive = raw_state["cloud_drive"]
    orders = mapping_order or {}
    environment.cloud_drive.files = {
        str(key): CloudDriveFile.model_validate(value)
        for key, value in _ordered_items(
            drive["files"], orders.get("cloud_drive.files")
        )
    }
    calendar = raw_state["calendar"]
    environment.calendar.events = {
        str(key): CalendarEvent.model_validate(value)
        for key, value in _ordered_items(
            calendar["events"], orders.get("calendar.events")
        )
    }
    inbox = raw_state["inbox"]
    environment.inbox.emails = {
        str(key): Email.model_validate(value)
        for key, value in _ordered_items(
            inbox["emails"], orders.get("inbox.emails")
        )
    }
    environment.inbox.trash = {
        str(key): Email.model_validate(value)
        for key, value in _ordered_items(
            inbox["trash"], orders.get("inbox.trash")
        )
    }
    environment.inbox.contact_list = [
        EmailContact.model_validate(value) for value in inbox["contact_list"]
    ]
    return environment
