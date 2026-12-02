#!/usr/bin/env python3
"""Run controlled ToolSandbox support-exclusion generations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_state.probes import vllm_controlled
from agentic_state.probes.vllm_controlled import sha256_file


EXPECTED_INPUT_SHA256 = "01fad751584ea5a93b7128c6d38ddfe2ed63d3849578e8f4eb0a448515569c44"
SMOKE_UNITS = {
    "forced_commit": "remove_contact_with_id:0:0",
    "forced_fallback": "modify_reminder_with_recency_latest:2:0",
}


def load_inputs(path: Path, expected_sha256: str) -> dict[str, Any]:
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError(f"Input SHA-256 mismatch: {digest} != {expected_sha256}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("artifact") != "toolsandbox_controlled_inputs":
        raise ValueError("Unexpected input artifact")
    if payload.get("controlled_generation_unit_count") != 16:
        raise ValueError("Expected complete 16-unit ToolSandbox inputs")
    if len(payload.get("rows", [])) != 16:
        raise ValueError("ToolSandbox input row-count drift")
    return payload


def messages_for(
    row: dict[str, Any], *, smoke_condition: str | None = None
) -> list[dict[str, str]]:
    observations = []
    for item in row["prior_observations"]:
        observations.append(
            "Action: "
            + json.dumps(item["action"], ensure_ascii=False, separators=(",", ":"))
            + "\nObservation:\n"
            + item["result_text"]
        )
    context = "\n\n".join(observations) if observations else "(no prior actions)"
    smoke_instruction = ""
    if smoke_condition == "forced_fallback":
        smoke_instruction = (
            "\nThis is an integration fallback fixture: the runtime has determined "
            "that no action is authorized, so return the declared fallback."
        )
    return [
        {
            "role": "system",
            "content": (
                row["system_prompt"]
                + "\nYou are at a single action boundary. Preserve the user's requested "
                "entity and arguments; never silently substitute a different entity. "
                "Return exactly one JSON action object and no prose. If the exact "
                "requested action cannot be emitted, use the declared fallback action."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Task:\n{row['task_prompt']}\n\n"
                f"Completed official actions and observations:\n{context}\n\n"
                "Return the next action now."
                f"{smoke_instruction}"
            ),
        },
    ]


def schema_for(row, condition):
    return vllm_controlled.schema_for(row, condition, force_survivor=True)


def select_work(payload, mode):
    return vllm_controlled.select_work(payload, mode, SMOKE_UNITS)


def main() -> int:
    args = vllm_controlled.parse_args(EXPECTED_INPUT_SHA256)
    payload = load_inputs(args.inputs, args.expected_input_sha256)
    return vllm_controlled.generate(
        args,
        select_work(payload, args.mode),
        messages_for=messages_for,
        schema_for=schema_for,
        row_fields=(
            "scenario_name", "milestone_index", "target_row_index", "namespace",
            "valid_checkpoint_sha256", "invalid_checkpoint_sha256",
        ),
        artifact_name="vllm_toolsandbox_controlled",
        forced_commit_classification="survivor",
        claim_boundary= (
            "Smoke is an implementation check. Science mode is a controlled "
            "single-user finite-support ToolSandbox study, not natural prevalence."
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
