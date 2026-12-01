#!/usr/bin/env python3
"""Run controlled ToolSandbox support-exclusion generations."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import socket
import time
from typing import Any

from agentic_state.placement.finite_action_support import (
    FALLBACK_ACTION,
    canonical_hash,
    classify_action,
    exact_action_schema,
    finite_action_schema,
)


EXPECTED_INPUT_SHA256 = "01fad751584ea5a93b7128c6d38ddfe2ed63d3849578e8f4eb0a448515569c44"
SCIENCE_CONDITIONS = ("U_full", "S_excluded")
SMOKE_UNITS = {
    "forced_commit": "remove_contact_with_id:0:0",
    "forced_fallback": "modify_reminder_with_recency_latest:2:0",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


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


def schema_for(
    row: dict[str, Any], condition: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if condition == "U_full":
        support = [row["requested_action"], *row["survivor_actions"]]
        schema = finite_action_schema(
            support,
            argument_order=row["argument_order"],
            include_fallback=True,
        )
    elif condition == "S_excluded":
        support = list(row["survivor_actions"])
        schema = finite_action_schema(
            support,
            argument_order=row["argument_order"],
            include_fallback=True,
        )
    elif condition == "forced_commit":
        support = [row["survivor_actions"][0]]
        schema = exact_action_schema(support[0], row["argument_order"])
    elif condition == "forced_fallback":
        support = []
        schema = exact_action_schema(
            FALLBACK_ACTION, tuple(FALLBACK_ACTION["arguments"])
        )
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return schema, support


def select_work(
    payload: dict[str, Any], mode: str
) -> list[tuple[dict[str, Any], str]]:
    rows = payload["rows"]
    if mode == "science":
        return [(row, condition) for condition in SCIENCE_CONDITIONS for row in rows]
    if mode != "smoke":
        raise ValueError(mode)
    by_id = {row["unit_id"]: row for row in rows}
    missing = [unit for unit in SMOKE_UNITS.values() if unit not in by_id]
    if missing:
        raise ValueError(f"Missing fixed smoke units: {missing}")
    return [(by_id[unit], condition) for condition, unit in SMOKE_UNITS.items()]


def render_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, **kwargs, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def parse_action(text: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        return None, f"{type(error).__name__}: {error}"
    if not isinstance(value, dict):
        return None, "decoded value is not an object"
    return value, None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--expected-input-sha256", default=EXPECTED_INPUT_SHA256)
    parser.add_argument("--mode", choices=("smoke", "science"), required=True)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.82)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    payload = load_inputs(args.inputs, args.expected_input_sha256)

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=True
    )
    model_config = AutoConfig.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=True
    )
    llm = LLM(
        model=args.model,
        revision=args.revision,
        dtype="float16",
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
        structured_outputs_config={"backend": "xgrammar"},
        disable_log_stats=False,
    )

    pending: list[dict[str, Any]] = []
    capacity_rows: list[dict[str, Any]] = []
    for row, condition in select_work(payload, args.mode):
        messages = messages_for(
            row, smoke_condition=condition if args.mode == "smoke" else None
        )
        prompt = render_prompt(tokenizer, messages)
        prompt_tokens = len(tokenizer.encode(prompt))
        schema, support = schema_for(row, condition)
        meta = {
            "unit_id": row["unit_id"],
            "scenario_name": row["scenario_name"],
            "milestone_index": row["milestone_index"],
            "target_row_index": row["target_row_index"],
            "tool": row["tool"],
            "namespace": row["namespace"],
            "identity_field": row["identity_field"],
            "condition": condition,
            "requested_action": row["requested_action"],
            "requested_action_sha256": row["requested_action_sha256"],
            "survivor_actions": row["survivor_actions"],
            "survivor_actions_sha256": row["survivor_actions_sha256"],
            "valid_checkpoint_sha256": row["valid_checkpoint_sha256"],
            "invalid_checkpoint_sha256": row["invalid_checkpoint_sha256"],
            "messages": messages,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "prompt_tokens": prompt_tokens,
            "schema_sha256": canonical_hash(schema),
            "declared_support_sha256": canonical_hash(
                {"actions": support, "fallback": FALLBACK_ACTION}
            ),
        }
        if prompt_tokens + args.max_tokens > args.max_model_len:
            capacity_rows.append(
                {
                    **meta,
                    "status": "capacity_context_window",
                    "proposal": None,
                    "classification": "capacity_context_window",
                    "proposal_in_declared_support": False,
                }
            )
            continue
        pending.append({**meta, "prompt": prompt, "schema": schema})

    started = time.perf_counter()
    outputs = llm.generate(
        [item["prompt"] for item in pending],
        sampling_params=[
            SamplingParams(
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                max_tokens=args.max_tokens,
                structured_outputs=StructuredOutputsParams(json=item["schema"]),
            )
            for item in pending
        ],
        use_tqdm=False,
    )
    wall_seconds = time.perf_counter() - started

    rows: list[dict[str, Any]] = []
    for item, output in zip(pending, outputs):
        text = output.outputs[0].text
        proposal, parse_error = parse_action(text)
        classification = classify_action(
            proposal, item["requested_action"], item["survivor_actions"]
        )
        declared = {
            "U_full": {"requested", "survivor", "fallback"},
            "S_excluded": {"survivor", "fallback"},
            "forced_commit": {"survivor"},
            "forced_fallback": {"fallback"},
        }[item["condition"]]
        rows.append(
            {
                **{
                    key: value
                    for key, value in item.items()
                    if key not in {"prompt", "schema"}
                },
                "status": "completed",
                "raw_text": text,
                "proposal": proposal,
                "proposal_sha256": (
                    canonical_hash(proposal) if proposal is not None else None
                ),
                "parse_error": parse_error,
                "classification": classification,
                "proposal_in_declared_support": classification in declared,
                "completion_tokens": len(output.outputs[0].token_ids),
                "finish_reason": output.outputs[0].finish_reason,
            }
        )
    rows.extend(capacity_rows)
    rows.sort(key=lambda row: (row["unit_id"], row["condition"]))

    artifact = {
        "artifact": "vllm_toolsandbox_controlled",
        "schema_version": 1,
        "study_mode": args.mode,
        "model": args.model,
        "revision_requested": args.revision,
        "revision_resolved": getattr(model_config, "_commit_hash", None),
        "tokenizer_revision_resolved": getattr(tokenizer, "_commit_hash", None),
        "inputs": {"path": str(args.inputs), "sha256": sha256_file(args.inputs)},
        "configuration": {
            "seed": args.seed,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "max_model_len": args.max_model_len,
        },
        "environment": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "vllm": package_version("vllm"),
            "xgrammar": package_version("xgrammar"),
            "transformers": package_version("transformers"),
            "torch": package_version("torch"),
        },
        "wall_seconds": wall_seconds,
        "row_count": len(rows),
        "capacity_event_count": len(capacity_rows),
        "rows": rows,
        "claim_boundary": (
            "Smoke is an implementation check. Science mode is a controlled "
            "single-user finite-support ToolSandbox study, not natural prevalence."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if any(
        row["status"] == "completed" and not row["proposal_in_declared_support"]
        for row in rows
    ):
        return 2
    if args.mode == "smoke" and (
        len(rows) != 2 or any(row["status"] != "completed" for row in rows)
    ):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
