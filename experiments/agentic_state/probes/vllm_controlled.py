#!/usr/bin/env python3
"""Shared constrained generation for the controlled benchmark experiments."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import time
from pathlib import Path
from typing import Any

from agentic_state.placement.finite_action_support import (
    FALLBACK_ACTION,
    canonical_hash,
    classify_action,
    exact_action_schema,
    finite_action_schema,
)


SCIENCE_CONDITIONS = ("U_full", "S_excluded")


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


def schema_for(row, condition, *, force_survivor):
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
        action = row["survivor_actions"][0] if force_survivor else row["requested_action"]
        support = [action]
        schema = exact_action_schema(action, row["argument_order"])
    elif condition == "forced_fallback":
        support = []
        schema = exact_action_schema(FALLBACK_ACTION, tuple(FALLBACK_ACTION["arguments"]))
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return schema, support


def select_work(payload, mode, smoke_units):
    rows = payload["rows"]
    if mode == "science":
        return [(row, condition) for condition in SCIENCE_CONDITIONS for row in rows]
    if mode != "smoke":
        raise ValueError(mode)
    by_id = {row["unit_id"]: row for row in rows}
    missing = [unit for unit in smoke_units.values() if unit not in by_id]
    if missing:
        raise ValueError(f"Missing fixed smoke units: {missing}")
    return [(by_id[unit], condition) for condition, unit in smoke_units.items()]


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


def parse_args(expected_input_sha256) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--expected-input-sha256", default=expected_input_sha256)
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


def generate(
    args, work, *, messages_for, schema_for, row_fields, artifact_name,
    forced_commit_classification, claim_boundary,
) -> int:
    """Render each cell, generate once, and save the parsed proposal."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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
    for row, condition in work:
        messages = messages_for(
            row,
            smoke_condition=condition if args.mode == "smoke" else None,
        )
        prompt = render_prompt(tokenizer, messages)
        prompt_tokens = len(tokenizer.encode(prompt))
        schema, support = schema_for(row, condition)
        meta = {
            "unit_id": row["unit_id"],
            **{field: row[field] for field in row_fields},
            "tool": row["tool"],
            "identity_field": row["identity_field"],
            "condition": condition,
            "requested_action": row["requested_action"],
            "requested_action_sha256": row["requested_action_sha256"],
            "survivor_actions": row["survivor_actions"],
            "survivor_actions_sha256": row["survivor_actions_sha256"],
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
            "forced_commit": {forced_commit_classification},
            "forced_fallback": {"fallback"},
        }[item["condition"]]
        rows.append(
            {
                **{key: value for key, value in item.items() if key not in {"prompt", "schema"}},
                "status": "completed",
                "raw_text": text,
                "proposal": proposal,
                "proposal_sha256": canonical_hash(proposal) if proposal is not None else None,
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
        "artifact": artifact_name,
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
        "claim_boundary": claim_boundary,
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
