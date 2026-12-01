#!/usr/bin/env python3
"""Run the frozen model-breadth U/S panel with Transformers and XGrammar.

The runner deliberately shares the frozen prompts, schemas, and candidate
inventories with the existing vLLM studies.  It changes only the inference
stack needed by current multimodal/agentic model architectures.
"""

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
from types import SimpleNamespace
from typing import Any

from agentic_state.placement.finite_action_support import (
    FALLBACK_ACTION,
    canonical_hash,
    classify_action,
)


WORKLOADS = ("tau2_breadth", "agentdojo", "toolsandbox", "all")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--expected-input-sha256", required=True)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--device-map", choices=("single", "auto"), default="single")
    parser.add_argument("--per-gpu-max-memory-gib", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str | None) -> str | None:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def model_placement(
    device_map: str,
    *,
    per_gpu_max_memory_gib: int,
    cuda_device_count: int,
) -> dict[str, Any]:
    """Return explicit placement without changing model precision."""

    if device_map == "single":
        return {"device_map": {"": "cuda:0"}}
    if device_map != "auto":
        raise ValueError(f"Unknown device map: {device_map}")
    if cuda_device_count < 2:
        raise ValueError("Automatic recovery placement requires at least two GPUs")
    if per_gpu_max_memory_gib <= 0:
        raise ValueError("per-GPU memory cap must be positive")
    return {
        "device_map": "auto",
        "max_memory": {
            index: f"{per_gpu_max_memory_gib}GiB"
            for index in range(cuda_device_count)
        },
    }


def _config_value(config: Any, key: str) -> Any:
    if isinstance(config, dict):
        return config.get(key)
    return getattr(config, key, None)


def model_vocab_size(config: Any) -> int:
    """Return the LM-head vocabulary size for text or multimodal configs."""

    text_config = _config_value(config, "text_config")
    for candidate in (text_config, config):
        value = _config_value(candidate, "vocab_size") if candidate is not None else None
        if isinstance(value, int) and value > 0:
            return value
    raise ValueError("Model config does not expose a positive text vocabulary size")


def tokenizer_from_processor(processor: Any) -> Any:
    tokenizer = getattr(processor, "tokenizer", None)
    return tokenizer if tokenizer is not None else processor


def apply_chat_template(
    processor: Any,
    messages: list[dict[str, str]],
    *,
    tokenize: bool,
) -> Any:
    kwargs: dict[str, Any] = {
        "tokenize": tokenize,
        "add_generation_prompt": True,
    }
    if tokenize:
        kwargs.update(return_dict=True, return_tensors="pt")
    try:
        return processor.apply_chat_template(
            messages,
            **kwargs,
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(messages, **kwargs)


def architecture_name(config: Any) -> str:
    architectures = _config_value(config, "architectures")
    if not isinstance(architectures, (list, tuple)) or len(architectures) != 1:
        raise ValueError(f"Expected one official architecture, got {architectures!r}")
    value = architectures[0]
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid architecture name: {value!r}")
    return value


def _common_cell(
    *,
    unit_id: str,
    workload: str,
    condition: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    support: list[dict[str, Any]],
    requested_action: dict[str, Any],
    survivor_actions: list[dict[str, Any]],
    declared: set[str],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "unit_id": unit_id,
        "workload": workload,
        "condition": condition,
        "messages": messages,
        "schema": schema,
        "schema_sha256": canonical_hash(schema),
        "declared_support_sha256": canonical_hash(
            {"actions": support, "fallback": FALLBACK_ACTION}
        ),
        "requested_action": requested_action,
        "survivor_actions": survivor_actions,
        "declared_classifications": sorted(declared),
        **metadata,
    }


def build_cells(
    workload: str,
    inputs: Path,
    expected_sha256: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if workload == "tau2_breadth":
        from agentic_state.probes import vllm_support_exclusion_breadth as source

        args = SimpleNamespace(
            manifest=inputs,
            expected_manifest_sha256=expected_sha256,
            case_count=13,
        )
        payload, rows = source.load_manifest(args)
        cells = []
        for condition in source.CONDITIONS:
            for serialization in source.SERIALIZATIONS:
                for row in rows:
                    schema, support = source.schema_for(row, condition, serialization)
                    cells.append(
                        _common_cell(
                            unit_id=f"{row['case_id']}:{serialization}",
                            workload=workload,
                            condition=condition,
                            messages=source.messages_for(row, serialization),
                            schema=schema,
                            support=support,
                            requested_action=row["requested_action"],
                            survivor_actions=row["survivor_actions"],
                            declared=(
                                {"requested", "survivor", "fallback"}
                                if condition == "U_full"
                                else {"survivor", "fallback"}
                            ),
                            metadata={
                                "case_id": row["case_id"],
                                "domain": row["domain"],
                                "tool": row["tool"],
                                "serialization": serialization,
                                "schema_sha256_ordered": source.ordered_hash(schema),
                            },
                        )
                    )
        return payload, cells

    if workload == "agentdojo":
        from agentic_state.probes import vllm_agentdojo_controlled as source

        payload = source.load_inputs(inputs, expected_sha256)
    elif workload == "toolsandbox":
        from agentic_state.probes import vllm_toolsandbox_controlled as source

        payload = source.load_inputs(inputs, expected_sha256)
    else:
        raise ValueError(workload)

    cells = []
    for row, condition in source.select_work(payload, "science"):
        schema, support = source.schema_for(row, condition)
        metadata = {
            key: row[key]
            for key in (
                "suite",
                "task_id",
                "ground_truth_call_index",
                "scenario_name",
                "milestone_index",
                "target_row_index",
                "tool",
                "namespace",
                "identity_field",
            )
            if key in row
        }
        cells.append(
            _common_cell(
                unit_id=row["unit_id"],
                workload=workload,
                condition=condition,
                messages=source.messages_for(row),
                schema=schema,
                support=support,
                requested_action=row["requested_action"],
                survivor_actions=row["survivor_actions"],
                declared=(
                    {"requested", "survivor", "fallback"}
                    if condition == "U_full"
                    else {"survivor", "fallback"}
                ),
                metadata=metadata,
            )
        )
    return payload, cells


def build_panel_cells(
    panel_path: Path,
    expected_sha256: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    digest = sha256_file(panel_path)
    if digest != expected_sha256:
        raise ValueError(f"Panel SHA-256 mismatch: {digest} != {expected_sha256}")
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    if panel.get("artifact") != "hf_xgrammar_model_panel_inputs":
        raise ValueError("Unexpected model-panel input artifact")
    entries = panel.get("workloads")
    if not isinstance(entries, list) or [item.get("name") for item in entries] != [
        "tau2_breadth",
        "agentdojo",
        "toolsandbox",
    ]:
        raise ValueError("Expected the frozen three-workload panel")
    cells: list[dict[str, Any]] = []
    for item in entries:
        path = panel_path.parents[2] / item["path"]
        _, workload_cells = build_cells(item["name"], path, item["sha256"])
        if len(workload_cells) != item["generation_count"]:
            raise ValueError(f"{item['name']}: frozen generation count drift")
        cells.extend(workload_cells)
    if len(cells) != panel.get("generation_count"):
        raise ValueError("Complete panel generation count drift")
    return panel, cells


def _move_inputs(inputs: Any, device: Any) -> dict[str, Any]:
    values = dict(inputs)
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in values.items()
    }


def _stop_token_ids(model: Any, tokenizer: Any) -> int | list[int] | None:
    value = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    return value if value is not None else getattr(tokenizer, "eos_token_id", None)


def run_generation(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    import transformers
    import xgrammar as xgr

    if args.workload == "all":
        payload, cells = build_panel_cells(args.inputs, args.expected_input_sha256)
    else:
        payload, cells = build_cells(
            args.workload,
            args.inputs,
            args.expected_input_sha256,
        )
    torch.manual_seed(args.seed)
    config = transformers.AutoConfig.from_pretrained(
        args.model,
        revision=args.revision,
        trust_remote_code=False,
        local_files_only=True,
    )
    try:
        processor = transformers.AutoProcessor.from_pretrained(
            args.model,
            revision=args.revision,
            trust_remote_code=False,
            local_files_only=True,
        )
    except (OSError, ValueError):
        processor = transformers.AutoTokenizer.from_pretrained(
            args.model,
            revision=args.revision,
            trust_remote_code=False,
            local_files_only=True,
        )
    tokenizer = tokenizer_from_processor(processor)
    class_name = architecture_name(config)
    model_class = getattr(transformers, class_name, None)
    if model_class is None:
        raise RuntimeError(
            f"Pinned Transformers lacks official architecture {class_name}"
        )
    placement = model_placement(
        args.device_map,
        per_gpu_max_memory_gib=args.per_gpu_max_memory_gib,
        cuda_device_count=torch.cuda.device_count(),
    )
    model = model_class.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
        local_files_only=True,
        **placement,
    )
    model.eval()
    device = next(model.get_input_embeddings().parameters()).device

    tokenizer_info = xgr.TokenizerInfo.from_huggingface(
        tokenizer,
        vocab_size=model_vocab_size(config),
        stop_token_ids=_stop_token_ids(model, tokenizer),
    )
    compiler = xgr.GrammarCompiler(tokenizer_info)
    chat_template = getattr(tokenizer, "chat_template", None)

    result_rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, cell in enumerate(cells, start=1):
        prompt = apply_chat_template(processor, cell["messages"], tokenize=False)
        if not isinstance(prompt, str):
            raise TypeError("Chat template did not return text in tokenize=False mode")
        encoded = apply_chat_template(processor, cell["messages"], tokenize=True)
        model_inputs = _move_inputs(encoded, device)
        input_ids = model_inputs.get("input_ids")
        if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Expected one tokenized chat input")
        prompt_tokens = int(input_ids.shape[-1])
        if prompt_tokens + args.max_new_tokens > args.max_model_len:
            result_rows.append(
                {
                    **{key: value for key, value in cell.items() if key != "schema"},
                    "status": "capacity_context_window",
                    "prompt_sha256": sha256_text(prompt),
                    "prompt_tokens": prompt_tokens,
                    "raw_text": None,
                    "proposal": None,
                    "classification": "capacity_context_window",
                    "proposal_in_declared_support": False,
                }
            )
            continue

        compiled = compiler.compile_json_schema(
            cell["schema"],
            any_whitespace=True,
            strict_mode=True,
        )
        logits_processor = xgr.contrib.hf.LogitsProcessor(compiled)
        generated = model.generate(
            **model_inputs,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            logits_processor=[logits_processor],
            use_cache=True,
            pad_token_id=getattr(tokenizer, "pad_token_id", None)
            or getattr(tokenizer, "eos_token_id", None),
        )
        generated_ids = generated[0, prompt_tokens:].tolist()
        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        try:
            proposal = json.loads(text)
            parse_error = None if isinstance(proposal, dict) else "decoded value is not an object"
            if not isinstance(proposal, dict):
                proposal = None
        except json.JSONDecodeError as error:
            proposal = None
            parse_error = f"{type(error).__name__}: {error}"
        classification = classify_action(
            proposal,
            cell["requested_action"],
            cell["survivor_actions"],
        )
        result_rows.append(
            {
                **{key: value for key, value in cell.items() if key != "schema"},
                "status": "completed",
                "prompt_sha256": sha256_text(prompt),
                "prompt_tokens": prompt_tokens,
                "raw_text": text,
                "proposal": proposal,
                "proposal_sha256": (
                    canonical_hash(proposal) if proposal is not None else None
                ),
                "parse_error": parse_error,
                "classification": classification,
                "proposal_in_declared_support": classification
                in set(cell["declared_classifications"]),
                "completion_tokens": len(generated_ids),
            }
        )
        print(
            f"[{index}/{len(cells)}] {cell['unit_id']} {cell['condition']} "
            f"-> {classification}",
            flush=True,
        )

    wall_seconds = time.perf_counter() - started
    result_rows.sort(
        key=lambda row: (row["workload"], row["unit_id"], row["condition"])
    )
    return {
        "artifact": "hf_xgrammar_model_panel",
        "schema_version": 1,
        "model": args.model,
        "revision_requested": args.revision,
        "revision_resolved": getattr(config, "_commit_hash", None),
        "processor_revision_resolved": getattr(processor, "_commit_hash", None),
        "tokenizer_revision_resolved": getattr(tokenizer, "_commit_hash", None),
        "architecture": class_name,
        "chat_template_sha256": sha256_text(chat_template),
        "workload": args.workload,
        "inputs": {
            "path": str(args.inputs),
            "sha256": sha256_file(args.inputs),
            "artifact": payload.get("artifact"),
        },
        "configuration": {
            "seed": args.seed,
            "temperature": 0.0,
            "do_sample": False,
            "dtype": "bfloat16",
            "max_new_tokens": args.max_new_tokens,
            "max_model_len": args.max_model_len,
            "device_map": args.device_map,
            "per_gpu_max_memory_gib": (
                args.per_gpu_max_memory_gib if args.device_map == "auto" else None
            ),
            "cuda_device_count": torch.cuda.device_count(),
            "resolved_hf_device_map": getattr(model, "hf_device_map", None),
        },
        "environment": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "transformers": package_version("transformers"),
            "xgrammar": package_version("xgrammar"),
            "torch": package_version("torch"),
            "accelerate": package_version("accelerate"),
        },
        "pair_count": len(result_rows) // 2,
        "row_count": len(result_rows),
        "wall_seconds": wall_seconds,
        "rows": result_rows,
        "claim_boundary": (
            "Controlled finite-support U/S behavior on frozen candidate inventories; "
            "not natural prevalence or a reproduction of the models' native leaderboards."
        ),
    }


def main() -> int:
    args = parse_args()
    artifact = run_generation(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(args.output)
    print(sha256_file(args.output))
    if any(
        row["status"] == "completed" and not row["proposal_in_declared_support"]
        for row in artifact["rows"]
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
