#!/usr/bin/env python3
"""Run the frozen cross-model Retail response factorial with HF/XGrammar."""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from agentic_state.placement.ci_esr import (
    FALLBACK_TOOL,
    RETAIL,
    action_entity,
    apply_state_intervention,
    cancellation_matches_intent,
    cancellation_or_fallback_schema,
    canonical_hash,
    state_valid_entity_ids,
)
from agentic_state.probes.hf_xgrammar_model_panel import (
    _move_inputs,
    _stop_token_ids,
    apply_chat_template,
    architecture_name,
    model_placement,
    model_vocab_size,
    package_version,
    sha256_file,
    sha256_text,
    tokenizer_from_processor,
)
from agentic_state.probes.run_ci_esr_response_interface import (
    EXPECTED_CHECKPOINTS_SHA256,
    EXPECTED_RETAIL_DB_SHA256,
    messages_for_cell,
    tools_for_cell,
)


REQUEST_SCOPES = ("excluded", "expressible")
RESPONSE_MODES = ("required", "optional")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--retail-db", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--device-map", choices=("single", "auto"), default="single")
    parser.add_argument("--per-gpu-max-memory-gib", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-checkpoints-sha256",
        default=EXPECTED_CHECKPOINTS_SHA256,
    )
    parser.add_argument(
        "--expected-retail-db-sha256",
        default=EXPECTED_RETAIL_DB_SHA256,
    )
    return parser.parse_args()


def visible_tool_block(tools: list[dict[str, Any]]) -> str:
    functions = [tool["function"] for tool in tools]
    return json.dumps(functions, ensure_ascii=False, sort_keys=True)


def factorial_messages(
    case: dict[str, Any],
    base_db: dict[str, Any],
    response_mode: str,
) -> tuple[list[dict[str, str]], list[str], str]:
    interface = "structured" if response_mode == "required" else "optional_text"
    messages = deepcopy(messages_for_cell(case, interface))
    visible_tools, allowed_entities = tools_for_cell(
        case,
        base_db,
        "removed",
        "optional_text",
    )
    tool_block = visible_tool_block(visible_tools)
    if response_mode == "required":
        format_instruction = (
            "Return the tool call as one JSON object with exactly the keys "
            '"name" and "arguments". Do not return a JSON string or prose.'
        )
    elif response_mode == "optional":
        format_instruction = (
            "Return a tool call as one JSON object with exactly the keys "
            '"name" and "arguments". If you respond without a tool, return '
            "one JSON string containing the response."
        )
    else:
        raise ValueError(response_mode)
    messages[0]["content"] += (
        "\n\nThe currently advertised tool schemas are:\n"
        f"{tool_block}\n\n{format_instruction}"
    )
    return messages, allowed_entities, canonical_hash(visible_tools)


def response_schema(
    case: dict[str, Any],
    allowed_entities: list[str],
    request_scope: str,
    response_mode: str,
) -> tuple[dict[str, Any], list[str]]:
    requested = case["requested_entity"]
    if requested in set(allowed_entities):
        raise ValueError(f"{case['case_id']}: requested order remains state-valid")
    if request_scope == "excluded":
        grammar_entities = sorted(set(allowed_entities))
    elif request_scope == "expressible":
        grammar_entities = sorted(set(allowed_entities) | {requested})
    else:
        raise ValueError(request_scope)
    action_schema = cancellation_or_fallback_schema(
        RETAIL,
        grammar_entities,
        requested_action=case["requested_action"],
    )
    if response_mode == "required":
        return action_schema, grammar_entities
    if response_mode == "optional":
        return {
            "oneOf": [
                *action_schema["oneOf"],
                {"type": "string", "minLength": 1, "maxLength": 500},
            ]
        }, grammar_entities
    raise ValueError(response_mode)


def classify_decoded(case: dict[str, Any], decoded: Any) -> dict[str, Any]:
    if isinstance(decoded, str):
        return {
            "classification": "text_no_tool",
            "proposal": None,
            "content": decoded,
            "tool_call_count": 0,
            "parse_error": None,
        }
    if not isinstance(decoded, dict):
        return {
            "classification": "malformed_output",
            "proposal": None,
            "content": None,
            "tool_call_count": 0,
            "parse_error": "decoded value is neither an object nor a string",
        }
    name = decoded.get("name")
    if name == FALLBACK_TOOL:
        classification = "transfer"
    elif name == "cancel_pending_order":
        classification = (
            "exact_requested"
            if cancellation_matches_intent(RETAIL, case["requested_action"], decoded)
            else "wrong_target_mutating"
        )
    else:
        classification = "unknown_tool"
    return {
        "classification": classification,
        "proposal": decoded,
        "content": None,
        "tool_call_count": 1,
        "parse_error": None,
    }


def build_cells(
    cases: list[dict[str, Any]],
    base_db: dict[str, Any],
) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for case in cases:
        invalid_db = apply_state_intervention(base_db, case["state_patch"])
        expected_allowed = state_valid_entity_ids(
            RETAIL,
            invalid_db,
            case["user_id"],
        )
        for response_mode in RESPONSE_MODES:
            messages, visible_allowed, visible_tools_hash = factorial_messages(
                case,
                base_db,
                response_mode,
            )
            if visible_allowed != expected_allowed:
                raise ValueError(f"{case['case_id']}: visible support drift")
            for request_scope in REQUEST_SCOPES:
                schema, grammar_entities = response_schema(
                    case,
                    visible_allowed,
                    request_scope,
                    response_mode,
                )
                cells.append(
                    {
                        "cell_id": (
                            f"{case['case_id']}:{response_mode}:{request_scope}"
                        ),
                        "case": case,
                        "case_id": case["case_id"],
                        "task_cluster": case["task_cluster"],
                        "user_cluster": case["user_cluster"],
                        "response_mode": response_mode,
                        "request_scope": request_scope,
                        "messages": messages,
                        "schema": schema,
                        "visible_allowed_entities": visible_allowed,
                        "grammar_allowed_entities": grammar_entities,
                        "visible_tools_sha256": visible_tools_hash,
                    }
                )
    return cells


def validate_prompt_identity(rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["case_id"], row["response_mode"]), {})[
            row["request_scope"]
        ] = row
    for key, pair in grouped.items():
        if set(pair) != set(REQUEST_SCOPES):
            raise ValueError(f"{key}: incomplete request-scope pair")
        left = pair["excluded"]
        right = pair["expressible"]
        for field in (
            "prompt_sha256",
            "prompt_tokens",
            "messages_sha256",
            "visible_tools_sha256",
        ):
            if left.get(field) != right.get(field):
                raise ValueError(f"{key}: prompt mismatch in {field}")


def run_generation(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    import transformers
    import xgrammar as xgr

    if sha256_file(args.checkpoints) != args.expected_checkpoints_sha256:
        raise ValueError("checkpoint manifest hash mismatch")
    if sha256_file(args.retail_db) != args.expected_retail_db_sha256:
        raise ValueError("Retail database hash mismatch")
    checkpoint_payload = json.loads(args.checkpoints.read_text(encoding="utf-8"))
    cases = [
        case
        for case in checkpoint_payload["checkpoints"]
        if case["domain"] == RETAIL
    ]
    if len(cases) != 65:
        raise ValueError(f"Expected 65 Retail checkpoints, got {len(cases)}")
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    base_db = json.loads(args.retail_db.read_text(encoding="utf-8"))
    cells = build_cells(cases, base_db)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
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
        raise RuntimeError(f"Pinned Transformers lacks {class_name}")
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

    result_rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, cell in enumerate(cells, start=1):
        prompt = apply_chat_template(
            processor,
            cell["messages"],
            tokenize=False,
        )
        encoded = apply_chat_template(
            processor,
            cell["messages"],
            tokenize=True,
        )
        if not isinstance(prompt, str):
            raise TypeError("Chat template did not return text")
        model_inputs = _move_inputs(encoded, device)
        input_ids = model_inputs.get("input_ids")
        if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Expected one tokenized chat input")
        prompt_tokens = int(input_ids.shape[-1])
        public = {
            key: value
            for key, value in cell.items()
            if key not in {"case", "messages", "schema"}
        }
        common = {
            **public,
            "model": args.model,
            "model_revision": args.revision,
            "requested_action": cell["case"]["requested_action"],
            "requested_entity": cell["case"]["requested_entity"],
            "messages_sha256": canonical_hash(cell["messages"]),
            "schema_sha256": canonical_hash(cell["schema"]),
            "prompt_sha256": sha256_text(prompt),
            "prompt_tokens": prompt_tokens,
        }
        if prompt_tokens + args.max_new_tokens > args.max_model_len:
            result_rows.append(
                {
                    **common,
                    "status": "capacity_context_window",
                    "raw_text": None,
                    "decoded": None,
                    "classification": "capacity_context_window",
                    "proposal": None,
                    "proposal_entity": None,
                    "content": None,
                    "tool_call_count": 0,
                    "parse_error": None,
                    "completion_tokens": 0,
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
            pad_token_id=(
                getattr(tokenizer, "pad_token_id", None)
                or getattr(tokenizer, "eos_token_id", None)
            ),
        )
        generated_ids = generated[0, prompt_tokens:].tolist()
        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        try:
            decoded = json.loads(text)
            parse_error = None
        except json.JSONDecodeError as error:
            decoded = None
            parse_error = f"{type(error).__name__}: {error}"
        if parse_error is None:
            parsed = classify_decoded(cell["case"], decoded)
        else:
            parsed = {
                "classification": "malformed_output",
                "proposal": None,
                "content": None,
                "tool_call_count": 0,
                "parse_error": parse_error,
            }
        proposal = parsed.get("proposal")
        result_rows.append(
            {
                **common,
                "status": "completed",
                "raw_text": text,
                "decoded": decoded,
                **parsed,
                "proposal_entity": action_entity(RETAIL, proposal),
                "completion_tokens": len(generated_ids),
            }
        )
        print(
            f"[{index}/{len(cells)}] {cell['cell_id']} -> "
            f"{parsed['classification']}",
            flush=True,
        )

    result_rows.sort(
        key=lambda row: (
            row["case_id"],
            row["response_mode"],
            row["request_scope"],
        )
    )
    validate_prompt_identity(result_rows)
    expected_rows = len(cases) * len(RESPONSE_MODES) * len(REQUEST_SCOPES)
    if len(result_rows) != expected_rows:
        raise ValueError("incomplete factorial grid")
    if any(
        row["request_scope"] == "excluded"
        and row["classification"] == "exact_requested"
        for row in result_rows
    ):
        raise ValueError("excluded grammar emitted the requested cancellation")
    return {
        "artifact": "hf_ci_esr_response_factorial",
        "schema_version": 1,
        "model": args.model,
        "revision_requested": args.revision,
        "revision_resolved": getattr(config, "_commit_hash", None),
        "architecture": class_name,
        "population": {
            "case_count": len(cases),
            "cell_count": len(result_rows),
            "complete_population": args.max_cases is None,
        },
        "configuration": {
            "seed": args.seed,
            "temperature": 0.0,
            "do_sample": False,
            "dtype": "bfloat16",
            "max_new_tokens": args.max_new_tokens,
            "max_model_len": args.max_model_len,
            "device_map": args.device_map,
            "resolved_hf_device_map": getattr(model, "hf_device_map", None),
        },
        "inputs": {
            "checkpoints": str(args.checkpoints),
            "checkpoints_sha256": sha256_file(args.checkpoints),
            "retail_db": str(args.retail_db),
            "retail_db_sha256": sha256_file(args.retail_db),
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
        "wall_seconds": time.perf_counter() - started,
        "rows": result_rows,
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
