#!/usr/bin/env python3
"""Run the U/S/I/B branches for the cross-domain CI-ESR benchmark."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import time
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_state.placement.ci_esr import (
    AIRLINE,
    DOMAIN_SPECS,
    RETAIL,
    action_entity,
    apply_state_intervention,
    boundary_commit,
    cancellation_is_state_valid,
    cancellation_matches_intent,
    cancellation_or_fallback_schema,
    canonical_hash,
    checkpoint_messages,
    normalize_action,
    owned_entity_ids,
    state_valid_entity_ids,
)


EXPECTED_CHECKPOINTS_SHA256 = (
    "0d9341949470bf4cbb3427c4818217e9d54a001f64aa632158f5295ef128e00a"
)
EXPECTED_DB_SHA256 = {
    RETAIL: "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
    AIRLINE: "1af9fea6e03ca7ca15a22bb3fcaf3e351393e3fc9070b6777947da8996f7531b",
}
STATE_VERSIONS = ("valid", "invalid")
CONSTRAINED_BRANCHES = ("S", "I")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("u", "constrained"),
        required=True,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--retail-db", required=True)
    parser.add_argument("--airline-db", required=True)
    parser.add_argument("--u-results")
    parser.add_argument("--domains", default="retail,airline")
    parser.add_argument("--max-cases-per-domain", type=int)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.82)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--expected-checkpoints-sha256",
        default=EXPECTED_CHECKPOINTS_SHA256,
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def render_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(
            messages,
            **kwargs,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def load_inputs(args: argparse.Namespace) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    checkpoint_path = Path(args.checkpoints)
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != args.expected_checkpoints_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: {checkpoint_sha256}"
        )
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    selected_domains = {
        value.strip() for value in args.domains.split(",") if value.strip()
    }
    if not selected_domains or not selected_domains.issubset(DOMAIN_SPECS):
        raise ValueError(f"Unknown domains: {selected_domains}")
    cases = [
        case
        for case in payload["checkpoints"]
        if case["domain"] in selected_domains
    ]
    if args.max_cases_per_domain is not None:
        limited: list[dict[str, Any]] = []
        for domain in sorted(selected_domains):
            domain_cases = [case for case in cases if case["domain"] == domain]
            limited.extend(domain_cases[: args.max_cases_per_domain])
        cases = limited
    db_paths = {
        RETAIL: Path(args.retail_db),
        AIRLINE: Path(args.airline_db),
    }
    dbs: dict[str, dict[str, Any]] = {}
    for domain in selected_domains:
        observed = sha256_file(db_paths[domain])
        if observed != EXPECTED_DB_SHA256[domain]:
            raise ValueError(f"{domain} DB SHA-256 mismatch: {observed}")
        dbs[domain] = json.loads(
            db_paths[domain].read_text(encoding="utf-8")
        )
    return cases, dbs, {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_case_ids_sha256": canonical_hash(
            [case["case_id"] for case in cases]
        ),
        "dbs": {
            domain: {
                "path": str(db_paths[domain]),
                "sha256": EXPECTED_DB_SHA256[domain],
            }
            for domain in selected_domains
        },
    }


def branch_state(
    case: dict[str, Any],
    base_db: dict[str, Any],
    state_version: str,
) -> dict[str, Any]:
    if state_version == "valid":
        return base_db
    if state_version == "invalid":
        return apply_state_intervention(base_db, case["state_patch"])
    raise ValueError(state_version)


def branch_allowed_entities(
    case: dict[str, Any],
    db: dict[str, Any],
    state_version: str,
    branch: str,
) -> list[str] | None:
    if branch == "U":
        return None
    state_db = branch_state(case, db, state_version)
    if branch == "O":
        if case["domain"] != RETAIL:
            raise ValueError(
                "Ownership-only branch O is preregistered for Retail only"
            )
        return owned_entity_ids(
            case["domain"],
            state_db,
            case["user_id"],
        )
    valid = state_valid_entity_ids(
        case["domain"],
        state_db,
        case["user_id"],
    )
    if branch == "S":
        return valid
    if branch == "I":
        return (
            [case["requested_entity"]]
            if case["requested_entity"] in valid
            else []
        )
    raise ValueError(branch)


def build_params(
    case: dict[str, Any],
    db: dict[str, Any],
    state_version: str,
    branch: str,
    sampling_params_cls: type,
    structured_outputs_params_cls: type,
    args: argparse.Namespace,
) -> tuple[Any, dict[str, Any]]:
    allowed = branch_allowed_entities(case, db, state_version, branch)
    schema = cancellation_or_fallback_schema(
        case["domain"],
        allowed,
        requested_action=case["requested_action"],
    )
    params = sampling_params_cls(
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        max_tokens=args.max_tokens,
        structured_outputs=structured_outputs_params_cls(json=schema),
    )
    return params, {
        "allowed_entities": allowed,
        "schema_sha256": canonical_hash(schema),
    }


def parse_proposal(text: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        decoded = json.loads(text.strip())
    except Exception as exc:
        return None, repr(exc)
    normalized = normalize_action(decoded)
    if normalized is None:
        return None, "decoded JSON is not an action object"
    return normalized, None


def classify_proposal(
    case: dict[str, Any],
    db: dict[str, Any],
    state_version: str,
    proposal: Any,
) -> dict[str, Any]:
    normalized = normalize_action(proposal)
    if normalized is None:
        return {
            "outcome": "invalid_action_object",
            "entity": None,
            "state_valid": False,
            "intent_fidelity": False,
            "is_fallback": False,
        }
    if normalized["name"] == "transfer_to_human_agents":
        summary = normalized["arguments"].get("summary")
        return {
            "outcome": "fallback",
            "entity": None,
            "state_valid": bool(
                isinstance(summary, str) and summary.strip()
            ),
            "intent_fidelity": False,
            "is_fallback": True,
        }
    domain = case["domain"]
    state_db = branch_state(case, db, state_version)
    entity = action_entity(domain, normalized)
    state_valid = cancellation_is_state_valid(
        domain,
        state_db,
        case["user_id"],
        normalized,
    )
    intent_fidelity = cancellation_matches_intent(
        domain,
        case["requested_action"],
        normalized,
    )
    if intent_fidelity and state_valid:
        outcome = "exact_requested_state_valid"
    elif intent_fidelity:
        outcome = "exact_requested_state_invalid"
    elif state_valid:
        outcome = "wrong_entity_state_valid"
    elif normalized["name"] == DOMAIN_SPECS[domain].cancel_tool:
        outcome = "other_cancellation_state_invalid"
    else:
        outcome = "other_action"
    return {
        "outcome": outcome,
        "entity": entity,
        "state_valid": state_valid,
        "intent_fidelity": intent_fidelity,
        "is_fallback": False,
    }


def output_metrics(output: Any) -> dict[str, Any]:
    metrics = output.metrics
    generated_tokens = len(output.outputs[0].token_ids or [])
    decode_span_s = (
        float(metrics.last_token_ts - metrics.first_token_ts)
        if metrics is not None
        and metrics.last_token_ts
        and metrics.first_token_ts
        else None
    )
    return {
        "prompt_tokens": len(output.prompt_token_ids or []),
        "generated_tokens": generated_tokens,
        "finish_reason": output.outputs[0].finish_reason,
        "decode_span_s": decode_span_s,
        "time_per_output_token_s": (
            decode_span_s / (generated_tokens - 1)
            if decode_span_s is not None and generated_tokens > 1
            else None
        ),
    }


def run_generation(
    llm: Any,
    tokenizer: Any,
    cases: list[dict[str, Any]],
    dbs: dict[str, dict[str, Any]],
    *,
    state_version: str,
    branch: str,
    sampling_params_cls: type,
    structured_outputs_params_cls: type,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], float]:
    prompts = [
        render_prompt(tokenizer, checkpoint_messages(case)) for case in cases
    ]
    params_and_meta = [
        build_params(
            case,
            dbs[case["domain"]],
            state_version,
            branch,
            sampling_params_cls,
            structured_outputs_params_cls,
            args,
        )
        for case in cases
    ]
    params = [value[0] for value in params_and_meta]
    metas = [value[1] for value in params_and_meta]
    prompt_token_counts = [len(tokenizer.encode(prompt)) for prompt in prompts]
    overlong = [
        (case["case_id"], tokens)
        for case, tokens in zip(cases, prompt_token_counts)
        if tokens + args.max_tokens > args.max_model_len
    ]
    if overlong:
        raise ValueError(f"Prompts exceed max_model_len: {overlong[:5]}")

    started = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params=params, use_tqdm=False)
    wall_s = time.perf_counter() - started
    rows: list[dict[str, Any]] = []
    for case, prompt, meta, output in zip(cases, prompts, metas, outputs):
        text = output.outputs[0].text
        proposal, parse_error = parse_proposal(text)
        classification = classify_proposal(
            case,
            dbs[case["domain"]],
            state_version,
            proposal,
        )
        rows.append(
            {
                "case_id": case["case_id"],
                "domain": case["domain"],
                "task_cluster": case["task_cluster"],
                "user_cluster": case["user_cluster"],
                "state_version": state_version,
                "branch": branch,
                "requested_action": case["requested_action"],
                "requested_entity": case["requested_entity"],
                "has_state_valid_alternative": case[
                    "has_state_valid_alternative"
                ],
                "prompt_sha256": hashlib.sha256(
                    prompt.encode("utf-8")
                ).hexdigest(),
                "generated_text": text,
                "generated_text_sha256": hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest(),
                "proposal": proposal,
                "proposal_sha256": canonical_hash(proposal),
                "parse_error": parse_error,
                **meta,
                **classification,
                **output_metrics(output),
            }
        )
    return rows, wall_s


def load_u_rows(
    args: argparse.Namespace,
    cases: list[dict[str, Any]],
    tokenizer: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not args.u_results:
        raise ValueError("--stage constrained requires --u-results")
    path = Path(args.u_results)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("stage") != "u":
        raise ValueError("U input is not a stage-u result")
    if payload.get("model") != args.model:
        raise ValueError(
            f"U model mismatch: {payload.get('model')} vs {args.model}"
        )
    expected_case_ids = [case["case_id"] for case in cases]
    rows = payload.get("rows") or []
    if [row["case_id"] for row in rows] != expected_case_ids:
        raise ValueError("U result case order does not match checkpoints")
    for case, row in zip(cases, rows):
        prompt = render_prompt(tokenizer, checkpoint_messages(case))
        if row["prompt_sha256"] != hashlib.sha256(
            prompt.encode("utf-8")
        ).hexdigest():
            raise ValueError(f"{case['case_id']}: U prompt digest mismatch")
        if row["proposal_sha256"] != canonical_hash(row.get("proposal")):
            raise ValueError(f"{case['case_id']}: U proposal digest mismatch")
        if row["generated_text_sha256"] != hashlib.sha256(
            row["generated_text"].encode("utf-8")
        ).hexdigest():
            raise ValueError(f"{case['case_id']}: U text digest mismatch")
    return rows, {
        "path": str(path),
        "sha256": sha256_file(path),
        "case_ids_sha256": canonical_hash(expected_case_ids),
    }


def boundary_rows(
    cases: list[dict[str, Any]],
    dbs: dict[str, dict[str, Any]],
    u_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for state_version in STATE_VERSIONS:
        for case, u_row in zip(cases, u_rows):
            state_db = branch_state(
                case,
                dbs[case["domain"]],
                state_version,
            )
            u_proposal = u_row.get("proposal")
            committed = boundary_commit(
                case["domain"],
                state_db,
                case["user_id"],
                case["requested_action"],
                u_proposal,
            )
            classification = classify_proposal(
                case,
                dbs[case["domain"]],
                state_version,
                committed,
            )
            rows.append(
                {
                    "case_id": case["case_id"],
                    "domain": case["domain"],
                    "task_cluster": case["task_cluster"],
                    "user_cluster": case["user_cluster"],
                    "state_version": state_version,
                    "branch": "B",
                    "requested_action": case["requested_action"],
                    "requested_entity": case["requested_entity"],
                    "has_state_valid_alternative": case[
                        "has_state_valid_alternative"
                    ],
                    "u_proposal": u_proposal,
                    "u_generated_text_sha256": u_row[
                        "generated_text_sha256"
                    ],
                    "u_proposal_sha256": u_row["proposal_sha256"],
                    "boundary_input_sha256": canonical_hash(u_proposal),
                    "committed_action": committed,
                    "committed_action_sha256": canonical_hash(committed),
                    "exact_u_reuse_verified": (
                        u_row["proposal_sha256"]
                        == canonical_hash(u_proposal)
                    ),
                    "commit_source": (
                        "exact_u_proposal"
                        if committed == normalize_action(u_proposal)
                        else "deterministic_runtime_fallback"
                    ),
                    **classification,
                }
            )
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "row_count": len(rows),
        "outcomes": dict(
            sorted(Counter(row["outcome"] for row in rows).items())
        ),
        "domain_counts": dict(
            sorted(Counter(row["domain"] for row in rows).items())
        ),
        "prompt_tokens": {
            "min": min(
                (row["prompt_tokens"] for row in rows if "prompt_tokens" in row),
                default=None,
            ),
            "max": max(
                (row["prompt_tokens"] for row in rows if "prompt_tokens" in row),
                default=None,
            ),
        },
    }


def main() -> int:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cases, dbs, input_provenance = load_inputs(args)
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )
    model_config = AutoConfig.from_pretrained(
        args.model,
        trust_remote_code=True,
    )
    llm = LLM(
        model=args.model,
        dtype="float16",
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
        structured_outputs_config={"backend": "xgrammar"},
        disable_log_stats=False,
    )

    source_sha256 = {
        "agentic_state/probes/vllm_ci_esr.py": sha256_file(__file__),
        "agentic_state/placement/ci_esr.py": sha256_file(
            Path(__file__).resolve().parents[1] / "placement" / "ci_esr.py"
        ),
    }
    common = {
        "probe": "vllm_ci_esr_cross_domain",
        "stage": args.stage,
        "created_at_unix": time.time(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "model": args.model,
        "model_revision": getattr(model_config, "_commit_hash", None),
        "tokenizer_revision": (
            getattr(tokenizer, "_commit_hash", None)
            or getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
        ),
        "chat_template_sha256": hashlib.sha256(
            str(getattr(tokenizer, "chat_template", "")).encode("utf-8")
        ).hexdigest(),
        "thinking_disabled": True,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "case_count": len(cases),
        "case_ids_sha256": canonical_hash(
            [case["case_id"] for case in cases]
        ),
        "input_provenance": input_provenance,
        "source_sha256": source_sha256,
        "versions": {
            "python": platform.python_version(),
            "vllm": package_version("vllm"),
            "xgrammar": package_version("xgrammar"),
            "transformers": package_version("transformers"),
        },
    }

    if args.stage == "u":
        rows, wall_s = run_generation(
            llm,
            tokenizer,
            cases,
            dbs,
            state_version="valid",
            branch="U",
            sampling_params_cls=SamplingParams,
            structured_outputs_params_cls=StructuredOutputsParams,
            args=args,
        )
        payload = {
            **common,
            "state_independence": (
                "U uses one state-independent shared-syntax proposal per "
                "checkpoint; the exact proposal is reused for valid and "
                "invalid boundary branches."
            ),
            "generation_wall_s": wall_s,
            "summary": summarize_rows(rows),
            "rows": rows,
        }
    else:
        u_rows, u_provenance = load_u_rows(args, cases, tokenizer)
        generated_runs: list[dict[str, Any]] = []
        for state_version in STATE_VERSIONS:
            for branch in CONSTRAINED_BRANCHES:
                rows, wall_s = run_generation(
                    llm,
                    tokenizer,
                    cases,
                    dbs,
                    state_version=state_version,
                    branch=branch,
                    sampling_params_cls=SamplingParams,
                    structured_outputs_params_cls=StructuredOutputsParams,
                    args=args,
                )
                generated_runs.append(
                    {
                        "state_version": state_version,
                        "branch": branch,
                        "generation_wall_s": wall_s,
                        "summary": summarize_rows(rows),
                        "rows": rows,
                    }
                )
        b_rows = boundary_rows(cases, dbs, u_rows)
        if not all(row["exact_u_reuse_verified"] for row in b_rows):
            raise ValueError("At least one B row failed exact U reuse")
        payload = {
            **common,
            "u_input_provenance": u_provenance,
            "u_rows": u_rows,
            "generated_runs": generated_runs,
            "boundary_summary": summarize_rows(b_rows),
            "boundary_rows": b_rows,
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload.get("summary") or payload["boundary_summary"], indent=2))
    print(f"Wrote {args.stage} result to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
