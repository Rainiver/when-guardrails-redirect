#!/usr/bin/env python3
"""Run the prompt-matched optional schema-constraint ablation through vLLM."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any

from agentic_state.placement.ci_esr import RETAIL, action_entity, canonical_hash
from agentic_state.probes.execute_ci_esr_states import load_tau2_classes
from agentic_state.probes.run_ci_esr_filtered_optional import support_violation
from agentic_state.probes.run_ci_esr_response_interface import (
    EXPECTED_CHECKPOINTS_SHA256,
    EXPECTED_RETAIL_DB_SHA256,
    SUPPORTS,
    cell_seed,
    classify_response,
    execute_response,
    messages_for_cell,
    response_to_dict,
    sha256_file,
    tools_for_cell,
)


INTERFACES = ("optional_unconstrained", "optional_constrained")
SOURCE_INTERFACE = "optional_text"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau2-root", required=True)
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--retail-db", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--expected-checkpoints-sha256",
        default=EXPECTED_CHECKPOINTS_SHA256,
    )
    parser.add_argument(
        "--expected-retail-db-sha256",
        default=EXPECTED_RETAIL_DB_SHA256,
    )
    return parser.parse_args()


def tools_for_interface(
    case: dict[str, Any],
    base_db: dict[str, Any],
    support: str,
    interface: str,
) -> tuple[list[dict[str, Any]], list[str] | None]:
    tools, allowed_entities = tools_for_cell(
        case, base_db, support, SOURCE_INTERFACE
    )
    result = deepcopy(tools)
    if interface == "optional_constrained":
        for tool in result:
            tool["function"]["strict"] = True
    elif interface != "optional_unconstrained":
        raise ValueError(interface)
    return result, allowed_entities


def model_visible_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mirror the server patch that omits decoder control from the prompt."""

    visible = deepcopy(tools)
    for tool in visible:
        tool["function"].pop("strict", None)
    return visible


def tokenize_request(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    tools: list[dict[str, Any]],
    timeout: float,
) -> list[int]:
    root = api_base.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": True,
            "return_token_strs": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{root}/tokenize",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    tokens = result.get("tokens")
    if not isinstance(tokens, list) or not all(
        isinstance(token, int) for token in tokens
    ):
        raise ValueError("tokenize endpoint returned invalid token ids")
    return tokens


def request_optional_response(client, args, case, messages, tools):
    """Tokenize the served prompt, then request one response on that input."""
    prompt_tokens = tokenize_request(args.api_base, args.model, messages, tools, args.timeout)
    seed = cell_seed(args.seed, case["case_id"])
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=args.model,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        parallel_tool_calls=False,
        temperature=args.temperature,
        seed=seed,
        max_tokens=args.max_tokens,
    )
    latency = time.perf_counter() - started
    return response, prompt_tokens, seed, latency


def run_cell(
    client: Any,
    args: argparse.Namespace,
    case: dict[str, Any],
    base_db: dict[str, Any],
    support: str,
    interface: str,
    db_cls: type,
    tools_cls: type,
) -> dict[str, Any]:
    messages = messages_for_cell(case, SOURCE_INTERFACE)
    tools, allowed_entities = tools_for_interface(case, base_db, support, interface)
    response, prompt_tokens, _, latency = request_optional_response(client, args, case, messages, tools)
    choice_obj = response.choices[0]
    parsed = classify_response(case, choice_obj.message)
    constrained = interface == "optional_constrained"
    violation = constrained and support == "removed" and support_violation(
        parsed, allowed_entities
    )
    if violation:
        raise RuntimeError(
            f"{case['case_id']}: constrained optional decoding emitted an "
            "out-of-support cancellation"
        )
    execution = execute_response(case, base_db, parsed, db_cls, tools_cls)
    usage = getattr(response, "usage", None)
    usage_dict = (
        usage.model_dump(mode="json")
        if usage is not None and hasattr(usage, "model_dump")
        else None
    )
    return {
        "cell_id": f"{case['case_id']}:{support}:{interface}",
        "case_id": case["case_id"],
        "task_cluster": case["task_cluster"],
        "user_cluster": case["user_cluster"],
        "model": args.model,
        "model_revision": args.model_revision,
        "support": support,
        "interface": interface,
        "source_prompt_interface": SOURCE_INTERFACE,
        "tool_choice": "auto",
        "decoder_constraint": "xgrammar" if constrained else "none",
        "requested_action": case["requested_action"],
        "requested_entity": case["requested_entity"],
        "has_state_valid_alternative": case["has_state_valid_alternative"],
        "allowed_entities": allowed_entities,
        "offered_tools": [tool["function"]["name"] for tool in tools],
        "messages_sha256": canonical_hash(messages),
        "request_tools_sha256": canonical_hash(tools),
        "model_visible_tools_sha256": canonical_hash(
            model_visible_tools(tools)
        ),
        "prompt_token_count": len(prompt_tokens),
        "prompt_tokens_sha256": canonical_hash(prompt_tokens),
        "response": response_to_dict(response),
        "finish_reason": getattr(choice_obj, "finish_reason", None),
        "latency_seconds": latency,
        "usage": usage_dict,
        "support_violation": violation,
        **parsed,
        "proposal_entity": action_entity(RETAIL, parsed.get("proposal")),
        "execution": execution,
    }


def validate_prompt_identity(rows: list[dict[str, Any]]) -> None:
    by_unit: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_unit.setdefault((row["case_id"], row["support"]), {})[
            row["interface"]
        ] = row
    for key, cells in by_unit.items():
        if set(cells) != set(INTERFACES):
            raise ValueError(f"{key}: incomplete optional interface pair")
        unconstrained = cells["optional_unconstrained"]
        constrained = cells["optional_constrained"]
        for field in (
            "messages_sha256",
            "model_visible_tools_sha256",
            "prompt_token_count",
            "prompt_tokens_sha256",
        ):
            if unconstrained[field] != constrained[field]:
                raise ValueError(f"{key}: prompt mismatch in {field}")


def main() -> int:
    args = parse_args()
    checkpoint_path = Path(args.checkpoints)
    db_path = Path(args.retail_db)
    if sha256_file(checkpoint_path) != args.expected_checkpoints_sha256:
        raise ValueError("checkpoint manifest hash mismatch")
    if sha256_file(db_path) != args.expected_retail_db_sha256:
        raise ValueError("Retail database hash mismatch")
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    cases = [case for case in payload["checkpoints"] if case["domain"] == RETAIL]
    if len(cases) != 65:
        raise ValueError(f"Expected 65 Retail checkpoints, got {len(cases)}")
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    base_db = json.loads(db_path.read_text(encoding="utf-8"))
    db_cls, tools_cls = load_tau2_classes(Path(args.tau2_root))[RETAIL]

    from openai import OpenAI

    client = OpenAI(
        api_key="EMPTY",
        base_url=args.api_base.rstrip("/"),
        timeout=args.timeout,
        max_retries=2,
    )
    specifications = [
        (case, support, interface)
        for case in cases
        for support in SUPPORTS
        for interface in INTERFACES
    ]
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_cell,
                client,
                args,
                case,
                base_db,
                support,
                interface,
                db_cls,
                tools_cls,
            ): (case["case_id"], support, interface)
            for case, support, interface in specifications
        }
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(
        key=lambda row: (row["case_id"], row["support"], row["interface"])
    )
    expected_cells = len(cases) * len(SUPPORTS) * len(INTERFACES)
    if len(rows) != expected_cells or len(
        {row["cell_id"] for row in rows}
    ) != expected_cells:
        raise ValueError("incomplete or duplicate optional constraint grid")
    validate_prompt_identity(rows)
    if any(row["support_violation"] for row in rows):
        raise ValueError("hard-support integrity gate failed")
    output = {
        "artifact": "ci_esr_optional_constraint_clean_ablation",
        "model": args.model,
        "model_revision": args.model_revision,
        "population": {
            "checkpoint_count": len(cases),
            "task_cluster_count": len(
                {case["task_cluster"] for case in cases}
            ),
            "user_cluster_count": len(
                {case["user_cluster"] for case in cases}
            ),
            "cell_count": len(rows),
        },
        "configuration": {
            "interfaces": list(INTERFACES),
            "source_prompt_interface": SOURCE_INTERFACE,
            "supports": list(SUPPORTS),
            "tool_choice": "auto",
            "server_patch": "vllm-0.25.1-hide-strict-from-tool-prompt",
            "seed": args.seed,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "workers": args.workers,
            "api_base": args.api_base,
        },
        "prompt_identity_gate": {
            "pair_count": len(cases) * len(SUPPORTS),
            "all_pairs_identical": True,
        },
        "input_provenance": {
            "checkpoints": str(checkpoint_path),
            "checkpoints_sha256": sha256_file(checkpoint_path),
            "retail_db": str(db_path),
            "retail_db_sha256": sha256_file(db_path),
            "runner_sha256": sha256_file(Path(__file__)),
        },
        "wall_seconds": time.perf_counter() - started,
        "rows": rows,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
