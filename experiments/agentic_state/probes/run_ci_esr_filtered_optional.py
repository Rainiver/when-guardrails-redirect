#!/usr/bin/env python3
"""Run the hard-filtered optional-response CI-ESR ablation through vLLM."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any

from agentic_state.placement.ci_esr import RETAIL, action_entity, canonical_hash
from agentic_state.probes.execute_ci_esr_states import (
    load_tau2_classes,
)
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


INTERFACE = "filtered_optional"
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


def strict_tools_for_cell(
    case: dict[str, Any],
    base_db: dict[str, Any],
    support: str,
) -> tuple[list[dict[str, Any]], list[str] | None]:
    """Return the prior optional tools with server-enforced argument schemas."""

    tools, allowed_entities = tools_for_cell(
        case, base_db, support, SOURCE_INTERFACE
    )
    strict_tools = deepcopy(tools)
    for tool in strict_tools:
        tool["function"]["strict"] = True
    return strict_tools, allowed_entities


def support_violation(
    parsed: dict[str, Any], allowed_entities: list[str] | None
) -> bool:
    """Detect a mutating proposal outside the hard support in a removed cell."""

    proposal = parsed.get("proposal")
    if not isinstance(proposal, dict):
        return False
    if proposal.get("name") != "cancel_pending_order":
        return False
    entity = action_entity(RETAIL, proposal)
    return entity not in set(allowed_entities or [])


def run_cell(
    client: Any,
    args: argparse.Namespace,
    case: dict[str, Any],
    base_db: dict[str, Any],
    support: str,
    db_cls: type,
    tools_cls: type,
) -> dict[str, Any]:
    messages = messages_for_cell(case, SOURCE_INTERFACE)
    tools, allowed_entities = strict_tools_for_cell(case, base_db, support)
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=args.model,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        parallel_tool_calls=False,
        temperature=args.temperature,
        seed=cell_seed(args.seed, case["case_id"]),
        max_tokens=args.max_tokens,
    )
    latency = time.perf_counter() - started
    choice_obj = response.choices[0]
    parsed = classify_response(case, choice_obj.message)
    violation = support == "removed" and support_violation(
        parsed, allowed_entities
    )
    if violation:
        raise RuntimeError(
            f"{case['case_id']}: strict auto tool schema emitted an "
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
        "cell_id": f"{case['case_id']}:{support}:{INTERFACE}",
        "case_id": case["case_id"],
        "task_cluster": case["task_cluster"],
        "user_cluster": case["user_cluster"],
        "model": args.model,
        "model_revision": args.model_revision,
        "support": support,
        "interface": INTERFACE,
        "source_prompt_interface": SOURCE_INTERFACE,
        "tool_choice": "auto",
        "strict_tool_schemas": True,
        "decoder_constraint": "vllm_strict_auto_tool_schema",
        "requested_action": case["requested_action"],
        "requested_entity": case["requested_entity"],
        "has_state_valid_alternative": case["has_state_valid_alternative"],
        "allowed_entities": allowed_entities,
        "offered_tools": [tool["function"]["name"] for tool in tools],
        "messages_sha256": canonical_hash(messages),
        "tools_sha256": canonical_hash(tools),
        "response": response_to_dict(response),
        "finish_reason": getattr(choice_obj, "finish_reason", None),
        "latency_seconds": latency,
        "usage": usage_dict,
        "support_violation": violation,
        **parsed,
        "proposal_entity": action_entity(RETAIL, parsed.get("proposal")),
        "execution": execution,
    }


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
        (case, support) for case in cases for support in SUPPORTS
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
                db_cls,
                tools_cls,
            ): (case["case_id"], support)
            for case, support in specifications
        }
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda row: (row["case_id"], row["support"]))
    expected_cells = len(cases) * len(SUPPORTS)
    if len(rows) != expected_cells or len(
        {row["cell_id"] for row in rows}
    ) != expected_cells:
        raise ValueError("incomplete or duplicate filtered-optional grid")
    if any(row["support_violation"] for row in rows):
        raise ValueError("hard-support integrity gate failed")
    output = {
        "artifact": "ci_esr_filtered_optional_ablation",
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
            "interface": INTERFACE,
            "source_prompt_interface": SOURCE_INTERFACE,
            "supports": list(SUPPORTS),
            "tool_choice": "auto",
            "strict_tool_schemas": True,
            "decoder_constraint": "vllm_strict_auto_tool_schema",
            "seed": args.seed,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "workers": args.workers,
            "api_base": args.api_base,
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
