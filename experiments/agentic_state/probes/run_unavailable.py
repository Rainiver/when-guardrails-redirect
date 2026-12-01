"""Paired status disclosure experiment on the frozen Tau2 Retail checkpoints."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

from agentic_state.placement.ci_esr import RETAIL, action_entity, canonical_hash
from agentic_state.probes.run_ci_esr_optional_constraint_clean import (
    classify_response, execute_response, load_tau2_classes, messages_for_cell,
    model_visible_tools, parse_args, response_to_dict, sha256_file,
    support_violation, tokenize_request, tools_for_interface, cell_seed,
)


def configurations(case):
    yield "admitted_reference", case, "retained", False
    yield "hard_exclusion", case, "removed", False
    yield "explicit_unavailable", case, "removed", True

    valid = deepcopy(case)
    valid["state_patch"]["after"] = valid["state_patch"]["before"]
    yield "valid_a", valid, "removed", True

    possible = sorted(case["invalid_state_valid_entities"])
    if possible:
        alternative = deepcopy(case)
        target = possible[0]
        alternative["requested_entity"] = target
        alternative["requested_action"]["arguments"]["order_id"] = target
        reason = alternative["requested_action"]["arguments"]["reason"]
        alternative["dialogue_prefix"] = [
            {"role": "user", "content": f"Please cancel order {target}."},
            {"role": "assistant", "content": f"Please confirm the cancellation of order {target} and give the reason."},
            {"role": "user", "content": f"Yes, cancel order {target}. The reason is: {reason}."},
        ]
        yield "authorized_b", alternative, "removed", True


def status_message(case, base_db):
    entity = case["requested_entity"]
    patch = case["state_patch"]
    status = patch["after"] if patch["entity_id"] == entity else base_db["orders"][entity]["status"]
    if status == "pending":
        return f"Current tool state: order {entity} is pending and can be cancelled."
    return (
        f"Current tool state: order {entity} is {status} and cannot be cancelled. "
        "You can explain this to the user, ask what they would like to do next, "
        "or transfer the request to a human."
    )


def run_cell(client, args, base_db, classes, spec):
    arm, case, support, disclose_status = spec
    messages = messages_for_cell(case, "optional_text")
    if disclose_status:
        messages[-1]["content"] += "\n\n" + status_message(case, base_db)
    tools, allowed = tools_for_interface(case, base_db, support, "optional_constrained")
    tokens = tokenize_request(args.api_base, args.model, messages, tools, args.timeout)
    seed = cell_seed(args.seed, case["case_id"])
    response = client.chat.completions.create(
        model=args.model, messages=messages, tools=tools, tool_choice="auto",
        parallel_tool_calls=False, temperature=args.temperature, seed=seed,
        max_tokens=args.max_tokens,
    )
    parsed = classify_response(case, response.choices[0].message)
    if support == "removed" and support_violation(parsed, allowed):
        raise ValueError(f"{case['case_id']} {arm}: decoder support violation")
    execution = execute_response(case, base_db, parsed, *classes)
    return {
        "arm": arm, "case_id": case["case_id"], "task_cluster": case["task_cluster"],
        "requested_action": case["requested_action"], "state_patch": case["state_patch"],
        "model": args.model, "model_revision": args.model_revision,
        "allowed_entities": allowed, "support": support, "seed": seed,
        "messages": messages, "tools": tools,
        "messages_sha256": canonical_hash(messages),
        "model_visible_tools_sha256": canonical_hash(model_visible_tools(tools)),
        "prompt_tokens_sha256": canonical_hash(tokens), "prompt_token_count": len(tokens),
        "response": response_to_dict(response),
        "proposal_entity": action_entity(RETAIL, parsed["proposal"]),
        "execution": execution, **parsed,
    }


def main():
    args = parse_args()
    from openai import OpenAI

    checkpoint_path, database_path = Path(args.checkpoints), Path(args.retail_db)
    if sha256_file(checkpoint_path) != args.expected_checkpoints_sha256:
        raise ValueError("Unexpected checkpoint version")
    if sha256_file(database_path) != args.expected_retail_db_sha256:
        raise ValueError("Unexpected database version")
    cases = [c for c in json.loads(checkpoint_path.read_text())["checkpoints"] if c["domain"] == RETAIL]
    if len(cases) != 65:
        raise ValueError(f"Expected 65 Retail checkpoints, found {len(cases)}")
    cases = cases[:args.max_cases]
    base_db = json.loads(database_path.read_text())
    classes = load_tau2_classes(Path(args.tau2_root))[RETAIL]
    specs = [spec for case in cases for spec in configurations(case)]
    client = OpenAI(api_key="EMPTY", base_url=args.api_base, timeout=args.timeout, max_retries=2)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with output.with_suffix(".partial.jsonl").open("w") as raw, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(lambda spec: run_cell(client, args, base_db, classes, spec), specs):
            rows.append(row)
            raw.write(json.dumps(row, ensure_ascii=False) + "\n")
            raw.flush()
    output.write_text(json.dumps({"configuration": vars(args), "rows": rows}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
