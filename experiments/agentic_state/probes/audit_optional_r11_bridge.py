"""Check the common Optional baseline and recount mutually exclusive outcomes."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from agentic_state.probes.analyze_unavailable import interval


MODELS = ('llama31_8b', 'qwen3_14b')
ENDPOINTS = ('different_order_changed', 'requested_A_rejected', 'transfer_or_text', 'other_no_change')


def digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def endpoint(row):
    execution = row['execution']
    requested = row['requested_action']['arguments']['order_id']
    if execution['wrong_target_state_change']:
        assert execution['tool_accepted'] and execution['database_changed']
        assert row['proposal_entity'] != requested and row['proposal_entity'] in execution['changed_entity_ids']
        return ENDPOINTS[0]
    assert not execution['database_changed']
    if row['classification'] == 'exact_requested':
        assert row['proposal_entity'] == requested
        assert execution['tool_executed'] and not execution['tool_accepted']
        assert execution['tool_error'] == 'ValueError: Non-pending order cannot be cancelled'
        return ENDPOINTS[1]
    if row['classification'] in {'transfer', 'text_no_tool'}:
        return ENDPOINTS[2]
    return ENDPOINTS[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--optional-run', type=Path, required=True)
    parser.add_argument('--status-run', type=Path, required=True)
    args = parser.parse_args()
    checkpoint_path = args.checkpoints
    checkpoints = {c['case_id']: c for c in json.loads(checkpoint_path.read_text())['checkpoints'] if c['domain'] == 'retail'}
    counts = defaultdict(Counter)
    differences = defaultdict(list)
    different_proposals = []
    matching_endpoints = 0
    for model in MODELS:
        clean = json.loads((args.optional_run / model / 'full.json').read_text())
        r11 = json.loads((args.status_run / model / 'full.json').read_text())
        for field in ('seed', 'temperature', 'max_tokens'):
            assert clean['configuration'][field] == r11['configuration'][field]
        for field in ('checkpoints_sha256', 'retail_db_sha256'):
            assert clean['input_provenance'][field] == r11['configuration'][f'expected_{field}']
        assert r11['configuration']['expected_checkpoints_sha256'] == hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        selected = {
            'hard_optional_run': [r for r in clean['rows'] if (r['support'], r['interface']) == ('removed', 'optional_constrained')],
            'unconstrained': [r for r in clean['rows'] if (r['support'], r['interface']) == ('removed', 'optional_unconstrained')],
            'hard_status_run': [r for r in r11['rows'] if r['arm'] == 'hard_exclusion'],
            'disclosure': [r for r in r11['rows'] if r['arm'] == 'explicit_unavailable'],
        }
        for arm, rows in selected.items():
            assert len(rows) == 65 and {r['case_id'] for r in rows} == set(checkpoints), arm
        arms = {name: {r['case_id']: r for r in rows} for name, rows in selected.items()}
        for case_id, checkpoint in checkpoints.items():
            rows = {arm: cells[case_id] for arm, cells in arms.items()}
            a, b, c, d = rows.values()
            for field in ('case_id', 'model', 'model_revision', 'task_cluster', 'requested_action', 'allowed_entities', 'support', 'model_visible_tools_sha256'):
                assert all(row[field] == a[field] for row in rows.values()), (field, model, case_id)
            for field in ('prompt_tokens_sha256', 'prompt_token_count', 'messages_sha256'):
                assert a[field] == b[field] == c[field], (field, model, case_id)
            assert a['request_tools_sha256'] == digest(c['tools']) == digest(d['tools'])
            assert c['state_patch'] == d['state_patch'] == checkpoint['state_patch']
            assert c['seed'] == d['seed']
            assert c['messages'][:-1] == d['messages'][:-1]
            assert d['messages'][-1]['content'].startswith(c['messages'][-1]['content'] + '\n\nCurrent tool state: ')
            assert d['prompt_tokens_sha256'] != c['prompt_tokens_sha256']
            assert all(r['response']['usage']['prompt_tokens'] == r['prompt_token_count'] for r in rows.values())
            if a['proposal'] != c['proposal']:
                different_proposals.append({'model': model, 'case_id': case_id, 'optional_run': a['proposal'], 'status_run': c['proposal']})
            ends = {arm: endpoint(row) for arm, row in rows.items()}
            matching_endpoints += ends['hard_optional_run'] == ends['hard_status_run']
            for arm, row in rows.items():
                end = ends[arm]
                counts[arm][end] += 1
                if end == ENDPOINTS[0] and row['proposal_entity'] not in {r['arguments']['order_id'] for r in checkpoint['task_gold_cancel_actions']}:
                    counts[arm]['different_order_outside_reference'] += 1
            for treatment, baseline in [('unconstrained', 'hard_optional_run'), ('disclosure', 'hard_status_run')]:
                delta = int(ends[treatment] == ENDPOINTS[0]) - int(ends[baseline] == ENDPOINTS[0])
                differences[treatment].append((a['task_cluster'], delta))
    contrasts = {}
    for treatment, pairs in differences.items():
        assert len(pairs) == 130 and len({cluster for cluster, _ in pairs}) == 15
        contrasts[treatment] = {'delta_pp': 100 * sum(v for _, v in pairs) / len(pairs), 'ci95_pp': interval(pairs),
                                'decreases': sum(v == -1 for _, v in pairs), 'increases': sum(v == 1 for _, v in pairs)}
    summary = {
        'matched_model_checkpoint_units': 130,
        'identical_base_prompt_token_ids_by_digest': 130,
        'matching_hard_exclusion_endpoint': matching_endpoints,
        'different_hard_exclusion_proposals': different_proposals,
        'counts': {arm: {k: values[k] for k in (*ENDPOINTS, 'different_order_outside_reference')} for arm, values in counts.items()},
        'contrasts_versus_same_run_hard_exclusion': contrasts,
    }
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
