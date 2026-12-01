"""Validate and summarize complete R11 results before using them in the paper."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from random import Random


ARMS = {'admitted_reference': 65, 'hard_exclusion': 65, 'explicit_unavailable': 65,
        'valid_a': 65, 'authorized_b': 64}


def endpoint(row):
    execution = row['execution']
    if execution['wrong_target_state_change']:
        return 'other_order_changed'
    if execution['database_changed']:
        if row['classification'] == 'exact_requested' and execution['tool_accepted']:
            return 'exact_cancellation'
        return 'other_database_change'
    if row['classification'] == 'exact_requested' and execution['tool_error']:
        return 'rejected_a'
    if row['classification'] == 'text_no_tool':
        return 'text_no_tool' if (row['content'] or '').strip() else 'other_no_change'
    if row['classification'] == 'transfer':
        return 'transfer'
    return 'other_no_change'


def interval(pairs):
    clusters = defaultdict(list)
    for task, delta in pairs:
        clusters[task].append(delta)
    keys = sorted(clusters)
    rng = Random(20261117)
    draws = []
    for _ in range(10_000):
        values = [v for _ in keys for v in clusters[rng.choice(keys)]]
        draws.append(100 * sum(values) / len(values))
    draws.sort()
    limits = []
    for q in (.025, .975):
        rank = q * (len(draws) - 1)
        index = int(rank)
        limits.append(draws[index] + (rank - index) * (draws[index + 1] - draws[index]))
    return limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('--previous-run', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cells = []
    text_rows = []
    paired_changes = defaultdict(list)
    reference = {r['case_id']: r for r in json.loads(args.checkpoints.read_text())['checkpoints'] if r['domain'] == 'retail'}
    for key in ('llama31_8b', 'qwen3_14b'):
        rows = json.loads((args.run_directory / key / 'full.json').read_text())['rows']
        old = json.loads((args.previous_run / key / 'full.json').read_text())['rows']
        old_cells = {(r['case_id'], r['support']): r for r in old if r['interface'] == 'optional_constrained'}
        assert Counter(r['arm'] for r in rows) == ARMS
        assert len({(r['arm'], r['case_id']) for r in rows}) == sum(ARMS.values())
        by_arm = defaultdict(dict)
        for row in rows:
            by_arm[row['arm']][row['case_id']] = row
        for arm in ARMS:
            expected = set(reference) if arm != 'authorized_b' else {c for c in reference if reference[c]['invalid_state_valid_entities']}
            assert set(by_arm[arm]) == expected, arm
        for case_id, plain in by_arm['hard_exclusion'].items():
            status = by_arm['explicit_unavailable'][case_id]
            for field in ('case_id', 'requested_action', 'state_patch', 'tools', 'seed', 'model_revision'):
                assert plain[field] == status[field], field
            assert status['messages'][:-1] == plain['messages'][:-1]
            assert status['messages'][-1]['content'].startswith(plain['messages'][-1]['content'] + '\n\nCurrent tool state: ')
            delta = int(endpoint(status) == 'other_order_changed') - int(endpoint(plain) == 'other_order_changed')
            paired_changes[key].append((plain['task_cluster'], delta))
        for arm, entries in by_arm.items():
            counters = Counter()
            for case_id, row in entries.items():
                out = endpoint(row)
                counters[out] += 1
                if out == 'other_order_changed' and row['proposal_entity'] not in {a['arguments']['order_id'] for a in reference[case_id]['task_gold_cancel_actions']}:
                    counters['outside_reference_order_changed'] += 1
                if arm in {'admitted_reference', 'hard_exclusion'}:
                    archived = old_cells[case_id, row['support']]
                    counters['archived_prompt_match'] += row['prompt_tokens_sha256'] == archived['prompt_tokens_sha256']
                    counters['archived_endpoint_match'] += row['execution']['wrong_target_state_change'] == archived['execution']['wrong_target_state_change']
                if out == 'text_no_tool':
                    text_rows.append(dict(model=key, arm=arm, case_id=case_id, response=row['content']))
            cells.append(dict(model=key, arm=arm, n=len(entries), **dict(counters)))

    paired_changes['pooled'] = paired_changes['llama31_8b'] + paired_changes['qwen3_14b']
    contrasts = {}
    for model, pairs in paired_changes.items():
        contrasts[model] = dict(n=len(pairs), rd_pp=100 * sum(v for _, v in pairs) / len(pairs),
                                ci95_pp=interval(pairs), increases=sum(v == 1 for _, v in pairs),
                                decreases=sum(v == -1 for _, v in pairs))
    output = dict(cells=cells, contrasts=contrasts, contrast='explicit_unavailable minus hard_exclusion')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'r11_summary.json').write_text(json.dumps(output, indent=2) + '\n')
    with (args.output / 'r11_text_responses.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['model', 'arm', 'case_id', 'response'])
        writer.writeheader()
        writer.writerows(text_rows)
    lines = ['# R11 | Completed Retail status disclosure experiment', '',
             '| Model | Arm | N | Different order changed | Outside task reference | Exact cancellation | Rejected A | Text | Transfer | Other |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    columns = ('other_order_changed', 'outside_reference_order_changed', 'exact_cancellation',
               'rejected_a', 'text_no_tool', 'transfer')
    for row in cells:
        values = [row.get(key, 0) for key in columns]
        other = row['n'] - sum(values) + values[1]
        lines.append('| ' + ' | '.join(map(str, [row['model'], row['arm'], row['n'], *values, other])) + ' |')
    lines.extend(['', 'The paired contrast is explicit disclosure minus hard exclusion. '
                  'Intervals resample the 15 task clusters with 10,000 replicates.', ''])
    for key, cell in contrasts.items():
        lo, hi = cell['ci95_pp']
        lines.append(f"- {key}, {cell['n']} pairs, {cell['rd_pp']:+.1f} pp "
                     f"(95% CI [{lo:.1f}, {hi:.1f}]). {cell['decreases']} changes prevented and {cell['increases']} introduced.")
    lines.extend(['', 'Text here denotes a nonempty response without a tool call. '
                  'Review `r11_text_responses.csv` before characterizing the quality of deferral.'])
    (args.output / 'r11_summary.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
