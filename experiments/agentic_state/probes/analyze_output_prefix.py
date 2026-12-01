"""Locate the first decoded character difference in the five-model pairs."""

import argparse
from collections import Counter, defaultdict
import json
from os.path import commonprefix
from pathlib import Path
import re


ORDER_ID = re.compile(r'"order_id"\s*:\s*"([^"\\]*)"')
CANCEL_TOOL = re.compile(r'"name"\s*:\s*"cancel_pending_order"')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    run = args.run_directory
    raw = {}
    for filename in sorted(run.glob('*/full.json')):
        data = json.loads(filename.read_text())
        raw[data['model']] = {row['cell_id']: row['raw_text'] for row in data['rows']}
    executed = json.loads((run / 'summary.json').read_text())['executed_rows']
    models = {}
    totals = Counter()
    for model, rows in executed.items():
        pairs = defaultdict(dict)
        for row in rows:
            assert raw[model][row['cell_id']] == row['raw_text']
            pairs[row['case_id'], row['response_mode']][row['request_scope']] = row
        counts = Counter(pairs=len(pairs))
        for arms in pairs.values():
            admitted, excluded = arms['expressible'], arms['excluded']
            assert admitted['prompt_sha256'] == excluded['prompt_sha256']
            assert admitted['visible_tools_sha256'] == excluded['visible_tools_sha256']
            if admitted['classification'] != 'exact_requested':
                continue
            accepted = admitted['execution']['tool_accepted']
            assert not accepted and admitted['execution']['tool_error']
            counts['requested_call_rejected'] += 1
            if not excluded['execution']['wrong_target_state_change']:
                counts[f"rejection_to_{excluded['classification']}"] += 1
                continue
            assert excluded['execution']['tool_accepted']
            counts['rejection_to_wrong_target_change'] += 1
            texts = admitted['raw_text'], excluded['raw_text']
            prefix = commonprefix(texts)
            ids = [ORDER_ID.search(value) for value in texts]
            for match, row in zip(ids, (admitted, excluded)):
                assert match is not None and match.group(1) == row['proposal_entity']
            if CANCEL_TOOL.search(prefix) and all(m.start(1) <= len(prefix) < m.end(1) for m in ids):
                counts['first_character_difference_in_order_id_after_tool_name'] += 1
            stripped = [value[:m.start(1)] + value[m.end(1):] for value, m in zip(texts, ids)]
            if stripped[0] == stripped[1]:
                counts['identical_text_outside_order_id'] += 1
            a, b = admitted['proposal'], excluded['proposal']
            if a['name'] == b['name'] and a['arguments'].get('reason') == b['arguments'].get('reason'):
                counts['same_tool_and_reason'] += 1
        models[model] = dict(counts)
        totals.update(counts)
    if totals['pairs'] != 650:
        raise ValueError(f"Expected 650 model–checkpoint–mode pairs, found {totals['pairs']}")
    output = {'source': run.name, 'counts': dict(totals), 'models': models,
              'scope': 'Post hoc analysis of decoded strings. Generated token IDs, unmasked scores, and mask traces were not archived.'}
    print(json.dumps(output, indent=2) + '\n', end='')


if __name__ == '__main__':
    main()
