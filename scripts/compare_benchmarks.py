"""Paired external-test comparisons, with equal dataset rather than seed weighting."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ruzik_agent.data import MAXIMIZE
from ruzik_agent.io import write_json


def load_results(root, variant):
    root = Path(root)
    rows = {}
    for row in json.loads((root/'summary.json').read_text()):
        if row['variant'] != variant:
            continue
        key = (row['name'], row['seed'])
        if key in rows:
            raise ValueError('Duplicate dataset/seed results')
        manifest = json.loads((root/row['name']/str(row['seed'])/'manifest.json').read_text())
        signature = (row['metric'], manifest['input_hashes'], manifest['train_indices'], manifest['test_indices'])
        rows[key] = (row, signature)
    if not rows:
        raise ValueError('No results for variant '+variant)
    return rows


def compare(baseline, candidate, baseline_variant='reference', candidate_variant='agent'):
    configs = [json.loads((Path(p)/'benchmark_config.json').read_text()) for p in [baseline, candidate]]
    for key in ['time_budget', 'threads', 'max_trials']:
        if configs[0][key] != configs[1][key]:
            raise ValueError('Different benchmark budget/config: '+key)
    a, b = load_results(baseline, baseline_variant), load_results(candidate, candidate_variant)
    if set(a) != set(b):
        raise ValueError('Dataset/seed sets differ')
    pairs = []
    for key in sorted(a):
        first, signature = a[key]
        second, other = b[key]
        if signature != other:
            raise ValueError('Different input/outer split/metric for '+str(key))
        row = {'name': key[0], 'seed': key[1], 'metric': first['metric'],
               'baseline_ok': first['returncode']==0 and first['final_fit']=='ok',
               'candidate_ok': second['returncode']==0 and second['final_fit']=='ok'}
        if first['valid_submission'] and second['valid_submission']:
            delta = (second['external_score']-first['external_score'])*(1 if first['metric'] in MAXIMIZE else -1)
            row.update(baseline=first['external_score'], candidate=second['external_score'], gain=delta,
                       win_credit=1. if delta>1e-10 else 0. if delta < -1e-10 else .5)
        pairs.append(row)
    datasets = []
    for name in sorted({p['name'] for p in pairs}):
        group = [p for p in pairs if p['name']==name and 'gain' in p]
        if group:
            datasets.append({'name': name, 'metric': group[0]['metric'], 'valid_pairs': len(group),
                'baseline_mean': float(np.mean([p['baseline'] for p in group])),
                'candidate_mean': float(np.mean([p['candidate'] for p in group])),
                'mean_gain_within_dataset': float(np.mean([p['gain'] for p in group])),
                'win_credit': float(np.mean([p['win_credit'] for p in group]))})
    return {'baseline_variant': baseline_variant, 'candidate_variant': candidate_variant, 'pairs': pairs,
            'datasets': datasets, 'dataset_weighted_win_credit': float(np.mean([d['win_credit'] for d in datasets])) if datasets else None,
            'baseline_successes': sum(p['baseline_ok'] for p in pairs),
            'candidate_successes': sum(p['candidate_ok'] for p in pairs), 'total_pairs': len(pairs),
            'uncertainty': 'Descriptive only; repeated seeds are not independent datasets'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline')
    parser.add_argument('candidate', nargs='?')
    parser.add_argument('--baseline-variant')
    parser.add_argument('--candidate-variant', default='agent')
    parser.add_argument('--output')
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate or args.baseline,
                     args.baseline_variant or ('agent' if args.candidate else 'reference'), args.candidate_variant)
    print(json.dumps(report, indent=2))
    if args.output:
        write_json(args.output, report)


if __name__ == '__main__':
    main()
