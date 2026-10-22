"""Development smoke across built-in and synthetic tables, without downloads/API."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_diabetes, make_classification, make_regression


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    jobs = []
    for name, loader, kind in [('iris', load_iris, True), ('wine', load_wine, True), ('cancer', load_breast_cancer, True), ('diabetes', load_diabetes, False)]:
        bunch = loader()
        jobs.append((name, pd.DataFrame(bunch.data, columns=[f'feature_{i}' for i in range(bunch.data.shape[1])]), bunch.target, kind, False))
    for name, kind in [('imbalanced', True), ('missing_categories', True), ('signed_regression', False), ('temporal_entities', False)]:
        if kind:
            X, y = make_classification(n_samples=600, n_features=8, n_informative=5, weights=[.92, .08] if name=='imbalanced' else [.5, .5], random_state=123)
        else:
            X, y = make_regression(n_samples=600, n_features=8, n_informative=5, noise=4, random_state=123)
        frame = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        if name == 'missing_categories':
            frame['segment'] = rng.choice(['one', 'two', 'three'], len(frame))
            frame.loc[rng.random(len(frame))<.3, 'feature_0'] = np.nan
        temporal = name == 'temporal_entities'
        if temporal:
            frame['observation_period'] = np.repeat(np.arange(1, 7), 100)
            frame['entity'] = np.tile(np.arange(100), 6)
            effects = rng.normal(0, 30, 100)
            y = effects[frame.entity.to_numpy()]+frame.feature_0.to_numpy()+rng.normal(0, 1, len(frame))
        jobs.append((name, frame, y, kind, temporal))
    results = []
    entry = Path(__file__).resolve().parent.parent/'solution.py'
    for name, X, y, classification, temporal in jobs:
        folder = root/name
        folder.mkdir()
        X.insert(0, 'row_id', np.arange(len(X)))
        X['response'] = y
        order = np.arange(len(X)) if temporal else rng.permutation(len(X))
        cut = 500 if temporal else int(.8*len(X))
        train = X.iloc[order[:cut]]
        test = X.iloc[order[cut:]].drop(columns='response')
        train.to_csv(folder/'train.csv', index=False)
        test.to_csv(folder/'test.csv', index=False)
        pd.DataFrame({'row_id': test.row_id, 'response': 0}).to_csv(folder/'sample_submission.csv', index=False)
        pd.DataFrame({'feature': X.columns, 'role': ['id']+['feature']*(len(X.columns)-2)+['target'],
                      'dtype': ['category' if X[c].dtype == object else 'numeric' for c in X]}).to_csv(folder/'data_dictionary.csv', index=False)
        (folder/'task.md').write_text('# Development table\n## Метрика\n'+('Macro F1' if classification else 'RMSE'))
        with (folder/'process.log').open('w') as log:
            result = subprocess.run([sys.executable, str(entry), str(folder/'task.md'), '--offline', '--threads', '1',
                '--time-budget', '35', '--max-trials', '3', '--initial-trials', '1', '--run-dir', str(folder/'run')], stdout=log, stderr=log, timeout=50)
        report_file = folder/'run/report.json'
        report = json.loads(report_file.read_text()) if report_file.exists() else {}
        values = {'name': name, 'returncode': result.returncode, 'split': report.get('split', {}).get('strategy'),
                  'final_fit': report.get('final_fit', {}).get('status'), 'score': (report.get('best') or {}).get('score'),
                  'metric': report.get('task', {}).get('metric'), 'seconds': report.get('seconds')}
        results.append(values)
        print(json.dumps(values), flush=True)
        (root/'summary.json').write_text(json.dumps(results, indent=2))
    if any(r['returncode'] or r['final_fit'] != 'ok' for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
