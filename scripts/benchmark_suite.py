"""Paired external benchmark: score final CSV; never give test labels to the agent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import psutil
from sklearn.datasets import (load_iris, load_wine, load_breast_cancer, load_diabetes,
                              load_digits, make_classification, make_regression)
from sklearn.model_selection import train_test_split, GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ruzik_agent.data import load_task, MAXIMIZE, PROBABILITY_METRICS
from ruzik_agent.evaluation import evaluate
from ruzik_agent.io import write_json


def cases():
    result = []
    for name, loader, metric in [('iris', load_iris, 'macro_f1'), ('wine', load_wine, 'macro_f1'),
            ('cancer', load_breast_cancer, 'roc_auc'), ('digits', load_digits, 'accuracy'), ('diabetes', load_diabetes, 'rmse')]:
        data = loader()
        result.append({'name': name, 'X': pd.DataFrame(data.data, columns=[f'feature_{i}' for i in range(data.data.shape[1])]),
                       'y': pd.Series(data.target), 'metric': metric, 'source': 'sklearn.datasets.'+loader.__name__})
    for name, metric in [('imbalanced', 'f1'), ('missing_categories', 'macro_f1'), ('probabilities', 'log_loss'),
                         ('signed_regression', 'rmse'), ('linear_mae', 'mae'), ('linear_r2', 'r2'),
                         ('temporal_entities', 'rmse'), ('grouped_entities', 'rmse')]:
        rng = np.random.default_rng(123)
        if metric in {'f1', 'macro_f1', 'log_loss'}:
            X, y = make_classification(n_samples=600, n_features=8, n_informative=5,
                    weights=[.92, .08] if name=='imbalanced' else [.5, .5], random_state=123)
        else:
            X, y = make_regression(n_samples=600, n_features=8, n_informative=5, noise=4, random_state=123)
        frame = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        case = {'name': name, 'metric': metric, 'source': 'synthetic:v1:seed123'}
        if name == 'missing_categories':
            frame['segment'] = rng.choice(['one', 'two', 'three'], len(frame))
            frame.loc[rng.random(len(frame))<.3, 'feature_0'] = np.nan
        if name == 'imbalanced':
            y = np.where(y == 1, 'alert', 'normal')
            case['positive_class'] = 'alert'  # Positive class sorts FIRST.
        if name == 'temporal_entities':
            frame['observation_period'] = np.repeat(np.arange(1, 7), 100)
            frame['entity'] = np.tile(np.arange(100), 6)
            y = rng.normal(0, 30, 100)[frame.entity.to_numpy()]+frame.feature_0.to_numpy()+rng.normal(0, 1, len(frame))
            case.update(split='time', time_column='observation_period')
        if name == 'grouped_entities':
            frame['entity'] = np.repeat(np.arange(100), 6)
            y = 4*frame.feature_0.to_numpy()+rng.normal(0, 3, 100)[frame.entity.to_numpy()]
            case.update(split='group', group_column='entity')
        result.append({**case, 'X': frame, 'y': pd.Series(y)})
    return result


def local_cases(manifest):
    path = Path(manifest).resolve()
    result = []
    for spec in json.loads(path.read_text()):
        source = (path.parent/spec['path']).resolve()
        checksum = hashlib.sha256(source.read_bytes()).hexdigest()
        if spec.get('sha256') and spec['sha256'] != checksum:
            raise ValueError('Local dataset checksum differs from manifest: '+spec['name'])
        frame = pd.read_csv(source)
        target = frame.pop(spec['target'])
        result.append({**spec, 'X': frame.drop(columns=spec.get('drop_columns', [])), 'y': target,
                       'source': str(source), 'source_sha256': checksum})
    return result


def outer_split(case, seed):
    X, y = case['X'], case['y']
    indices = np.arange(len(X))
    split = case.get('split', 'stratified' if case['metric'] not in {'rmse', 'mae', 'r2'} else 'random')
    if split == 'time':
        values = X[case['time_column']]
        values = values if pd.api.types.is_numeric_dtype(values) else pd.to_datetime(values, errors='raise')
        unique = values.drop_duplicates().sort_values()
        if len(unique) < 3 or values.isna().any():
            raise ValueError('Outer temporal split requires three valid periods')
        cutoff = unique.iloc[max(1, min(len(unique)-1, int(len(unique)*.8)))]
        a, b = indices[(values<cutoff).to_numpy()], indices[(values>=cutoff).to_numpy()]
    elif split == 'group':
        a, b = next(GroupShuffleSplit(test_size=.2, random_state=seed).split(X, groups=X[case['group_column']].fillna('<MISSING>').astype(str)))
    elif split in {'stratified', 'random'}:
        a, b = train_test_split(indices, test_size=.2, random_state=seed, stratify=y if split=='stratified' else None)
    else:
        raise ValueError('Unknown outer split '+split)
    return a, b, split


def materialize(case, folder, seed):
    X, y = case['X'].copy(), case['y']
    a, b, split = outer_split(case, seed)
    if {'row_id', 'response'} & set(X):
        raise ValueError('Reserved benchmark columns row_id/response')
    X.insert(0, 'row_id', np.arange(len(X)))
    frame = X.copy()
    frame['response'] = y.to_numpy()
    folder.mkdir(parents=True)
    frame.iloc[a].to_csv(folder/'train.csv', index=False)
    X.iloc[b].to_csv(folder/'test.csv', index=False)
    pd.DataFrame({'row_id': X.iloc[b].row_id, 'response': 0}).to_csv(folder/'sample_submission.csv', index=False)
    pd.DataFrame({'feature': frame.columns, 'role': ['id']+['feature']*(len(frame.columns)-2)+['target'],
                  'dtype': ['numeric' if pd.api.types.is_numeric_dtype(frame[c]) else 'category' for c in frame]}).to_csv(folder/'data_dictionary.csv', index=False)
    text = '# Independent benchmark task\n## Метрика\n'+case['metric']+'\n'
    if 'positive_class' in case:
        text += 'positive_class: '+str(case['positive_class'])+'\n'
    (folder/'task.md').write_text(text)
    meta = {'name': case['name'], 'source': case['source'], 'seed': seed, 'metric': case['metric'],
            'source_sha256': case.get('source_sha256'),
            'source_url': case.get('source_url'), 'drop_columns': case.get('drop_columns', []),
            'outer_split': split, 'train_indices': a.tolist(), 'test_indices': b.tolist(),
            'data_sha256': hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
            'input_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}}
    return y.iloc[b].to_numpy(), meta


def score_csv(folder, output, truth):
    task, train, test, template = load_task(folder/'task.md')
    types = {c: test[c].dtype for c in task.ids}
    if task.task_type == 'classification' and task.metric not in PROBABILITY_METRICS:
        types[task.target] = train[task.target].dtype
    csv = pd.read_csv(output, dtype=types)
    if list(csv) != list(template) or len(csv) != len(test) or csv.isna().any().any():
        raise ValueError('Invalid submission shape, columns or missing values')
    if any(not csv[c].equals(test[c]) for c in task.ids):
        raise ValueError('Submission IDs/order differ from test')
    return evaluate(task.context(), truth, csv[task.target].to_numpy())


def execute(command, log_path, timeout):
    tick = time.monotonic()
    timed_out = False
    with log_path.open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, cwd=ROOT, start_new_session=True)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            # Agent workers use their own process sessions, so killing only the
            # supervisor group would leave CPU-consuming workers behind.
            try:
                for child in psutil.Process(process.pid).children(recursive=True):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    return process.returncode, timed_out, time.monotonic()-tick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43])
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--datasets-manifest', help='Optional local CSV cases; no downloads')
    parser.add_argument('--variants', nargs='+', choices=['agent', 'reference'], default=['agent', 'reference'])
    parser.add_argument('--reference-family', choices=['linear', 'lightgbm', 'catboost', 'extra_trees'], default='linear')
    parser.add_argument('--time-budget', type=int, default=35)
    parser.add_argument('--max-trials', type=int, default=4)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--entry', help='Alternative agent entrypoint for paired revision comparison')
    args = parser.parse_args()
    if args.time_budget < 10 or not 1 <= args.threads <= 8 or args.max_trials < 1:
        parser.error('Invalid budget, threads or max-trials')
    suite = cases() + (local_cases(args.datasets_manifest) if args.datasets_manifest else [])
    names = [c['name'] for c in suite]
    if len(set(names)) != len(names) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', n) for n in names):
        parser.error('Case names must be unique safe identifiers')
    if args.cases and set(args.cases)-set(names):
        parser.error('Unknown cases: '+str(set(args.cases)-set(names)))
    suite = [c for c in suite if not args.cases or c['name'] in args.cases]
    root = Path(args.run_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    results = []
    entry_path = Path(args.entry).resolve() if args.entry else ROOT/'solution.py'
    source_files = [entry_path]+sorted((entry_path.parent/'ruzik_agent').glob('*.py'))
    write_json(root/'benchmark_config.json', {**vars(args), 'schema_version': 2,
        'evaluation': 'final_csv_external_holdout',
        'source_hashes': {str(p.relative_to(entry_path.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        'reference_family': args.reference_family})
    for case in suite:
        for seed in args.seeds:
            case_root = root/case['name']/str(seed)
            inputs = case_root/'inputs'
            truth, manifest = materialize(case, inputs, seed)
            write_json(case_root/'manifest.json', manifest)
            task, train, test, _ = load_task(inputs/'task.md')
            if task.metric in PROBABILITY_METRICS:
                dummy = np.repeat(float((train.response==task.context()['positive_class']).mean()), len(truth))
            elif task.task_type == 'classification':
                dummy = np.repeat(train.response.mode().iloc[0], len(truth))
            else:
                dummy = np.repeat(train.response.mean(), len(truth))
            dummy_score = evaluate(task.context(), truth, dummy)[0][task.metric]
            for variant in args.variants:
                folder = case_root/variant
                folder.mkdir()
                output = folder/'submission.csv'
                common = [str(inputs/'task.md'), '--run-dir', str(folder/'run'), '--output', str(output), '--seed', str(seed), '--threads', str(args.threads)]
                for key in ['time_column', 'group_column']:
                    if key in case:
                        common += ['--'+key.replace('_', '-'), case[key]]
                if variant == 'agent':
                    entry = str(Path(args.entry).resolve()) if args.entry else str(ROOT/'solution.py')
                    command = [sys.executable, entry, *common, '--offline', '--time-budget', str(args.time_budget),
                               '--max-trials', str(args.max_trials), '--initial-trials', '2']
                else:
                    command = [sys.executable, '-m', 'scripts.benchmark_model', *common, '--family', args.reference_family]
                write_json(folder/'command.json', command)
                code, timed_out, seconds = execute(command, folder/'process.log', args.time_budget+2)
                report_path = folder/'run'/'report.json'
                report = json.loads(report_path.read_text()) if report_path.exists() else {}
                row = {'name': case['name'], 'seed': seed, 'variant': variant, 'metric': task.metric,
                       'input_hash': manifest['data_sha256'], 'outer_split': manifest['outer_split'], 'returncode': code,
                       'timed_out': timed_out, 'seconds': seconds, 'dummy_external_score': dummy_score,
                       'nominal_budget_seconds': args.time_budget, 'hard_budget_seconds': args.time_budget+2,
                       'internal_score': (report.get('best') or {}).get('score'), 'final_fit': report.get('final_fit', {}).get('status')}
                try:
                    metrics, diagnostic = score_csv(inputs, output, truth)
                    row.update(valid_submission=True, external_score=metrics[task.metric], external_metrics=metrics,
                               gain_vs_dummy=(metrics[task.metric]-dummy_score)*(1 if task.metric in MAXIMIZE else -1))
                    write_json(folder/'external_evaluation.json', {'metrics': metrics, 'diagnostic': diagnostic})
                except Exception as error:
                    row.update(valid_submission=False, error=f'{type(error).__name__}: {error}')
                results.append(row)
                write_json(root/'summary.json', results)
                print(json.dumps(row), flush=True)
    if any(not r['valid_submission'] or r['returncode'] or r['final_fit'] != 'ok' for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
