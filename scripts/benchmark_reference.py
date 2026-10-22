"""Re-evaluate committed v1 model adapters on a new run's exact folds (read-only Git)."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ruzik_agent.data import load_task
from ruzik_agent.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir')
    parser.add_argument('--revision', default='1ee7bdf')
    parser.add_argument('--families', nargs='+', default=['lightgbm', 'extra_trees'])
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    report = json.loads((root/'report.json').read_text())
    source = subprocess.run(['git', 'show', args.revision+':ruzik_agent/models.py'], cwd=ROOT, capture_output=True, check=True).stdout
    path = root/'reference_models.py'
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location('reference_models', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['reference_models'] = module
    spec.loader.exec_module(module)
    task, train, _, _ = load_task(report['config']['task'])
    indices = np.load(root/'split.npz')
    results = []
    with threadpool_limits(limits=8):
        for family in args.families:
            scores = []
            started = time.monotonic()
            for i in range(len(report['split']['folds'])):
                a, b = indices[f'train_{i}'], indices[f'validation_{i}']
                model = module.PreparedModel({'family': family, 'params': {}}, task.context(), 42, 8)
                model.fit(train[task.features].iloc[a], train[task.target].iloc[a])
                scores.append(evaluate(task.context(), train[task.target].iloc[b], model.predict(train[task.features].iloc[b]))[0][task.metric])
            result = {'family': family, 'fold_scores': scores, 'score': float(np.mean(scores)), 'seconds': time.monotonic()-started}
            results.append(result)
            print(json.dumps(result), flush=True)
    (root/'reference.json').write_text(json.dumps({'revision': args.revision, 'split': report['split'], 'results': results}, indent=2))


if __name__ == '__main__':
    main()
