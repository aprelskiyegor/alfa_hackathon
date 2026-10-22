"""Disposable model worker; outer labels are scored only by the host."""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .models import PreparedModel
from .io import write_json
from .data import PROBABILITY_METRICS


def save_predictions(path, predictions):
    values = np.asarray(predictions).reshape(-1)
    if values.dtype.kind == 'O':
        values = values.astype(str)
    tmp = path.with_name(path.stem+'.tmp.npy')
    np.save(tmp, values, allow_pickle=False)
    tmp.replace(path)


def prediction(model, frame, context):
    if context['metric'] in PROBABILITY_METRICS:
        return model.predict_proba(frame)[:, list(model.classes_).index(context['positive_class'])]
    return model.predict(frame)


def main():
    request_path = Path(sys.argv[1])
    request = json.loads(request_path.read_text())
    root = request_path.parent
    bundle = joblib.load(request['bundle'])
    context = bundle['context']
    X, y, test = bundle['X'], bundle['y'], bundle['test']
    start = time.monotonic()
    with threadpool_limits(limits=request['threads']):
        predictions, iterations, durations = [], [], []
        folds = bundle['folds'] if request['mode'] == 'trial' else [(np.arange(len(X)), None)]
        for i, (a, b) in enumerate(folds):
            tick = time.monotonic()
            model = PreparedModel(request['candidate'], context, request['seed'], request['threads'])
            model.fit(X.iloc[a], y.iloc[a], fixed_iterations=request.get('fixed_iterations'))
            durations.append(time.monotonic()-tick)
            iterations.append(model.best_iteration_)
            if b is not None:
                predictions.append(prediction(model, X.iloc[b], context))
                save_predictions(root / f'fold_{i}.npy', predictions[-1])
            if i == 0:
                # Only one fold model is retained as the emergency artifact.
                save_predictions(root / 'test.npy', prediction(model, test, context))
                joblib.dump(model, root / 'model.joblib')
        if predictions:
            save_predictions(root / 'validation.npy', np.concatenate(predictions))
        write_json(root / 'result.json', {'status': 'ok', 'train_seconds': sum(durations),
                   'max_fold_fit_seconds': max(durations), 'seconds': time.monotonic()-start,
                   'importance': model.importance(), 'calibration': model.calibration_,
                   'best_iterations': iterations, 'inner_strategy': model.inner_strategy_,
                   'early_stopping_error': model.early_stopping_error_})


if __name__ == '__main__':
    main()
