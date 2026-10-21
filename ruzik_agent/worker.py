"""A disposable process receives no API credentials and owns one experiment."""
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
    # sklearn often returns object arrays for CSV string labels. Store portable,
    # pickle-free Unicode rather than enabling untrusted object deserialization.
    if values.dtype.kind == "O":
        values = values.astype(str)
    np.save(path, values, allow_pickle=False)


def main():
    request_path = Path(sys.argv[1])
    request = json.loads(request_path.read_text())
    root = request_path.parent
    bundle = joblib.load(request["bundle"])
    context = bundle["context"]
    X, y, test = bundle["X"], bundle["y"], bundle["test"]
    mode = request["mode"]
    a, b = bundle["train_indices"], bundle["validation_indices"]
    start = time.monotonic()
    with threadpool_limits(limits=request["threads"]):
        model = PreparedModel(request["candidate"], context, request["seed"], request["threads"])
        model.fit(X if mode == "final" else X.iloc[a], y if mode == "final" else y.iloc[a])
        train_seconds = time.monotonic() - start
        def predict(frame):
            if context["metric"] in PROBABILITY_METRICS:
                index = list(model.classes_).index(context["positive_class"])
                return model.predict_proba(frame)[:, index]
            return model.predict(frame)
        if mode == "trial":
            save_predictions(root / "validation.npy", predict(X.iloc[b]))
        save_predictions(root / "test.npy", predict(test))
        # Persist the working holdout model so a failed final refit still has an artifact.
        joblib.dump(model, root / "model.joblib")
        write_json(root / "result.json", {"status": "ok", "train_seconds": train_seconds,
                                         "seconds": time.monotonic()-start, "importance": model.importance(),
                                         "calibration": model.calibration_})


if __name__ == "__main__":
    main()
