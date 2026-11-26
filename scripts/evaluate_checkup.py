"""Score the agent submission against labels kept outside its task/database inputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
    r2_score,
)

run = Path(sys.argv[1]).resolve()
case = Path(sys.argv[2]).resolve()
report = json.loads((run / "report.json").read_text(encoding="utf-8"))
target = report["task"]["target"]
metric = report["task"]["metric"]
labels = pd.read_csv(case / "evaluation" / "holdout_labels.csv")
submission = pd.read_csv(run / "submission.csv")
merged = labels.merge(submission[["id", target]], on="id", validate="one_to_one", suffixes=("_true", "_pred"))
if len(merged) != len(labels):
    raise ValueError("Submission has missing or extra test IDs")
y_true = merged[f"{target}_true"]
y_pred = merged[f"{target}_pred"]
if y_pred.isna().any():
    raise ValueError("Submission has missing predictions")

result = {"rows": len(merged), "metric": metric, "task_type": report["task"]["task_type"]}
if report["task"]["task_type"] == "regression":
    y = pd.to_numeric(y_true).to_numpy(dtype=float)
    pred = pd.to_numeric(y_pred).to_numpy(dtype=float)
    baseline_train = pd.read_csv(case / "source" / "train.csv")[target].astype(float)
    baseline = np.full(len(y), baseline_train.mean())
    result.update({
        "rmse": float(mean_squared_error(y, pred) ** 0.5),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
        "mean_baseline_rmse": float(mean_squared_error(y, baseline) ** 0.5),
    })
else:
    truth = y_true.astype(str)
    classes = sorted(truth.unique())
    if metric == "average_precision":
        positive = str(report["task"].get("positive_class") or classes[-1])
        score = pd.to_numeric(y_pred).to_numpy(dtype=float)
        result["average_precision"] = float(average_precision_score(truth == positive, score))
        result["roc_auc"] = float(roc_auc_score(truth == positive, score))
        result["positive_class"] = positive
    else:
        pred_text = y_pred.astype(str)
        result.update({
            "macro_f1": float(f1_score(truth, pred_text, labels=classes, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(truth, pred_text)),
            "class_report": classification_report(
                truth, pred_text, labels=classes, output_dict=True, zero_division=0,
            ),
        })

(run / "external_metrics.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=2))
