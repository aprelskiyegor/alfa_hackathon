import numpy as np
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             f1_score, accuracy_score, classification_report, confusion_matrix, roc_auc_score, log_loss)
from .data import PROBABILITY_METRICS


def evaluate(context, y, pred):
    pred = np.asarray(pred).reshape(-1)
    if len(pred) != len(y):
        raise ValueError("Неверное число validation-предсказаний")
    if context["task_type"] == "regression":
        if not np.isfinite(pred.astype(float)).all():
            raise ValueError("Нечисловые предсказания")
        metrics = {"rmse": float(mean_squared_error(y, pred)**.5),
                   "mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}
        residual = np.asarray(y) - pred
        diagnostic = {"absolute_error_quantiles": np.quantile(abs(residual), [.5, .9, .99]).tolist(),
                      "mean_residual": float(residual.mean())}
    elif context["metric"] in PROBABILITY_METRICS:
        values = pred.astype(float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("Некорректные вероятности")
        truth = (np.asarray(y) == context["positive_class"]).astype(int)
        metrics = {"roc_auc": float(roc_auc_score(truth, values)),
                   "log_loss": float(log_loss(truth, np.column_stack([1-values, values]), labels=[0, 1]))}
        diagnostic = {"positive_class": context["positive_class"],
                      "probability_quantiles": np.quantile(values, [0, .1, .5, .9, 1]).tolist()}
    else:
        if not set(pred).issubset(set(context["classes"])):
            raise ValueError("Неизвестные классы в validation")
        metrics = {"macro_f1": float(f1_score(y, pred, labels=context["classes"], average="macro", zero_division=0)),
                   "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
                   "accuracy": float(accuracy_score(y, pred))}
        if len(context["classes"]) == 2:
            metrics["f1"] = float(f1_score(y, pred, average="binary", pos_label=context.get("positive_class", context["classes"][-1]), zero_division=0))
        diagnostic = {"per_class": classification_report(y, pred, labels=context["classes"], output_dict=True, zero_division=0),
                      "confusion_matrix": confusion_matrix(y, pred, labels=context["classes"]).tolist()}
    if not all(np.isfinite(v) for v in metrics.values()):
        raise ValueError("Невалидная метрика")
    return metrics, diagnostic


def regression_segments(frame, target, pred, categories, time_column=None):
    """Measured error concentration and stable, sufficiently large segments."""
    import pandas as pd
    truth = frame[target].to_numpy()
    error = truth-np.asarray(pred)
    squared = error**2
    total = squared.sum()
    tail = {str(q): float(np.sort(squared)[-max(1, int(len(error)*q)):].sum()/total) if total else 0.
            for q in [.01, .05, .1]}
    segments = []
    for c in list(dict.fromkeys(categories + ([time_column] if time_column else [])))[:8]:
        values = frame[c].fillna('__MISSING__').astype(str).to_numpy()
        for label, count in pd.Series(values).value_counts().head(30).items():
            if count < 20:
                continue
            mask = values == label
            segments.append({'column': c, 'value': label, 'rows': int(count),
                             'rmse': float(np.sqrt(squared[mask].mean())), 'bias': float(error[mask].mean())})
    return {'squared_error_share': tail, 'worst_segments': sorted(segments, key=lambda v: -v['rmse'])[:12]}


def validation_summary(context, truths, predictions, indices, selection='fold_mean'):
    """Keep CV objectives distinct; repeated holdout records are explicitly counted."""
    metrics = [evaluate(context, y, p)[0] for y, p in zip(truths, predictions)]
    mean = {key: float(np.mean([m[key] for m in metrics])) for key in metrics[0]}
    pooled = evaluate(context, np.concatenate(truths), np.concatenate(predictions))[0]
    rows = np.concatenate(indices)
    summary = {'fold_mean': mean, 'pooled': pooled, 'primary': metrics[0], 'per_fold': metrics,
               'fold_score_std': float(np.std([m[context['metric']] for m in metrics])),
               'validation_records': len(rows), 'unique_validation_rows': len(np.unique(rows)),
               'repeated_validation_records': len(rows)-len(np.unique(rows)),
               'pooled_weighting': 'validation_records_including_repeats', 'selection': selection}
    if selection not in {'fold_mean', 'pooled', 'primary'}:
        raise ValueError('Unknown validation selection criterion')
    return summary[selection], summary
