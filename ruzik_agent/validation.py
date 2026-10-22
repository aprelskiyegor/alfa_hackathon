"""Validation policy inferred from feature structure, never test labels."""
import re
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def detect_time(X, test):
    findings = []
    for column in X:
        if not re.search(r"year|date|time|period|дата|год|период", column, re.I):
            continue
        a, b = X[column], test[column]
        if not pd.api.types.is_numeric_dtype(a):
            if not re.search(r"date|time|дата", column, re.I):
                continue
            a, b = pd.to_datetime(a, errors="coerce"), pd.to_datetime(b, errors="coerce")
        if a.isna().any() or b.isna().any() or a.nunique() < 3:
            continue
        if b.min() > a.max():
            findings.append((column, a.nunique()))
    return sorted(findings, key=lambda z: (z[1], z[0]))[0][0] if findings else None


def time_values(series):
    return series if pd.api.types.is_numeric_dtype(series) else pd.to_datetime(series, errors="raise")


def inner_split(X, y, context, seed, fraction=.15):
    """Only called on the outer training subset (also for threshold fitting)."""
    index = np.arange(len(X))
    column = context.get("time_column")
    if column:
        values = time_values(X[column])
        periods = values.drop_duplicates().sort_values()
        if len(periods) < 2:
            raise ValueError("Недостаточно периодов для внутренней валидации")
        cutoff = periods.iloc[max(1, min(len(periods)-1, int(len(periods)*(1-fraction))))]
        a, b = index[(values < cutoff).to_numpy()], index[(values >= cutoff).to_numpy()]
    else:
        group = context.get("group_column")
        hashes = X[group].fillna("__MISSING__").astype(str) if group else pd.util.hash_pandas_object(X, index=False)
        if group or hashes.duplicated().mean() > .01:
            a, b = next(GroupShuffleSplit(test_size=fraction, random_state=seed).split(index, groups=hashes))
        else:
            stratify = y if context["task_type"] == "classification" else None
            a, b = train_test_split(index, test_size=fraction, stratify=stratify, random_state=seed)
    if context["task_type"] == "classification" and set(y.iloc[a]) != set(y):
        raise ValueError("Внутренняя training-часть потеряла класс")
    return np.asarray(a), np.asarray(b)


def validation_plan(task, train, test, seed, mode, group, time_column, n_folds=2):
    from .data import make_split
    column = time_column or (detect_time(train[task.features], test[task.features]) if mode == "auto" and not group else None)
    if column:
        values = time_values(train[column])
        if values.isna().any():
            raise ValueError("Пропуски во временном столбце")
        periods = values.drop_duplicates().sort_values()
        folds = []
        # Latest period first; preceding folds are confirmation, equal weights.
        windows = ([(periods.iloc[max(1, int(len(periods)*(1-.2*(i+1))))],
                     periods.iloc[max(1, int(len(periods)*(1-.2*i))) ] if i else None) for i in range(n_folds)]
                   if len(periods)>10 else [(v, None) for v in periods.iloc[max(1, len(periods)-n_folds):].iloc[::-1]])
        for cutoff, end in windows:
            a = np.flatnonzero((values < cutoff).to_numpy())
            selected = (values >= cutoff) & ((values < end) if end is not None else True) if len(periods)>10 else values == cutoff
            b = np.flatnonzero(selected.to_numpy())
            if task.task_type == "classification" and (set(train[task.target].iloc[a]) != set(task.classes)
                                                       or set(train[task.target].iloc[b]) != set(task.classes)):
                continue
            folds.append((a, b))
        if not folds:
            raise ValueError("Нет допустимых временных фолдов; укажите протокол явно")
        strategy = f"time:{column}"
    else:
        folds = [make_split(task, train, seed+i, mode, group, None)[:2] for i in range(n_folds)]
        strategy = make_split(task, train, seed, mode, group, None)[2]["strategy"]
    manifest = {"strategy": strategy, "seed": seed, "time_column": column, "group_column": group,
                "inferred_time": bool(column and not time_column),
                "folds": [{"train_rows": len(a), "validation_rows": len(b),
                           "fingerprint": hashlib.sha256(np.concatenate([a, [-1], b]).tobytes()).hexdigest()}
                          for a, b in folds]}
    manifest.update(manifest["folds"][0])
    return folds, manifest
