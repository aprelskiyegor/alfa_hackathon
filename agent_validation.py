"""Схема валидации и проверка сдвига train/test.

Главная идея: валидация должна быть похожа на то, как test отличается от train.
Если test лежит «в будущем» по какому-то столбцу (год, дата), валидируемся
на последних периодах train, а не на случайных строках.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, RepeatedKFold, RepeatedStratifiedKFold, StratifiedKFold, train_test_split


def _time_like_columns(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> list[tuple[str, pd.Series]]:
    """Все столбцы, где test целиком «позже» train; сначала — с наименьшей долей уникальных (периоды),
    но подсказка AGENT_TIME_COLUMN (время события, найденное адаптером БД) — первой."""
    found = []
    for col in cols:
        if not re.search(r"date|time|дата|время|__ts_days$|(?:^|_)(?:year|month|week|period|ts|dt)(?:$|_)",
                         col, re.I):
            continue
        tr, te = train[col], test[col]
        values_tr = pd.to_numeric(tr, errors="coerce")
        values_te = pd.to_numeric(te, errors="coerce")
        if values_tr.notna().mean() < 0.95 or values_te.notna().mean() < 0.95:
            if tr.dtype == object and any(k in col.lower() for k in ("date", "time", "дата")):
                # Текст без цифр («Morning» в time_of_day) — не дата; иначе dateutil разбирает каждую строку минутами.
                probe = tr.dropna().astype(str).head(500)
                if probe.empty or probe.str.contains(r"\d{1,4}[-/.:]\d{1,2}").mean() < 0.9:
                    continue
                values_tr = pd.to_datetime(tr, errors="coerce", format="mixed")
                values_te = pd.to_datetime(te, errors="coerce", format="mixed")
                if values_tr.notna().mean() < 0.95 or values_te.notna().mean() < 0.95:
                    continue
                epoch = pd.Timestamp(0)
                values_tr = (values_tr - epoch).dt.total_seconds()
                values_te = (values_te - epoch).dt.total_seconds()
            else:
                continue
        # test «позже» train: строго позже или с общей только граничной точкой (тот же день на стыке)
        later = values_te.min() > values_tr.max() or (values_te.min() >= values_tr.max() and values_te.quantile(0.05) > values_tr.quantile(0.95))
        if later and values_tr.nunique() > 1:
            found.append((col, values_tr, values_tr.nunique() / len(values_tr)))
    hint = os.getenv("AGENT_TIME_COLUMN")
    found.sort(key=lambda t: (t[0] != hint, not t[0].endswith("__ts_days"), t[2]))
    return [(col, values) for col, values, _ in found]


def _time_like_column(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> tuple[str, pd.Series] | None:
    """Ищем столбец, где все значения test строго больше всех значений train."""
    found = _time_like_columns(train, test, cols)
    return found[0] if found else None


def _take_periods(values: pd.Series, upper, share: float, n: int):
    """Самые поздние периоды строго меньше upper, пока не наберём share*n строк.
    Через накопленные частоты: раньше цикл по уникальным значениям с маской на каждом шаге был O(n²)
    и на 1.5 млн строк с непрерывным временем зависал на десятки минут."""
    window = values[values < upper] if upper is not None else values
    counts = window.dropna().value_counts().sort_index(ascending=False)
    if counts.empty:
        return None
    cum = counts.cumsum().to_numpy()
    idx = min(int(np.searchsorted(cum, share * n, side="left")), len(counts) - 1)
    return counts.index[idx]


def _new_entity_column(task, train: pd.DataFrame, test: pd.DataFrame):
    """Столбец-сущность, которая повторяется в train (≥ 3 строки на значение в среднем), а в test почти вся новая
    (< 5% строк test со значением из train). Возвращает (имя, группы train) или None."""
    if os.getenv("AGENT_GROUP_CV", "1") == "0":
        return None
    n = len(train)
    best = None
    for col in task.feature_cols:
        if col == task.id_col or col.endswith(("__ts_days", "__year", "__month", "__day", "__dow", "__hour")):
            continue
        s = train[col]
        if pd.api.types.is_float_dtype(s) and not np.allclose(s.dropna().head(5000), np.round(s.dropna().head(5000))):
            continue
        nunique = s.nunique(dropna=True)
        if not (20 <= nunique <= n / 3) or s.isna().mean() > 0.05:
            continue
        seen = set(s.dropna().astype(str))
        t = test[col].dropna().astype(str)
        if len(t) < 0.5 * len(test) or t.isin(seen).mean() >= 0.05 or t.nunique() < 5:
            continue
        reps = n / nunique
        if best is None or reps > best[0]:
            best = (reps, col)
    if best is None:
        return None
    col = best[1]
    return col, train[col].astype(str).fillna("__nan__").to_numpy()


def _cold_entity_folds(task, train, test, seed, valid_frac, n_folds):
    """Use disjoint groups when test consists almost entirely of new repeated entities."""
    if len(test) < 5:
        return None
    candidates = []
    for column in task.feature_cols:
        if not re.search(r"(?:^|_)(?:id|key|group|entity|uid)(?:$|_)", column, re.I):
            continue
        left, right = train[column], test[column].dropna()
        groups = left.nunique()
        if left.isna().any() or len(right) < 0.95 * len(test) or not 5 <= groups <= len(left) / 3:
            continue
        if right.nunique() < 3 or right.isin(left.unique()).mean() > 0.05:
            continue
        candidates.append((groups, column))
    for _, column in sorted(candidates, reverse=True):
        groups = train[column]
        splitter = GroupShuffleSplit(max(10, 4 * n_folds), test_size=valid_frac, random_state=seed)
        all_classes = train[task.target].nunique()
        folds = []
        for fit, valid in splitter.split(train, groups=groups):
            if len(fit) < .3 * len(train) or not .05 * len(train) <= len(valid) <= .5 * len(train):
                continue
            if task.task_type == "classification" and min(
                    train[task.target].iloc[fit].nunique(), train[task.target].iloc[valid].nunique()) != all_classes:
                continue
            if not any(np.array_equal(valid, previous) for _, previous in folds):
                folds.append((fit, valid))
            if len(folds) >= n_folds:
                break
        if len(folds) >= min(2, n_folds):
            return {"kind": "group_holdout", "column": None, "group_column": column, "folds": folds,
                    "fit_idx": folds[0][0], "valid_idx": folds[0][1],
                    "note": f"Проверка на новых сущностях по {column}: {len(folds)} фолд(а) без общих групп"}
    return None


def choose_split(task, train: pd.DataFrame, test: pd.DataFrame, seed: int = 42, valid_frac: float = 0.2,
                 n_folds: int = 2) -> dict:
    """Несколько фолдов: оценка по одному сплиту слишком шумная, чтобы различать гипотезы.

    folds[0] — самый похожий на test (последний период при временном сдвиге); на нём считается диагностика.
    """
    y = train[task.target]
    n = len(train)
    idx = np.arange(n)
    # Перебираем кандидатов: если на первом (например, редкая дата из справочника) фолды не собрались,
    # пробуем следующий, а не уходим сразу в случайный k-fold.
    for col, values in _time_like_columns(train, test, task.feature_cols):
        folds, upper = [], None
        for _ in range(max(1, n_folds)):
            threshold = _take_periods(values, upper, valid_frac, n)
            if threshold is None:
                break
            valid_mask = ((values >= threshold) & ((values < upper) if upper is not None else True)).to_numpy()
            fit_mask = (values < threshold).to_numpy()
            if fit_mask.sum() < 0.3 * n or valid_mask.sum() < 0.03 * n:
                break
            folds.append((idx[fit_mask], idx[valid_mask]))
            upper = threshold
        if folds and 0.05 <= len(folds[0][1]) / n <= 0.5:
            periods = ", ".join(f"{col}∈valid#{i + 1}: {len(v)} строк" for i, (_, v) in enumerate(folds))
            return {"kind": "time", "column": col, "folds": folds, "fit_idx": folds[0][0], "valid_idx": folds[0][1],
                    "note": (f"test целиком позже train по '{col}' (test.min > train.max) — валидация «обучение на прошлом, "
                             f"проверка на следующем периоде», {len(folds)} фолд(а) ({periods}); случайный holdout был бы слишком оптимистичен")}
    grouped = _cold_entity_folds(task, train, test, seed, valid_frac, max(1, n_folds))
    if grouped is not None:
        return grouped
    group = _new_entity_column(task, train, test)
    if group is not None:
        # Сущности test (пациенты, магазины, устройства) в train не встречаются: случайный holdout кладёт строки
        # одной сущности и в fit, и в valid — оценка оптимистична и награждает запоминание сущности.
        from sklearn.model_selection import GroupShuffleSplit

        col, groups = group
        k = 5 if n < 10000 else max(1, n_folds)
        splitter = GroupShuffleSplit(n_splits=k, test_size=0.2, random_state=seed)
        folds = [(np.sort(a), np.sort(b)) for a, b in splitter.split(idx, groups=groups)]
        return {"kind": f"group_holdout_x{k}", "column": None, "group_column": col, "folds": folds,
                "fit_idx": folds[0][0], "valid_idx": folds[0][1],
                "note": f"group_holdout_x{k}: значения '{col}' повторяются в train, но в test почти все новые — "
                        "валидация по группам (сущности valid не встречаются в fit), как и в test"}
    small = os.getenv("AGENT_SMALL_DATA_CV", "1") != "0" and n < 10000
    if small:
        # Маленькие данные: holdout 20% — это ~100 строк, разница моделей тонет в шуме (на 455 строках
        # валидация обещала ROC-AUC 0.9997, test дал 0.9983). Повторный k-fold проверяет каждую строку.
        k, repeats = 5, (2 if n < 2000 else 1)
        strat_ok = task.task_type == "classification" and y.value_counts().min() >= k
        cls = RepeatedStratifiedKFold if strat_ok else RepeatedKFold
        splitter = cls(n_splits=k, n_repeats=repeats, random_state=seed)
        folds = [(np.sort(a), np.sort(b)) for a, b in splitter.split(idx, y if strat_ok else None)]
        kind = ("stratified_" if strat_ok else "") + f"{k}fold" + (f"_x{repeats}" if repeats > 1 else "")
        return {"kind": kind, "column": None, "folds": folds, "fit_idx": folds[0][0], "valid_idx": folds[0][1],
                "note": f"{kind}: мало данных ({n} строк) — повторный k-fold вместо holdout; "
                        "явного временного сдвига test относительно train не найдено"}
    stratify = None
    if task.task_type == "classification" and y.value_counts().min() >= max(2, n_folds):
        stratify = y
    # Повторный holdout 80/20 с разными seed: обучающая часть остаётся большой, а шум оценки усредняется.
    folds = []
    for i in range(max(1, n_folds)):
        fit_idx, valid_idx = train_test_split(idx, test_size=valid_frac, random_state=seed + i, stratify=stratify)
        folds.append((np.sort(fit_idx), np.sort(valid_idx)))
    kind = ("stratified_" if stratify is not None else "random_") + "holdout" + (f"_x{n_folds}" if n_folds > 1 else "")
    return {"kind": kind, "column": None, "folds": folds, "fit_idx": folds[0][0], "valid_idx": folds[0][1],
            "note": f"{kind}: явного временного сдвига test относительно train не найдено"}


def stopping_split(y, *, times=None, groups=None, seed=42, classification=False):
    """Select an inner window/group split using only rows of the outer fit set."""
    if times is None and groups is None:
        raise ValueError("A time or group column is required")
    rows = np.arange(len(y))
    if len(rows) < 10:
        return rows, None
    if times is not None:
        times = np.asarray(times, dtype=float)
        known = np.isfinite(times)
        counts = pd.Series(times[known]).value_counts().sort_index(ascending=False)
        if len(counts) < 2:
            return rows, None
        cut = counts.index[min(len(counts) - 2, counts.cumsum().searchsorted(.1 * known.sum()))]
        choices = [(rows[known & (times < cut)], rows[known & (times >= cut)])]
    elif pd.Series(groups).nunique() >= 3:
        choices = GroupShuffleSplit(10, test_size=.2, random_state=seed).split(rows, groups=groups)
    else:
        return rows, None
    for fit, stop in choices:
        if len(fit) >= len(rows) / 2 and len(stop) >= 2 and (
                not classification or len(np.unique(np.asarray(y)[fit])) == len(np.unique(y))):
            return fit, stop
    return rows, None


def adversarial_check(task, train: pd.DataFrame, test: pd.DataFrame, seed: int = 42, n_jobs: int = 8,
                      exclude: list[str] | None = None) -> dict:
    """Насколько test отличим от train: AUC классификатора train-vs-test и самые «сдвинутые» признаки."""
    import lightgbm as lgb

    cols = [c for c in task.feature_cols if c not in (exclude or [])]
    if not cols:
        return {}
    rng = np.random.default_rng(seed)
    n = min(len(train), len(test), 20000)
    a = train[cols].iloc[rng.choice(len(train), n, replace=False)]
    b = test[cols].iloc[rng.choice(len(test), n, replace=False)]
    X = pd.concat([a, b], ignore_index=True)
    for c in cols:
        if c in task.cat_cols:
            X[c] = X[c].astype(str).astype("category")
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    y = np.r_[np.zeros(n), np.ones(n)]
    oof = np.zeros(len(y))
    importance = np.zeros(len(cols))
    for fit, val in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y):
        model = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=31, verbose=-1,
                                   n_jobs=n_jobs, random_state=seed)
        model.fit(X.iloc[fit], y[fit])
        oof[val] = model.predict_proba(X.iloc[val])[:, 1]
        importance += model.booster_.feature_importance("gain")
    from sklearn.metrics import roc_auc_score

    auc = float(roc_auc_score(y, oof))
    share = importance / max(importance.sum(), 1e-9)
    top = sorted(zip(cols, share), key=lambda t: -t[1])[:8]
    verdict = ("сильный сдвиг: test заметно отличается от train" if auc > 0.8 else
               "умеренный сдвиг" if auc > 0.6 else "train и test похожи")
    return {"auc": round(auc, 4), "verdict": verdict, "excluded": exclude or [],
            "top_shifted_features": [{"feature": c, "importance_share": round(float(s), 3)} for c, s in top]}
