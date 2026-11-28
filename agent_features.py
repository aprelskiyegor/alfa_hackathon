"""Ordered declarative tabular feature operators."""

from __future__ import annotations

from agent_fold_ops import FittedOp, LEARNED

import os

import numpy as np
import pandas as pd

OPS_DOC = {
    "drop": '{"op":"drop","cols":[...]} — удалить признаки',
    "to_nan": '{"op":"to_nan","cols":[...],"values":[0,-1]} — заменить «мусорные» значения на пропуск',
    "log1p": '{"op":"log1p","cols":[...]} — log1p(|x|)*sign(x) для тяжёлых хвостов',
    "missing_flags": '{"op":"missing_flags","cols":[...]} — индикаторы пропусков (cols можно опустить = все с пропусками)',
    "freq_encode": '{"op":"freq_encode","cols":[...]} — частота значения категории',
    "group_stats": '{"op":"group_stats","by":["col"],"cols":[...],"stats":["mean","std","rank_pct"]} — статистики числовых признаков внутри группы и отклонение от среднего группы',
    "ratio": '{"op":"ratio","pairs":[["a","b"],...]} — a/b',
    "diff": '{"op":"diff","pairs":[["a","b"],...]} — a-b',
    "product": '{"op":"product","pairs":[["a","b"],...]} — a*b',
    "row_stats": '{"op":"row_stats","cols":[...],"name":"temps","stats":["mean","std","min","max"]} — статистики по строке для группы похожих столбцов',
    "combine": '{"op":"combine","cols":["a","b"]} — новая категория как конкатенация категорий',
    "bin": '{"op":"bin","cols":[...],"q":10} — интервалы по fit; проверяй при признаках пороговой зависимости',
    "cyclic": '{"op":"cyclic","cols":["hour"],"period":24} — sin/cos для известного периода',
    "clip_quantiles": '{"op":"clip_quantiles","cols":["amount"]} — ограничивает исходную колонку по 1–99% fit',
    "quantile_transform": '{"op":"quantile_transform","cols":["amount"],"distribution":"normal","n_quantiles":100} — добавляет ранг (uniform/normal); проверяй на линейной модели при тяжёлых хвостах',
    "quantile_clip": '{"op":"quantile_clip","cols":["amount"],"lower":0.01,"upper":0.99} — добавляет ограниченную по fit копию; проверяй при чувствительности к выбросам',

}

def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce")


def _existing(df, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"нет столбцов {missing}")
    return list(cols)


# Операции, которые ОЦЕНИВАЮТ статистику по строкам (частоты, средние групп, границы бинов, выбор столбцов с
# пропусками). Их статистика считается только по строкам ref_rows — тем, что известны в момент прогноза
# (fit-часть фолда; в финале — весь train), а к остальным строкам (valid/test) только применяется.
# Построчные операции (ratio, diff, log1p, combine, row_stats…) от этого не зависят.
FITTED_OPS = LEARNED | {"generated", "clip_quantiles"}

# Операции от автора кода (этап 3): версия (хеш кода) -> {"by_ref": {ключ строк fit -> DataFrame для train+test}}.
# Заполняет только agent_author после проверок в изоляции: fit — по тем же строкам, что и у остальных операций
# (fit-часть каждого фолда, в финале — train), transform — по всем строкам. Здесь столбцы только подключаются.
GENERATED: dict[str, dict] = {}


def ref_key(ref_rows) -> str:
    """Ключ набора строк fit: None (все строки) -> 'all'."""
    import hashlib

    if ref_rows is None:
        return "all"
    return hashlib.md5(np.asarray(ref_rows, dtype=np.int64).tobytes()).hexdigest()


def needs_fit(ops) -> bool:
    return any(op.get("op") in FITTED_OPS or (op.get("op") == "missing_flags" and not op.get("cols"))
               for op in ops or [] if isinstance(op, dict))


def apply_ops(df: pd.DataFrame, cat_cols: list[str], ops: list[dict],
              ref_rows=None, *, seed=42, notes=None) -> tuple[pd.DataFrame, list[str]]:
    """df — признаки train+test подряд. Возвращает новый df и список категориальных.

    ref_rows — номера строк df, по которым ОЦЕНИВАЮТСЯ статистики операций из FITTED_OPS (fit-часть фолда,
    в финале — весь train). None — по всем строкам (прежнее поведение, train+test вместе)."""
    df = df.copy()
    cats = list(cat_cols)
    ref = None if ref_rows is None else np.asarray(ref_rows)
    for op in ops or []:
        kind = op.get("op")
        if kind == "drop":
            cols = [c for c in op.get("cols", []) if c in df.columns]
            df = df.drop(columns=cols)
            cats = [c for c in cats if c not in cols]
        elif kind == "to_nan":
            for c in _existing(df, op["cols"]):
                df[c] = df[c].where(~df[c].isin(op.get("values", [0])), np.nan)
        elif kind == "log1p":
            for c in _existing(df, op["cols"]):
                x = _num(df, c)
                df[c] = np.sign(x) * np.log1p(np.abs(x))
        elif kind == "missing_flags":
            seen = df if ref is None else df.iloc[ref]
            cols = op.get("cols") or [c for c in df.columns if seen[c].isna().any()]
            for c in _existing(df, cols):
                df[f"{c}__isna"] = df[c].isna().astype(np.int8)
        elif kind in LEARNED:
            state = FittedOp.fit(op, df if ref is None else df.iloc[ref], seed)
            df = pd.concat([df, state.transform(df)], axis=1)
            if notes is not None and state.notes:
                notes.append({"op": kind, "columns": state.notes})
        elif kind in {"ratio", "diff", "product"}:
            for a, b in op["pairs"]:
                _existing(df, [a, b])
                x, y = _num(df, a), _num(df, b)
                if kind == "ratio":
                    df[f"{a}__div__{b}"] = x / y.replace(0, np.nan)
                elif kind == "diff":
                    df[f"{a}__minus__{b}"] = x - y
                else:
                    df[f"{a}__x__{b}"] = x * y
        elif kind == "row_stats":
            cols = _existing(df, op["cols"])
            block = df[cols].apply(pd.to_numeric, errors="coerce")
            name = op.get("name", "row")
            for stat in op.get("stats", ["mean", "std", "min", "max"]):
                df[f"{name}__{stat}"] = getattr(block, stat)(axis=1)
        elif kind == "combine":
            cols = _existing(df, op["cols"])
            new = "__".join(cols)
            df[new] = df[cols].astype(str).agg("|".join, axis=1)
            cats.append(new)
        elif kind == "cyclic":
            period = op.get("period")
            if isinstance(period, bool) or not isinstance(period, (int, float)) or not np.isfinite(period) or period <= 1:
                raise ValueError("cyclic: period должен быть конечным числом больше 1")
            for c in _existing(df, op["cols"]):
                angle = _num(df, c) * (2 * np.pi / period)
                df[f"{c}__sin"] = np.sin(angle)
                df[f"{c}__cos"] = np.cos(angle)
        elif kind == "clip_quantiles":
            for c in _existing(df, op["cols"]):
                op_clip = {"op": "quantile_clip", "cols": [c], "lower": .01, "upper": .99}
                state = FittedOp.fit(op_clip, df if ref is None else df.iloc[ref], seed)
                df[c] = state.transform(df)[f"{c}__clip"]
        elif kind == "generated":
            entry = GENERATED.get(str(op.get("version")))
            if entry is None:
                raise ValueError(f"generated: версия {op.get('version')} не зарегистрирована хостом")
            cols = entry["by_ref"].get(ref_key(ref))
            if cols is None:
                raise ValueError("generated: для этих строк fit столбцы не посчитаны в изоляции")
            if len(cols) != len(df):
                raise ValueError("generated: число строк не совпадает с train+test")
            for c in cols.columns:
                df[c] = cols[c].to_numpy()
        elif kind == "custom":
            raise ValueError("custom transform(df) has no fold-isolated fit/transform contract")
        else:
            raise ValueError(f"неизвестная операция признаков: {kind}")
    df = df.replace([np.inf, -np.inf], np.nan)
    return df, list(dict.fromkeys(c for c in cats if c in df.columns))


# ---------------- операции, которым нужен таргет (выполняет хост, out-of-fold) ----------------

TARGET_OPS_DOC = {
    "target_encode": '{"op":"target_encode","cols":["a","b"],"smoothing":5} — средний таргет группы (ключ = комбинация cols) '
                     'и число её строк в train; хост считает out-of-fold, утечки нет. Сильнейший признак, если '
                     'одни и те же сущности (клиент, здание, устройство) повторяются в train и test — см. entity_keys',
    "target_lag": '{"op":"target_lag","cols":["a","b"]} — таргет той же сущности в последнем ПРЕДЫДУЩЕМ периоде и '
                  'сколько периодов назад он был (только при временной валидации; будущее не используется)',
}


def split_target_ops(ops):
    plain = [op for op in ops or [] if op.get("op") not in TARGET_OPS_DOC]
    target = [op for op in ops or [] if op.get("op") in TARGET_OPS_DOC]
    return plain, target


def fold_features(frame, cats, ops, fit_idx, *, y, classes, seed, time_values=None, target_rows=None):
    """Positional row indices, deferred drops, ordered dependencies including OOF-target operations."""
    fit_idx = np.asarray(fit_idx, dtype=int)
    notes, drops = [], []
    for op in ops:
        kind = op["op"]
        if kind == "drop":
            drops.extend(op.get("cols", []))
        elif kind == "custom":
            raise ValueError("custom transform(df) has no fold-isolated fit/transform contract")
        elif kind in FITTED_OPS:
            frame, cats = apply_ops(frame, cats, [op], ref_rows=fit_idx, seed=seed, notes=notes)
        elif kind in TARGET_OPS_DOC:
            frame = apply_target_ops(frame, [op], y, len(y), fit_idx if target_rows is None else target_rows, classes, seed, time_values=time_values)
        else:
            if kind == "missing_flags" and not op.get("cols"):
                cols = frame.columns[frame.iloc[fit_idx].isna().any()].tolist()
                if not cols:
                    continue
                op = {**op, "cols": cols}
            frame, cats = apply_ops(frame, cats, [op])
    frame = frame.drop(columns=list(dict.fromkeys(drops)), errors="ignore")
    constants = frame.columns[frame.iloc[fit_idx].nunique(dropna=False) <= 1].tolist()
    frame = frame.drop(columns=constants)
    return frame, [c for c in cats if c in frame], constants, notes


def _key(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if len(cols) == 1:
        return df[cols[0]].astype(str).to_numpy()
    return df[cols].astype(str).agg("|".join, axis=1).to_numpy()


def _encode(train_key, train_y, apply_key, smoothing):
    """train_y: [n] или [n, k] (one-hot для классов). Возвращает (enc[m, k], count[m])."""
    Y = train_y.reshape(len(train_y), -1).astype(float)
    frame = pd.DataFrame(Y).assign(_k=train_key)
    sums = frame.groupby("_k").sum()
    counts = frame.groupby("_k").size()
    prior = Y.mean(axis=0)
    s = sums.reindex(apply_key).to_numpy()
    c = counts.reindex(apply_key).fillna(0).to_numpy()
    enc = (np.nan_to_num(s) + prior * smoothing) / (c[:, None] + smoothing)
    enc[c == 0] = np.nan  # новая сущность — честный пропуск, модель сама решит
    return enc, c


def _lag(key, times, Y, train_rows, n):
    """Для каждой строки: среднее Y той же сущности в последний период строго раньше её периода."""
    k = Y.shape[1]
    hist = pd.DataFrame(Y[train_rows], columns=[f"y{j}" for j in range(k)]).assign(_k=key[train_rows], _t=times[train_rows])
    hist = hist.dropna(subset=["_t"]).groupby(["_k", "_t"], as_index=False).mean().sort_values("_t")
    hist["_t_prev"] = hist["_t"]
    query = pd.DataFrame({"_k": key, "_t": times, "_row": np.arange(n)}).dropna(subset=["_t"]).sort_values("_t")
    merged = pd.merge_asof(query, hist, on="_t", by="_k", allow_exact_matches=False).sort_values("_row")
    lag = np.full((n, k), np.nan)
    gap = np.full(n, np.nan)
    rows = merged["_row"].to_numpy()
    lag[rows] = merged[[f"y{j}" for j in range(k)]].to_numpy()
    gap[rows] = (merged["_t"] - merged["_t_prev"]).to_numpy()
    return lag, gap


def _temporal_encode(key, times, Y, train_rows, smoothing):
    """Apply cumulative group statistics from periods strictly before each row."""
    columns = [f"value_{i}" for i in range(Y.shape[1])]
    history = pd.DataFrame(Y[train_rows], columns=columns).assign(
        key=key[train_rows], timestamp=times[train_rows], count=1,
    ).dropna(subset=["timestamp"])
    query = pd.DataFrame({"key": key, "timestamp": times, "row": np.arange(len(key))})
    query = query.dropna(subset=["timestamp"]).sort_values("timestamp")
    result = np.full((len(key), len(columns)), np.nan)
    counts = np.zeros(len(key))
    if history.empty or query.empty:
        return result, counts
    stats = columns + ["count"]
    grouped = history.groupby(["key", "timestamp"], as_index=False)[stats].sum().sort_values("timestamp")
    grouped[stats] = grouped.groupby("key", sort=False)[stats].cumsum()
    overall = history.groupby("timestamp", as_index=False)[stats].sum()
    overall[stats] = overall[stats].cumsum()
    local = pd.merge_asof(query, grouped, on="timestamp", by="key", allow_exact_matches=False)
    global_stats = pd.merge_asof(query, overall, on="timestamp", allow_exact_matches=False)
    known = local["count"].notna().to_numpy()
    rows = local.loc[known, "row"].to_numpy()
    count = local.loc[known, "count"].to_numpy()
    prior = global_stats.loc[known, columns].to_numpy() / global_stats.loc[known, "count"].to_numpy()[:, None]
    result[rows] = (local.loc[known, columns].to_numpy() + smoothing * prior) / (count[:, None] + smoothing)
    counts[rows] = count
    return result, counts


def apply_target_ops(df: pd.DataFrame, ops: list[dict], y_train: np.ndarray, n_train: int, train_rows: np.ndarray,
                     classes: list | None, seed: int = 42, folds: int = 5, time_values=None) -> pd.DataFrame:
    """df — признаки train+test подряд. train_rows — строки train, чьи таргеты разрешено видеть
    (fit-часть при эксперименте, весь train в финале). Для них кодировка out-of-fold,
    для всех остальных строк — по всем train_rows."""
    from sklearn.model_selection import KFold

    df = df.copy()
    if classes:
        index = {str(c): i for i, c in enumerate(classes)}
        Y = np.eye(len(classes))[[index[str(v)] for v in y_train]]
    else:
        Y = np.asarray(y_train, float)
    for op in ops:
        cols = _existing(df, op["cols"])
        key = _key(df, cols)
        name = "__".join(cols)
        if op["op"] == "target_lag":
            if time_values is None:
                raise ValueError("target_lag доступен только при временной валидации (есть столбец времени)")
            lag, gap = _lag(key, np.asarray(time_values, float), Y.reshape(len(Y), -1), train_rows, len(df))
            if classes:
                for j, c in enumerate(classes):
                    df[f"lag_{name}__{c}"] = lag[:, j]
            else:
                df[f"lag_{name}"] = lag[:, 0]
            df[f"lag_{name}__gap"] = gap
            continue
        smoothing = float(op.get("smoothing", 5))
        k = Y.shape[1] if Y.ndim == 2 else 1
        enc = np.full((len(df), k), np.nan)
        cnt = np.zeros(len(df))
        if time_values is not None:
            enc, cnt = _temporal_encode(key, np.asarray(time_values, float),
                                        Y.reshape(len(Y), -1), train_rows, smoothing)
        else:
            enc = np.full((len(df), k), np.nan)
            cnt = np.zeros(len(df))
            other = np.setdiff1d(np.arange(len(df)), train_rows)
            enc[other], cnt[other] = _encode(key[train_rows], Y[train_rows], key[other], smoothing)
            splits = min(folds, len(train_rows))
            if splits >= 2:
                for a, b in KFold(splits, shuffle=True, random_state=seed).split(train_rows):
                    rows_a, rows_b = train_rows[a], train_rows[b]
                    enc[rows_b], cnt[rows_b] = _encode(key[rows_a], Y[rows_a], key[rows_b], smoothing)
        if classes:
            for j, c in enumerate(classes):
                df[f"te_{name}__{c}"] = enc[:, j]
        else:
            df[f"te_{name}"] = enc[:, 0]
        df[f"te_{name}__count"] = cnt
    return df


def find_entity_keys(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str], target: str,
                     task_type: str, exclude=(), max_cols: int = 4, max_seconds: float = 30) -> tuple[list[dict], list[dict]]:
    """Ищем комбинацию столбцов, которая ведёт себя как ID сущности: значения повторяются
    внутри train, встречаются в test, а таргет внутри группы почти постоянен.

    Возвращает (ключи сущности, одиночные столбцы-кандидаты для target_encode)."""
    import time

    start = time.time()
    n = len(train)
    if task_type == "regression":
        y = pd.to_numeric(train[target], errors="coerce").to_numpy(float)
        if np.nanmin(y) >= 0 and pd.Series(y).skew() > 1:
            y = np.log1p(y)
        total = np.nanstd(y) or 1.0
    else:
        y = train[target].astype(str).to_numpy()
    date_parts = ("__ts_days", "__year", "__month", "__day", "__dow", "__hour")
    derived = ("__mean", "__lag", "__dev", "__hours", "hours_", "hist__", "match__", "__rows", "__max_")

    def discrete(c):  # ID-подобная: категория или целое; производные и вещественные признаки — не ключ сущности
        s = train[c]
        if any(m in c for m in derived):
            return False
        if s.dtype == object or str(s.dtype) == "category":
            return True
        v = pd.to_numeric(s, errors="coerce").dropna()
        return len(v) > 0 and bool(np.allclose(v.head(5000), np.round(v.head(5000))))

    pool = [c for c in feature_cols if c not in exclude and not c.endswith(date_parts)
            and 10 < train[c].nunique() < 0.95 * n and discrete(c)]
    base_purity = 0.0 if task_type == "regression" else float(pd.Series(y).value_counts(normalize=True).iloc[0])
    codes_tr = {c: train[c].astype(str).to_numpy() for c in pool}
    codes_te = {c: test[c].astype(str).to_numpy() for c in pool}

    def evaluate(cols):
        kt = pd.Series(codes_tr[cols[0]]) if len(cols) == 1 else pd.Series(["|".join(t) for t in zip(*(codes_tr[c] for c in cols))])
        ke = pd.Series(codes_te[cols[0]]) if len(cols) == 1 else pd.Series(["|".join(t) for t in zip(*(codes_te[c] for c in cols))])
        match = float(ke.isin(set(kt)).mean())
        size = kt.map(kt.value_counts())
        rep = (size >= 2).to_numpy()
        if rep.sum() < 50:
            return None
        if task_type == "regression":
            frame = pd.DataFrame({"k": kt, "y": y})
            # leave-one-out: среднее группы без самой строки. С собственной строкой почти уникальный ключ из
            # непрерывных значений (traffic_volume, weather_impact_score__mean24) выглядел «однородным».
            resid = (frame["y"] - frame.groupby("k")["y"].transform("mean")) * (size / (size - 1)).where(size > 1)
            purity = 1 - float(np.sqrt(np.nanmean(resid[rep] ** 2)) / total)
        else:
            frame = pd.DataFrame({"k": kt[rep], "y": y[rep]})
            counts = frame.groupby(["k", "y"]).size()
            top = counts.groupby(level=0).max()
            groups = counts.groupby(level=0).sum()
            purity = float((top - 1).sum() / max((groups - 1).sum(), 1))  # leave-one-out, как и для регрессии
        return {"cols": list(cols), "test_rows_with_known_key": round(match, 3), "train_rows_repeated": round(float(rep.mean()), 3),
                "target_purity_within_key": round(purity, 3), "score": match * float(rep.mean()) * purity}

    best, chosen, singles = None, [], []
    while len(chosen) < max_cols and time.time() - start < max_seconds:
        candidates = [r for c in pool if c not in chosen and (r := evaluate(chosen + [c])) is not None]
        if not candidates:
            break
        if not chosen:
            singles = sorted(candidates, key=lambda d: -d["score"])
        top = max(candidates, key=lambda d: d["score"])
        if best and top["score"] <= best["score"] * 1.02:
            break
        best, chosen = top, top["cols"]
    # Ключ полезен, только если таргет внутри него заметно однороднее, чем в среднем по данным.
    # одиночные столбцы с однородным таргетом — кандидаты для target_encode (подсказка LLM)
    te_candidates = [
        {"col": d["cols"][0], "purity": d["target_purity_within_key"], "test_coverage": d["test_rows_with_known_key"]}
        for d in singles if d["target_purity_within_key"] >= max(0.3, base_purity + 0.1)][:6]
    if not best or best["test_rows_with_known_key"] < 0.2 or best["target_purity_within_key"] < max(0.3, base_purity + 0.1):
        return [], te_candidates
    best["score"] = round(best["score"], 3)
    return [best], te_candidates
