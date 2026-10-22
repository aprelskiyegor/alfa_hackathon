"""Learned feature operations with cross-fitting and strictly past-only history."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold

from .validation import time_values


CATALOG = {
    "drop": "удалить cols", "log1p": "signed log1p чисел", "missing_flags": "индикаторы пропусков",
    "frequency": "частоты категорий, fit только на training", "ratio": "cols[0]/cols[1], ноль → NaN",
    "row_stats": "mean/std/min/max по числовым cols строки",
    "target_encode": "регрессия: сглаженное среднее y по составному ключу; cross-fit/past-only",
    "target_lag": "регрессия + время: среднее y ключа за последний строго более ранний период",
}


def keys(X, cols):
    # MultiIndex keeps missing values and tuples unambiguous, unlike string joins.
    return pd.MultiIndex.from_frame(X[cols].astype("string").fillna("<MISSING>"))


class FeatureOperations:
    def __init__(self, operations, context, seed):
        self.operations, self.context, self.seed = operations, context, seed

    def fit_transform(self, X, y):
        self.maps_ = {}
        self.history_ = {}
        self.global_ = float(np.mean(y)) if self.context["task_type"] == "regression" else None
        output = X.copy()
        for i, op in enumerate(self.operations):
            cols = op["cols"]
            if any(c not in X for c in cols):
                raise ValueError(f"Нет столбцов операции: {cols}")
            if op["op"] == "frequency":
                for c in cols:
                    self.maps_[(i, c)] = X[c].astype("string").fillna("<MISSING>").value_counts(normalize=True)
            if op["op"] in {"target_encode", "target_lag"}:
                if self.global_ is None:
                    raise ValueError("Target-операции пока поддерживают только регрессию")
                key = keys(X, cols)
                data = pd.DataFrame({"key": list(key), "target": np.asarray(y, dtype=float)})
                stats = data.groupby("key").target.agg(["sum", "count"])
                self.maps_[i] = (stats["sum"] + op["smoothing"]*self.global_)/(stats["count"]+op["smoothing"])
                time_col = self.context.get("time_column")
                if op["op"] == "target_lag" and not time_col:
                    raise ValueError("target_lag требует установленный time_column")
                if time_col:
                    data["time"] = time_values(X[time_col]).to_numpy()
                    # Stored history is training-only, read with time < query time.
                    self.history_[i] = data.groupby(["key", "time"]).target.agg(["sum", "count"]).reset_index()
                if time_col:
                    output[f"op_{i}_{op['op']}"] = self._past(X, i, op)
                else:
                    encoded = np.full(len(X), np.nan)
                    group = self.context.get('group_column')
                    hashes = X[group].astype('string').fillna('<MISSING>') if group else pd.util.hash_pandas_object(X, index=False)
                    if group or hashes.duplicated().mean() > .01:
                        n_groups = hashes.nunique()
                        splits = GroupKFold(n_splits=min(5, n_groups)).split(X, groups=hashes) if n_groups >= 2 else []
                    else:
                        splits = KFold(n_splits=min(5, len(X)), shuffle=True, random_state=self.seed).split(X)
                    for a, b in splits:
                        part = data.iloc[a]
                        prior = part.target.mean()
                        stat = part.groupby("key").target.agg(["sum", "count"])
                        mapping = (stat["sum"] + op["smoothing"]*prior)/(stat["count"]+op["smoothing"])
                        encoded[b] = pd.Series(list(key[b])).map(mapping).fillna(prior).to_numpy()
                    output[f"op_{i}_{op['op']}"] = encoded
        return self._plain(X, output)

    def _past(self, X, i, op):
        history = self.history_[i].copy()
        query_keys = list(keys(X, op['cols']))
        codes, _ = pd.factorize(pd.Series(history['key'].tolist()+query_keys), sort=False)
        history['group'] = codes[:len(history)]
        def clock(values):
            values = time_values(values)
            return values.astype('int64') if pd.api.types.is_datetime64_any_dtype(values) else values.astype(float)
        history['time'] = clock(history['time'])
        query = pd.DataFrame({'group': codes[len(history):], 'time': clock(X[self.context['time_column']]).to_numpy(),
                              'row': np.arange(len(X))})
        history = history.sort_values('time')
        if op['op'] == 'target_encode':
            history['total'] = history.groupby('group')['sum'].cumsum()
            history['number'] = history.groupby('group')['count'].cumsum()
        else:
            history['total'], history['number'] = history['sum'], history['count']
            lag = op.get('lag', 1)
            if lag > 1:
                history[['total', 'number']] = history.groupby('group')[['total', 'number']].shift(lag-1)
        # asof scales to unique timestamps and excludes the entire current period.
        joined = pd.merge_asof(query.sort_values('time'), history[['group', 'time', 'total', 'number']],
                               on='time', by='group', direction='backward', allow_exact_matches=False)
        if op['op'] == 'target_encode':
            global_history = history.groupby('time')[['sum', 'count']].sum().cumsum().reset_index()
            global_history['prior'] = global_history['sum']/global_history['count']
            joined = pd.merge_asof(joined.sort_values('time'), global_history[['time', 'prior']],
                                   on='time', direction='backward', allow_exact_matches=False)
            joined['value'] = (joined['total']+op['smoothing']*joined['prior'])/(joined['number']+op['smoothing'])
        else:
            joined['value'] = joined['total']/joined['number']
        return joined.sort_values('row')['value'].to_numpy()

    def transform(self, X):
        output = X.copy()
        for i, op in enumerate(self.operations):
            if op["op"] in {"target_encode", "target_lag"}:
                output[f"op_{i}_{op['op']}"] = (self._past(X, i, op) if i in self.history_ else
                    pd.Series(list(keys(X, op["cols"])), index=X.index).map(self.maps_[i]).fillna(self.global_))
        return self._plain(X, output)

    def _plain(self, X, output):
        drops = []
        for i, op in enumerate(self.operations):
            cols, kind = op["cols"], op["op"]
            if kind == "drop":
                drops.extend(cols)
            elif kind == "frequency":
                for c in cols:
                    output[f"op_{i}_{c}_freq"] = X[c].astype("string").fillna("<MISSING>").map(self.maps_[(i, c)]).fillna(0).to_numpy()
            elif kind == "missing_flags":
                for c in cols:
                    output[f"op_{i}_{c}_missing"] = X[c].isna().astype("int8")
            elif kind == "log1p":
                for c in cols:
                    v = pd.to_numeric(X[c], errors="coerce")
                    output[f"op_{i}_{c}_log"] = np.sign(v)*np.log1p(abs(v))
            elif kind == "ratio":
                output[f"op_{i}_ratio"] = pd.to_numeric(X[cols[0]], errors="coerce")/pd.to_numeric(X[cols[1]], errors="coerce").replace(0, np.nan)
            elif kind == "row_stats":
                frame = X[cols].apply(pd.to_numeric, errors="coerce")
                for stat in ["mean", "std", "min", "max"]:
                    output[f"op_{i}_{stat}"] = getattr(frame, stat)(axis=1)
        output = output.drop(columns=list(set(drops)))
        if output.shape[1] == 0 or output.shape[1] > max(400, 5*X.shape[1]):
            raise ValueError("Недопустимое число признаков")
        return output.replace([np.inf, -np.inf], np.nan)
