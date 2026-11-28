"""Fitted, target-free feature operators. All statistics are learned from the supplied fit frame."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer


LEARNED = {"bin", "freq_encode", "group_stats", "quantile_clip", "quantile_transform"}
MAX_QUANTILE_COLS = 32


def numeric(s):
    if (not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
            or pd.api.types.is_complex_dtype(s)):
        raise ValueError(f"{s.name}: expected a real numeric column, got {s.dtype}")
    return s.astype("float64").replace([np.inf, -np.inf], np.nan)


def group_key(frame, by):
    # Preserve composite key boundaries and distinguish missing keys from literal strings.
    parts = frame[by].astype(object).where(frame[by].notna(), None)
    return pd.Series(list(parts.itertuples(index=False, name=None)), index=frame.index)


@dataclass
class FittedOp:
    op: dict
    states: dict
    notes: dict

    @classmethod
    def fit(cls, op, frame, seed):
        kind = op["op"]
        cols = op["cols"]
        if not cols or len(set(cols)) != len(cols):
            raise ValueError(f"{kind}: expected distinct input columns")
        states, notes = {}, {}
        if kind == "group_stats":
            by = op["by"] if isinstance(op["by"], list) else [op["by"]]
            keys = group_key(frame, by)
        for c in cols:
            if kind == "freq_encode":
                # Separate missing mass from the category lookup (pandas has several null types).
                s = frame[c]
                states[c] = (s.dropna().value_counts() / len(s), s.isna().mean())
                continue
            if kind == "group_stats":
                x = pd.to_numeric(frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
                grouped = x.groupby(keys, sort=False)
                stats = set(op.get("stats", ["mean"]))
                if stats - {"count", "rank_pct", "mean", "std", "median", "min", "max"}:
                    raise ValueError("group_stats: unsupported statistic")
                table = grouped.agg(sorted((stats - {"rank_pct"}) | {"count"}))
                ranks = ({key: np.sort(v.dropna().to_numpy(dtype=float)) for key, v in grouped}
                         if "rank_pct" in stats else {})
                states[c] = (table, ranks)
                continue
            # Historical bin also accepts numeric strings.
            x = (pd.to_numeric(frame[c], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
                 if kind == "bin" else numeric(frame[c]))
            finite = x.dropna().to_numpy()
            if not len(finite):
                states[c] = None
                notes[c] = "no finite fit values: output missing"
            elif kind == "bin":
                edges = np.unique(np.quantile(finite, np.linspace(0, 1, int(op.get("q", 10)) + 1)))
                states[c] = edges[1:-1]
                if len(edges) == 1:
                    notes[c] = "constant fit: single bin"
            elif kind == "quantile_clip":
                with np.errstate(over="ignore", invalid="ignore"):
                    bounds = np.quantile(finite, [op["lower"], op["upper"]])
                if not np.isfinite(bounds).all():
                    states[c] = None
                    notes[c] = "nonfinite fit bounds: output missing"
                    continue
                states[c] = bounds
                if states[c][0] == states[c][1]:
                    notes[c] = "bounds coincide: finite values mapped to fit bound"
            elif kind == "quantile_transform":
                if np.min(finite) == np.max(finite):
                    states[c] = 0.5 if op["distribution"] == "uniform" else 0.0
                    notes[c] = "constant fit: mapped to distribution midpoint"
                else:
                    states[c] = QuantileTransformer(
                        n_quantiles=min(op["n_quantiles"], len(finite)), subsample=10000,
                        output_distribution=op["distribution"], random_state=seed
                    ).fit(finite.reshape(-1, 1))
        return cls(op, states, notes)

    def transform(self, frame):
        kind = self.op["op"]
        out = {}
        if kind == "group_stats":
            by = self.op["by"] if isinstance(self.op["by"], list) else [self.op["by"]]
            keys = group_key(frame, by)
            name = "_".join(by)
        for c, state in self.states.items():
            if kind == "freq_encode":
                freq, missing = state
                s = frame[c]
                out[c + "__freq"] = s.astype(object).map(freq).fillna(0.).where(s.notna(), missing)
            elif kind == "group_stats":
                table, ranks = state
                x = pd.to_numeric(frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
                for stat in self.op.get("stats", ["mean"]):
                    if stat == "rank_pct":
                        result = np.full(len(x), np.nan)
                        for key, positions in keys.groupby(keys, sort=False).indices.items():
                            ref = ranks.get(key)
                            if ref is None or len(ref) < 2:
                                continue
                            values = x.iloc[positions].to_numpy(dtype=float, na_value=np.nan)
                            mask = np.isfinite(values)
                            v = values[mask]
                            left, right = ref.searchsorted(v), ref.searchsorted(v, "right")
                            # pandas average percentile for ties; empirical CDF between observations.
                            result[positions[mask]] = (left + right + (right > left)) / (2 * len(ref))
                        out[f"{c}__rank_in_{name}"] = result
                    else:
                        values = keys.map(table[stat]).astype(float)
                        out[f"{c}__{stat}_by_{name}"] = values.fillna(0) if stat == "count" else values
                        if stat == "mean":
                            out[f"{c}__dev_by_{name}"] = x - values
            else:
                suffix = {"bin": "bin", "quantile_clip": "clip",
                          "quantile_transform": "qt_" + self.op.get("distribution", "")}[kind]
                x = (pd.to_numeric(frame[c], errors="coerce").astype(float) if kind == "bin" else numeric(frame[c]))
                values = x.to_numpy()
                mask = np.isfinite(values)
                result = np.full(len(x), np.nan)
                if state is not None and mask.any():
                    if kind == "bin":
                        result[mask] = np.searchsorted(state, values[mask], side="left")
                    elif kind == "quantile_clip":
                        result[mask] = np.clip(values[mask], *state)
                    elif isinstance(state, QuantileTransformer):
                        result[mask] = state.transform(values[mask, None]).ravel()
                    else:
                        result[mask] = state
                out[f"{c}__{suffix}"] = result
        if set(out).intersection(frame.columns):
            raise ValueError(f"{kind}: output column already exists: {sorted(set(out).intersection(frame.columns))}")
        return pd.DataFrame(out, index=frame.index)
