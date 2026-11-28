"""Понимание задачи: поиск файлов, target, тип задачи, метрика, профиль данных."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from agent_metrics import METRICS, normalize_metric


@dataclass
class Task:
    task_dir: Path
    description: str
    train_path: Path | None
    test_path: Path | None
    sample_path: Path | None
    dictionary_path: Path | None
    id_col: str | None
    target: str
    task_type: str  # "regression" | "classification"
    metric: str
    output_mode: str = "label"  # "label" | "proba" (бинарная вероятность)
    classes: list = field(default_factory=list)
    cat_cols: list = field(default_factory=list)
    feature_cols: list = field(default_factory=list)
    dictionary: dict = field(default_factory=dict)

    sample: pd.DataFrame | None = None

    @property
    def maximize(self) -> bool:
        return METRICS[self.metric].maximize

    def summary(self) -> dict:
        return {"target": self.target, "task_type": self.task_type, "metric": self.metric,
                "maximize": self.maximize, "id_col": self.id_col, "output_mode": self.output_mode,
                "classes": [str(c) for c in self.classes][:50], "n_features": len(self.feature_cols),
                "positive_class": str(self.classes[1]) if len(self.classes) == 2 else None,
                "categorical": self.cat_cols}


def _find_csv(task_dir: Path, text: str, stem: str) -> Path | None:
    """Ищем файл сначала по путям из task.md, затем рекурсивно рядом с task.md."""
    for match in re.findall(r"[`'\"]?([\w./\\-]*%s[\w-]*\.csv)" % stem, text):
        candidate = (task_dir / match).resolve()
        if candidate.is_file():
            return candidate
    found = sorted(task_dir.rglob(f"{stem}*.csv"), key=lambda p: (len(p.parts), str(p)))
    found = [p for p in found if "agent_runs" not in p.parts]
    return found[0] if found else None


def _metric_from_text(text: str, task_type: str | None, n_classes: int) -> str | None:
    lower = text.lower()
    patterns = [
        ("qwk", r"\bqwk\b|quadratic[\s_-]+weighted[\s_-]+kappa|квадратичн\w*\s+взвешенн\w*\s+каппа"),
        ("rmsle", r"rmsle|root mean squared log"),
        ("rmse", r"\brmse\b|root mean squared error"),
        ("mape", r"\bmape\b"),
        ("mae", r"\bmae\b|mean absolute error"),
        ("r2", r"\br2\b|r²|r\^2"),
        ("macro_f1", r"macro[\s_-]*f1|f1[\s_-]*macro|average=[\"']macro"),
        ("weighted_f1", r"weighted[\s_-]*f1|f1[\s_-]*weighted"),
        ("average_precision", r"average[\s_-]+precision|\bpr[\s_-]*auc\b|\bap\b"),
        ("roc_auc", r"roc[\s_-]*auc|\bauc\b|gini"),
        ("log_loss", r"log[\s_-]*loss|logloss|cross[\s_-]*entropy"),
        ("accuracy", r"\baccuracy\b|точност"),
        ("f1", r"\bf1\b"),
    ]
    # Приоритет — строки про «основную метрику» / «метрику оценки».
    lines = [l for l in lower.splitlines() if "основн" in l or "метрик" in l or "metric" in l]
    for scope in ("\n".join(l for l in lines if "основн" in l), "\n".join(lines), lower):
        hits = []
        for name, pattern in patterns:
            m = re.search(pattern, scope)
            if m:
                hits.append((m.start(), name))
        hits = [(pos, name) for pos, name in hits
                if task_type is None or METRICS[name].task_type == task_type]
        if hits:
            name = min(hits)[1]
            if name == "f1" and n_classes > 2:
                name = "macro_f1"
            return name
    if task_type is None:
        return None
    if task_type == "regression":
        return "rmse"
    return "macro_f1" if n_classes > 2 else "roc_auc"


def _positive_class(text: str, classes: list, y: pd.Series):
    """Бинарная задача: какой класс положительный (для F1/precision/recall и колонки вероятности).

    Сортировка строк даёт ['alert', 'normal'] — положительным стал бы 'normal'. Поэтому: явное упоминание
    в task.md, затем 1/True, иначе — редкий класс (F1 обычно считают по редкому событию).
    """
    lower = text.lower()
    marker = r"(positive|положительн\w*|целев\w*\s+класс\w*|pos_label)"
    named = []
    for c in classes:
        name = re.escape(str(c).lower())
        if re.search(marker + r"[^\n]{0,60}?[`'\"«(\s=:]" + name + r"\b", lower) or \
                re.search(r"\b" + name + r"[`'\"»)]?[^\n]{0,30}?" + marker, lower):
            named.append(c)
    if len(named) == 1:
        return named[0]
    as_str = {str(c).lower(): c for c in classes}
    for pos in ("1", "1.0", "true", "yes", "да"):
        if pos in as_str:
            return as_str[pos]
    counts = y.astype(str).value_counts()
    return min(classes, key=lambda c: (counts.get(str(c), 0), str(c)))


def _sample_is_probability(sample, target):
    if sample is None or target not in sample.columns:
        return False
    values = pd.to_numeric(sample[target].iloc[:1000], errors="coerce").dropna()
    return bool(len(values)) and values.between(0, 1).all() and not np.allclose(values, values.round())


def _read_dictionary(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        frame = pd.read_csv(path)
    except Exception:
        return {}
    cols = {c.lower(): c for c in frame.columns}
    name_col = cols.get("feature") or cols.get("column") or frame.columns[0]
    out = {}
    for _, row in frame.iterrows():
        out[str(row[name_col])] = {k: (None if pd.isna(v) else str(v)) for k, v in row.items() if k != name_col}
    return out


_BAD_NAME_CHARS = re.compile(r'[",:\[\]{}]')


def _clean_columns(train: pd.DataFrame, test: pd.DataFrame, skip: set, dictionary: dict) -> dict:
    """Пустые колонки — прочь, имена признаков — без символов, запрещённых LightGBM.

    Kaggle-выгрузки часто содержат служебную пустую колонку вроде `Unnamed: 32`: LightGBM падает
    на двоеточии в имени («special JSON characters»), а пользы от колонки без значений нет.
    id и target не трогаем — их имена нужны в submission. Возвращает {старое имя: новое}.
    """
    empty = [c for c in train.columns if c not in skip and c in test.columns
             and train[c].isna().all() and test[c].isna().all()]
    train.drop(columns=empty, inplace=True)
    test.drop(columns=empty, inplace=True)
    renames, used = {}, set(train.columns) | set(test.columns)
    for c in list(train.columns):
        if c in skip or c not in test.columns or not _BAD_NAME_CHARS.search(str(c)):
            continue
        new = _BAD_NAME_CHARS.sub("_", str(c)).strip("_") or "col"
        while new in used:
            new += "_"
        used.add(new)
        renames[c] = new
    if renames:
        train.rename(columns=renames, inplace=True)
        test.rename(columns=renames, inplace=True)
        for old, new in renames.items():
            if old in dictionary:
                dictionary[new] = dictionary.pop(old)
    return {"dropped_empty": empty, "renamed": renames}


def _expand_dates(train: pd.DataFrame, test: pd.DataFrame, skip: set) -> list[str]:
    """Строковые даты -> числовые части. Возвращает имена исходных столбцов-дат."""
    found = []
    for c in train.columns:
        if c in skip or c not in test.columns or not (train[c].dtype == object or pd.api.types.is_datetime64_any_dtype(train[c])):
            continue
        sample = train[c].dropna().astype(str).head(500)
        if sample.empty or not sample.str.contains(r"\d{1,4}[-/.:]\d{1,2}").mean() > 0.9:
            continue
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed", utc=True)
        if parsed.notna().mean() < 0.9:
            continue
        found.append(c)
        for frame in (train, test):
            d = pd.to_datetime(frame[c], errors="coerce", format="mixed", utc=True)
            frame[f"{c}__ts_days"] = (d - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() / 86400
            frame[f"{c}__year"] = d.dt.year
            frame[f"{c}__month"] = d.dt.month
            frame[f"{c}__day"] = d.dt.day
            frame[f"{c}__dow"] = d.dt.dayofweek
            frame[f"{c}__hour"] = d.dt.hour
            frame.drop(columns=[c], inplace=True)
    return found


def _expand_text(train: pd.DataFrame, test: pd.DataFrame, skip: set, top_words: int = 50, *, fit_rows=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Свободный текст -> длина, число слов и частоты самых частых слов.

    Без этого текст попадает в модель категорией, где почти каждое значение уникально (accuracy ~ монетка).
    Признак текста: строки, в среднем ≥3 слов, и большинство значений уникальны.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    fit_rows = np.arange(len(train)) if fit_rows is None else fit_rows
    fit_size = len(fit_rows)
    dropped = []
    blocks = []
    embedded = 0
    for c in list(train.columns):
        if c in skip or c not in test.columns or train[c].dtype != object:
            continue
        sample = train[c].iloc[fit_rows].dropna().astype(str).head(2000)
        if sample.empty or sample.str.split().str.len().mean() < 3 or sample.nunique() < 0.5 * len(sample):
            continue
        dropped.append(c)
        both = pd.concat([train[c], test[c]], ignore_index=True).fillna("").astype(str).str.lower()
        tokens = both.str.findall(r"\w+")
        counts = pd.Series([t for row in tokens.iloc[fit_rows] for t in set(row)]).value_counts()
        limit = min(200, max(top_words, 4_000_000 // max(len(both), 1)))
        vocab = [word for word, count in counts.items()
                 if max(3, .001 * fit_size) <= count <= .5 * fit_size][:limit]
        feats = {f"{c}__len": both.str.len(), f"{c}__words": tokens.str.len()}
        for i, word in enumerate(vocab):
            safe = re.sub(r"\W", "_", word)[:20]
            feats[f"{c}__w_{i}_{safe}"] = tokens.apply(lambda row: row.count(word)).astype(np.int32)
        if embedded < 3 and 20 <= fit_size and len(both) <= 150_000:
            vectorizer = TfidfVectorizer(min_df=2, max_features=4096, sublinear_tf=True,
                                         dtype=np.float32)
            try:
                fit_matrix = vectorizer.fit_transform(both.iloc[fit_rows])
                components = min(16, fit_matrix.shape[1] - 1, fit_matrix.shape[0] - 1)
                if components >= 2:
                    reducer = TruncatedSVD(n_components=components, n_iter=5, random_state=42)
                    reducer.fit(fit_matrix)
                    vectors = reducer.transform(vectorizer.transform(both))
                    for i in range(components):
                        feats[f"{c}__svd_{i}"] = vectors[:, i]
                    embedded += 1
            except ValueError:  # Empty token vocabulary is possible on scrubbed text.
                pass
        blocks.append(pd.DataFrame(feats))
    if not blocks:
        return train, test
    added = pd.concat(blocks, axis=1)
    added = added.loc[:, ~added.columns.duplicated()]
    added = added.drop(columns=added.columns.intersection(train.columns.union(test.columns)))
    n = len(train)
    return (pd.concat([train.drop(columns=dropped), added.iloc[:n].set_axis(train.index)], axis=1),
            pd.concat([test.drop(columns=dropped), added.iloc[n:].set_axis(test.index)], axis=1))



def discover(task_path: Path, *, on_base=None, db_input=None, expand_text=True) -> tuple[Task, pd.DataFrame, pd.DataFrame]:
    task_path = Path(task_path).resolve()
    task_dir = task_path.parent
    text = task_path.read_text(encoding="utf-8")
    from agent_db import enabled, read_task_tables

    sample_path = _find_csv(task_dir, text, "sample_submission")
    dictionary_path = _find_csv(task_dir, text, "data_dictionary")
    dictionary = _read_dictionary(dictionary_path)
    sample = pd.read_csv(sample_path, dtype=str, keep_default_na=False) if sample_path else None
    train_path = test_path = None
    schema = {}
    joins = []
    if db_input is not None:
        train, test, db_sample, schema = db_input
        train, test = train.copy(), test.copy()
        if sample is None:
            sample = db_sample
    elif enabled():
        def checkpoint(train, test, template, tables):
            if on_base is not None:
                on_base(*discover(task_path, db_input=(train, test, template, tables), expand_text=False))

        train, test, db_sample, schema, joins = read_task_tables(
            database_template=sample is None, local_template=sample, on_base=checkpoint)
        if sample is None:
            sample = db_sample
    else:
        train_path = _find_csv(task_dir, text, "train")
        test_path = _find_csv(task_dir, text, "test")
        if train_path is None or test_path is None:
            raise FileNotFoundError(f"Не найдены train/test CSV рядом с {task_path}")
        train = pd.read_csv(train_path, low_memory=False)
        test = pd.read_csv(test_path, low_memory=False)

    sample_cols = list(sample.columns) if sample is not None else []
    id_col = None
    if sample_cols and sample_cols[0] in test.columns:
        id_col = sample_cols[0]
    elif "id" in test.columns:
        id_col = "id"
    for name, info in dictionary.items():
        if str(info.get("role", "")).lower() in {"id", "identifier"} and name in test.columns:
            id_col = name

    if id_col and test_path is not None:
        test[id_col] = pd.read_csv(test_path, usecols=[id_col], dtype=str, keep_default_na=False)[id_col]

    candidates = [c for c in train.columns if c not in test.columns and c != id_col]
    target = next((c for c in sample_cols[1:] if c in candidates), None)
    if target is None:
        target = next((n for n, i in dictionary.items() if str(i.get("role", "")).lower() == "target" and n in train.columns), None)
    if target is None:
        if len(candidates) != 1:
            raise ValueError(f"Не удалось однозначно определить target: {candidates}")
        target = candidates[0]

    y = train[target]
    lower = text.lower()
    says_cls = bool(re.search(r"классификац|classification", lower))
    says_reg = bool(re.search(r"регресс|regression", lower))
    metric_lines = "\n".join(line for line in text.splitlines()
                             if re.search(r"метрик|metric", line, re.I))
    declared_metric = _metric_from_text(metric_lines, None, 0)
    if declared_metric:
        task_type = METRICS[declared_metric].task_type
    elif says_reg and not says_cls:
        task_type = "regression"
    elif says_cls and not says_reg:
        task_type = "classification"
    elif not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        task_type = "classification"
    else:
        is_int = np.allclose(y.dropna(), np.round(y.dropna()))
        task_type = "classification" if is_int and y.nunique() <= 30 else "regression"

    if task_type == "regression":
        y = pd.to_numeric(y, errors="coerce").replace([np.inf, -np.inf], np.nan)
    dropped_labels = int(y.isna().sum())
    train = train.loc[y.notna()].copy().reset_index(drop=True)
    train[target] = y.dropna().to_numpy()
    y = train[target]
    if y.empty:
        raise ValueError("Нет строк train с пригодным таргетом")
    classes = sorted(y.dropna().unique().tolist(), key=str) if task_type == "classification" else []
    if len(classes) == 2:
        positive = _positive_class(text, classes, y)
        classes = [c for c in classes if c != positive] + [positive]  # положительный — classes[1]
    metric = normalize_metric(_metric_from_text(text, task_type, len(classes)))

    if metric == "average_precision" and len(classes) != 2:
        raise ValueError("Average Precision требует бинарную задачу")

    output_mode = "label"
    if task_type == "classification":
        other = [c for c in sample_cols if c != id_col]
        if len(classes) > 2 and len(other) == len(classes) and {str(c) for c in other} == {str(c) for c in classes}:
            output_mode = "proba_multi"  # по колонке вероятности на каждый класс
        elif len(classes) == 2 and (metric in {"average_precision", "roc_auc", "log_loss"} or _sample_is_probability(sample, target)):
            output_mode = "proba"

    from agent_cleaning import clean_features
    value_changes = clean_features(train, test, {id_col, target}, dictionary)
    cleaning = _clean_columns(train, test, skip={id_col, target}, dictionary=dictionary)
    _expand_dates(train, test, skip={id_col, target})
    if expand_text:
        train, test = _expand_text(train, test, skip={id_col, target})
    feature_cols = [c for c in test.columns if c != id_col and c in train.columns]
    cat_cols = []
    for c in feature_cols:
        dtype = str(dictionary.get(c, {}).get("dtype", "")).lower()
        if train[c].dtype == object or train[c].dtype == bool or "categ" in dtype or "string" in dtype:
            cat_cols.append(c)

    task = Task(task_dir=task_dir, description=text, train_path=train_path, test_path=test_path,
                sample_path=sample_path, dictionary_path=dictionary_path, id_col=id_col, target=target,
                task_type=task_type, metric=metric, output_mode=output_mode, classes=classes,
                cat_cols=cat_cols, feature_cols=feature_cols, dictionary=dictionary, sample=sample)
    task.cleaning = {**cleaning, "values": value_changes, "dropped_labels": dropped_labels}
    task.db_schema = schema
    task.db_joins = joins
    return task, train, test


def profile(task: Task, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Компактный профиль данных для LLM: только факты, без интерпретаций."""
    feats = {}
    for c in task.feature_cols:
        s, t = train[c], test[c]
        info = {"dtype": "category" if c in task.cat_cols else str(s.dtype),
                "missing_train": round(float(s.isna().mean()), 4),
                "missing_test": round(float(t.isna().mean()), 4),
                "nunique": int(s.nunique())}
        if c in task.cat_cols:
            seen = set(s.dropna().astype(str))
            info["unseen_in_test_share"] = round(float((~t.dropna().astype(str).isin(seen)).mean()) if t.notna().any() else 0.0, 4)
            info["top"] = s.astype(str).value_counts().head(5).to_dict()
        else:
            num = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
            test_num = pd.to_numeric(t, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            low, high = num.min(), num.max()
            info.update({"min": float(low) if num.notna().any() else None,
                         "max": float(high) if num.notna().any() else None,
                         "zeros_share": round(float((num == 0).mean()), 4)})
            if len(num) >= 500 and info["nunique"] > 20:
                q1, q3 = num.quantile([.25, .75]).to_numpy()
                iqr = q3 - q1
                if np.isfinite(iqr) and iqr > 0:
                    info["extreme_tail_share"] = round(float(((num < q1 - 6 * iqr) | (num > q3 + 6 * iqr)).mean()), 4)
            if num.notna().any() and not test_num.empty:
                info["median_train"] = float(num.median())
                info["median_test"] = float(test_num.median())
                info["outside_train_range_share"] = round(float(((test_num < low) | (test_num > high)).mean()), 4)
        desc = task.dictionary.get(c, {}).get("description_ru")
        if desc:
            info["description"] = desc[:120]
        feats[c] = info
    y = train[task.target]
    if task.task_type == "regression":
        target = {"mean": float(y.mean()), "std": float(y.std()), "skew": round(float(y.skew()), 3),
                  "min": float(y.min()), "max": float(y.max()),
                  "quantiles": {str(q): float(y.quantile(q)) for q in (0.01, 0.25, 0.5, 0.75, 0.99)}}
    else:
        counts = y.value_counts()
        target = {"class_counts": {str(k): int(v) for k, v in counts.items()},
                  "imbalance_ratio": round(float(counts.max() / max(counts.min(), 1)), 2)}
    dup = train[task.feature_cols].duplicated()
    conflict = 0.0
    if task.task_type == "classification" and dup.any():
        grouped = train.groupby(task.feature_cols, dropna=False)[task.target].nunique()
        conflict = float((grouped > 1).sum() / max(len(grouped), 1))
    return {"train_rows": len(train), "test_rows": len(test), "n_features": len(task.feature_cols),
            "n_categorical": len(task.cat_cols), "target": target,
            "duplicate_feature_rows_share": round(float(dup.mean()), 4),
            "conflicting_label_groups_share": round(conflict, 4), "features": feats}
