"""Task contract, file discovery, profiling and leakage-aware validation."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
from importlib.metadata import version, PackageNotFoundError
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit

METRICS = {"rmse", "mae", "r2", "macro_f1", "weighted_f1", "f1", "accuracy", "roc_auc", "log_loss"}
MAXIMIZE = {"r2", "macro_f1", "weighted_f1", "f1", "accuracy", "roc_auc"}
PROBABILITY_METRICS = {"roc_auc", "log_loss"}


def resolve_file(task_path, name, text):
    root = task_path.parent
    declared = re.findall(r"`([^`\n]*" + re.escape(name) + r")`", text)
    for entry in declared:
        candidate = (root / entry).resolve()
        if candidate.is_file():
            return candidate
    if (root / name).is_file():
        return root / name
    candidates = list(root.rglob(name))
    if len(candidates) != 1:
        raise ValueError(f"Не найден однозначный {name}: {candidates}")
    return candidates[0]


@dataclass
class Task:
    path: Path
    text: str
    files: dict
    target: str
    ids: list
    features: list
    categories: list
    task_type: str
    metric: str
    classes: list
    output_columns: list
    positive_class: object = None
    positive_class_source: str = 'sorted_default'

    def context(self):
        from .schemas import TaskSpec
        return TaskSpec.model_validate({"target": self.target, "id_columns": self.ids,
                "features": self.features, "categories": self.categories,
                "task_type": self.task_type, "metric": self.metric,
                "classes": self.classes,
                "positive_class": (self.positive_class if self.positive_class is not None else self.classes[-1]) if len(self.classes) == 2 else None,
                "positive_class_source": self.positive_class_source}).model_dump()


def load_task(path, target=None, task_type=None, metric=None, positive_class=None):
    path = Path(path).resolve()
    text = path.read_text(encoding="utf-8-sig")
    files = {name: str(resolve_file(path, name + ".csv", text))
             for name in ["train", "test", "data_dictionary", "sample_submission"]}
    train, test, dictionary, template = [pd.read_csv(files[k]) for k in files]
    if train.columns.duplicated().any() or test.columns.duplicated().any():
        raise ValueError("Повторяющиеся имена столбцов")
    if "feature" not in dictionary or "role" not in dictionary:
        raise ValueError("Словарь должен содержать feature и role")
    targets = dictionary.loc[dictionary.role.eq("target"), "feature"].tolist()
    if target is None:
        candidates = targets or [c for c in train if c not in test]
        if len(candidates) != 1:
            raise ValueError("Неоднозначный таргет; укажите --target")
        target = candidates[0]
    if target not in train or target in test or train[target].isna().any():
        raise ValueError("Таргет должен быть только в train и не иметь пропусков")
    ids = dictionary.loc[dictionary.role.eq("id"), "feature"].tolist()
    ids = [c for c in ids if c in test and c in template]
    if not ids:
        ids = [c for c in template if c in test and c != target]
    if len(template) != len(test) or len(template.columns) != len(ids) + 1 or target not in template:
        raise ValueError("MVP поддерживает один столбец ответа с метками/числами; несовместимый шаблон")
    for col in ids:
        if test[col].isna().any() or not template[col].equals(test[col]):
            raise ValueError(f"Шаблон не совпадает с test по {col}")
    if ids and (test.duplicated(ids).any() or train.duplicated(ids).any()):
        raise ValueError("ID должны быть уникальными")
    features = [c for c in train if c not in ids + [target]]
    if set(test.columns) != set(features + ids) or not features:
        raise ValueError("Схемы признаков train и test не совпадают")
    lower = text.lower()
    if metric is None:
        # Restrict to the task's explicit evaluation/result section when possible.
        sections = re.split(r"(?im)^## .*?(?:предсказать|оценк|метрик|evaluation)", text)
        evaluation = sections[-1].lower() if len(sections) > 1 else lower
        patterns = [("rmse", r"\brmse\b"), ("mae", r"\bmae\b"),
                    ("roc_auc", r"roc[ _-]?auc"), ("log_loss", r"log[ _-]?loss"),
                    ("macro_f1", r"macro[ _-]?f1|f1[ _-]?macro"),
                    ("weighted_f1", r"weighted[ _-]?f1"),
                    ("f1", r"\bf1\b"),
                    ("accuracy", r"\baccuracy\b"), ("r2", r"\br[²2]\b")]
        matches = [(m.start(), name) for name, pat in patterns if (m := re.search(pat, evaluation))]
        if not matches:
            raise ValueError("Метрика не распознана; укажите --metric")
        metric = min(matches)[1]
    if metric not in METRICS:
        raise ValueError(f"Неподдерживаемая метрика: {metric}")
    inferred = "regression" if metric in {"rmse", "mae", "r2"} else "classification"
    task_type = task_type or inferred
    if task_type != inferred:
        raise ValueError("Тип задачи противоречит метрике")
    if task_type == "regression" and not pd.api.types.is_numeric_dtype(train[target]):
        raise ValueError("Регрессионный таргет должен быть числовым")
    if task_type == "regression" and not np.isfinite(train[target].to_numpy()).all():
        raise ValueError("Регрессионный таргет содержит бесконечность")
    declared_cats = dictionary.loc[dictionary.get("dtype", pd.Series(index=dictionary.index, dtype=str)).eq("category"), "feature"].tolist()
    categories = [c for c in features if c in declared_cats or not pd.api.types.is_numeric_dtype(train[c])]
    classes = sorted(train[target].unique().tolist()) if task_type == "classification" else []
    if task_type == "classification" and len(classes) < 2:
        raise ValueError("Для классификации требуется минимум два класса")
    if metric in PROBABILITY_METRICS | {"f1"} and len(classes) != 2:
        raise ValueError("Для ROC AUC, LogLoss и binary F1 в MVP нужны ровно два класса")
    source = 'cli' if positive_class is not None else 'sorted_default'
    if positive_class is None:
        declared = re.findall(r'(?im)^\s*(?:positive_class|положительный класс)\s*[:=]\s*([^\n]+)', text)
        if len(set(declared)) > 1:
            raise ValueError('Противоречивые объявления positive_class')
        if declared:
            positive_class, source = declared[0].strip().strip('`\"\''), 'task'
    if positive_class is not None:
        matches = [c for c in classes if str(c) == str(positive_class)]
        if len(classes) != 2 or len(matches) != 1:
            raise ValueError('positive_class должен однозначно обозначать один из двух классов')
        positive_class = matches[0]
    task = Task(path, text, files, target, ids, features, categories, task_type, metric, classes, template.columns.tolist())
    task.positive_class, task.positive_class_source = positive_class, source
    return task, train, test, template


def profile(task, train, test):
    x = train[task.features]
    numeric = x.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    drift = {}
    for c in numeric:
        scale = float(numeric[c].std())
        if scale > 0:
            delta = float(abs(numeric[c].mean() - pd.to_numeric(test[c], errors="coerce").mean()) / scale)
            if np.isfinite(delta):
                drift[c] = round(delta, 3)
    result = {"train_shape": list(train.shape), "test_shape": list(test.shape),
              "missing_fraction": {c: round(float(v), 4) for c, v in x.isna().mean().items() if v},
              "cardinality": {c: int(x[c].nunique()) for c in task.categories},
              "unknown_categories": {c: int((~test[c].isin(x[c].drop_duplicates())).sum()) for c in task.categories},
              "constant_features": [c for c in x if x[c].nunique(dropna=False) <= 1],
              "duplicate_feature_rows": int(x.duplicated().sum()),
              "mean_shift_std": dict(sorted(drift.items(), key=lambda z: -z[1])[:10])}
    result["available_packages"] = {}
    for package in ["catboost", "lightgbm", "scikit-learn"]:
        try:
            result["available_packages"][package] = version(package)
        except PackageNotFoundError:
            result["available_packages"][package] = None
    y = train[task.target]
    if task.task_type == "classification":
        result["class_counts"] = {str(k): int(v) for k, v in y.value_counts().items()}
        hashes = pd.util.hash_pandas_object(x, index=False)
        conflicts = pd.DataFrame({"group": hashes, "target": y}).groupby("group").target.nunique()
        result["identical_feature_groups_with_conflicting_labels"] = int((conflicts > 1).sum())
    else:
        result["target_quantiles"] = {str(k): float(v) for k, v in y.quantile([0, .01, .5, .99, 1]).items()}
    return result


def make_split(task, train, seed=42, mode="auto", group=None, time_column=None):
    indices = np.arange(len(train))
    y = train[task.target]
    if group:
        if group not in task.features:
            raise ValueError("Неизвестный group-column")
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(indices, groups=train[group].fillna("__MISSING__").astype(str)))
        strategy = f"group:{group}"
    elif time_column:
        if time_column not in task.features or train[time_column].isna().any():
            raise ValueError("Неизвестный time-column или пропуски во времени")
        unique = train[time_column].drop_duplicates().sort_values()
        if len(unique) < 2:
            raise ValueError("Временное разбиение требует минимум два периода")
        cutoff = unique.iloc[min(len(unique)-1, max(1, int(len(unique)*.8)))]
        a = indices[(train[time_column] < cutoff).to_numpy()]
        b = indices[(train[time_column] >= cutoff).to_numpy()]
        strategy = f"time:{time_column}"
    else:
        # Identical feature rows must not leak between train and validation.
        hashes = pd.util.hash_pandas_object(train[task.features], index=False).to_numpy()
        duplicate_fraction = float(pd.Series(hashes).duplicated().mean())
        if mode == "auto" and duplicate_fraction > .01:
            a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(indices, groups=hashes))
            strategy = "group_identical_features"
        else:
            stratify = y if task.task_type == "classification" else None
            if stratify is not None and y.value_counts().min() < 2:
                raise ValueError("Класс с одним примером: нужен другой протокол валидации")
            a, b = train_test_split(indices, test_size=.2, random_state=seed, stratify=stratify)
            strategy = "stratified" if stratify is not None else "random"
    if task.task_type == "classification" and (set(y.iloc[a]) != set(y) or set(y.iloc[b]) != set(y)):
        raise ValueError("Разбиение потеряло классы: выберите другой seed/стратегию")
    fingerprint = hashlib.sha256(np.concatenate([a, [-1], b]).tobytes()).hexdigest()
    return np.asarray(a), np.asarray(b), {"strategy": strategy, "seed": seed, "fingerprint": fingerprint,
                                         "train_rows": len(a), "validation_rows": len(b)}


def write_submission(task, test, predictions, path):
    values = np.asarray(predictions).reshape(-1)
    if len(values) != len(test) or pd.isna(values).any():
        raise ValueError("Некорректное число предсказаний или пропуски")
    if task.task_type == "regression" or task.metric in PROBABILITY_METRICS:
        if not np.isfinite(values.astype(float)).all():
            raise ValueError("Нечисловые/бесконечные предсказания")
        if task.metric in PROBABILITY_METRICS and ((values.astype(float) < 0).any() or (values.astype(float) > 1).any()):
            raise ValueError("Вероятности должны быть в диапазоне [0, 1]")
    elif not set(values).issubset(set(task.classes)):
        raise ValueError("Предсказан неизвестный класс")
    result = test[task.ids].copy()
    result[task.target] = values
    result = result[task.output_columns]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    result.to_csv(tmp, index=False, encoding="utf-8")
    # Round-trip verifies what will actually be consumed by the platform.
    restored = pd.read_csv(tmp, dtype={c: test[c].dtype for c in task.ids})
    if len(restored) != len(test) or restored.isna().any().any():
        raise ValueError("CSV не прошёл проверку после записи")
    for c in task.ids:
        if not restored[c].equals(test[c]):
            raise ValueError("Порядок ID изменился")
    tmp.replace(path)
