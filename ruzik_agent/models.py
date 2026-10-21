"""Reliable model adapters; transforms always fit on training data only."""
import ast
import types

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, OneHotEncoder
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

FAMILIES = {"catboost", "lightgbm", "extra_trees", "linear"}
ALLOWED_PARAMS = {
    "catboost": {"iterations", "depth", "learning_rate", "l2_leaf_reg", "random_strength", "auto_class_weights"},
    "lightgbm": {"n_estimators", "num_leaves", "learning_rate", "max_depth", "min_child_samples", "reg_lambda", "class_weight", "colsample_bytree"},
    "extra_trees": {"n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight"},
    "linear": {"C", "alpha", "class_weight"},
}


def check_feature_code(code):
    if not code:
        return
    if len(code) > 10000:
        raise ValueError("Код признаков превышает 10 000 символов")
    tree = ast.parse(code)
    allowed_imports = {"numpy", "pandas", "math"}
    banned = {"open", "exec", "eval", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars", "input", "__import__", "breakpoint"}
    banned_attrs = {"read_csv", "read_pickle", "read_parquet", "read_json", "read_sql", "to_csv", "to_pickle", "to_json", "to_parquet", "load", "save", "savez", "fromfile", "tofile", "memmap", "ctypes", "system", "popen"}
    safe_conversions = {"to_numpy", "to_numeric", "to_datetime", "to_timedelta", "to_frame", "to_period", "to_timestamp"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name.split('.')[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or '').split('.')[0]]
            if any(m not in allowed_imports for m in modules):
                raise ValueError("Для признаков доступны только numpy, pandas, math")
        if isinstance(node, ast.Name) and (node.id in banned or node.id.startswith("__")):
            raise ValueError(f"Недопустимое имя: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in banned_attrs or
                (node.attr.startswith(("read_", "to_")) and node.attr not in safe_conversions)):
            raise ValueError(f"Недопустимый атрибут: {node.attr}")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "transform" for n in tree.body):
        raise ValueError("Код должен определять transform(X), возвращающую DataFrame")


def validate_candidate(candidate):
    if not isinstance(candidate, dict) or candidate.get("family") not in FAMILIES:
        raise ValueError("Неизвестное семейство модели")
    params = candidate.get("params", {})
    if not isinstance(params, dict) or set(params) - ALLOWED_PARAMS[candidate["family"]]:
        raise ValueError("Неизвестные параметры модели")
    limits = {"iterations": (20, 3000), "n_estimators": (20, 2500), "depth": (2, 10),
              "num_leaves": (4, 255), "learning_rate": (.005, .5), "min_samples_leaf": (1, 500),
              "min_child_samples": (2, 1000), "l2_leaf_reg": (.01, 1000),
              "reg_lambda": (0, 1000), "random_strength": (0, 100), "C": (.0001, 1000), "alpha": (.0001, 10000)}
    for key, (lo, hi) in limits.items():
        if key in params and (isinstance(params[key], bool) or not isinstance(params[key], (int, float)) or not lo <= params[key] <= hi):
            raise ValueError(f"{key} вне диапазона [{lo}, {hi}]")
    if "max_depth" in params and params["max_depth"] is not None and not (params["max_depth"] == -1 or 2 <= params["max_depth"] <= 24):
        raise ValueError("max_depth должен быть None, -1 или 2..24")
    if candidate.get("features", "raw") not in {"raw", "numeric", "generated"}:
        raise ValueError("Неизвестный режим признаков")
    if candidate.get("decision", "default") not in {"default", "macro_calibrated"}:
        raise ValueError("Неизвестное правило принятия решения")
    if candidate.get("features") == "generated" and not candidate.get("feature_code"):
        raise ValueError("Нет кода генерации признаков")
    check_feature_code(candidate.get("feature_code", ""))


class Features(BaseEstimator, TransformerMixin):
    def __init__(self, categories=(), mode="raw", code=""):
        self.categories = categories
        self.mode = mode
        self.code = code

    def fit(self, X, y=None):
        self.numeric_ = [c for c in X if c not in self.categories]
        self.columns_ = self._transform(X.iloc[:min(5, len(X))]).columns.tolist()
        return self

    def _transform(self, X):
        frame = X.copy()
        for c in self.categories:
            if c in frame:
                frame[c] = frame[c].fillna("__MISSING__").astype(str)
        for c in self.numeric_:
            frame[c] = pd.to_numeric(frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if self.mode == "numeric":
            for c in self.numeric_:
                frame[f"{c}__missing"] = frame[c].isna().astype("int8")
                frame[f"{c}__signed_log"] = np.sign(frame[c]) * np.log1p(frame[c].abs())
        if self.code:
            check_feature_code(self.code)
            module = types.ModuleType("generated_features")
            exec(compile(self.code, "<generated_features>", "exec"), module.__dict__)
            frame = module.transform(frame)
            if not isinstance(frame, pd.DataFrame) or not frame.index.equals(X.index) or len(frame) != len(X):
                raise ValueError("transform должна сохранять индекс и число строк")
            if frame.columns.duplicated().any() or len(frame.columns) > max(300, 4*len(X.columns)):
                raise ValueError("Слишком много признаков или повторяющиеся имена")
        for c in frame.select_dtypes(include="number"):
            frame[c] = frame[c].replace([np.inf, -np.inf], np.nan)
        return frame

    def transform(self, X):
        frame = self._transform(X)
        if frame.columns.tolist() != self.columns_:
            raise ValueError("Схема generated-признаков зависит от выборки")
        return frame


class PreparedModel:
    def __init__(self, candidate, context, seed, threads):
        validate_candidate(candidate)
        self.candidate, self.context = candidate, context
        self.seed, self.threads = seed, threads
        self.features = Features(tuple(context["categories"]), candidate.get("features", "raw"), candidate.get("feature_code", ""))

    def fit(self, X, y):
        self.decision_weights_ = None
        self.calibration_ = None
        if (self.candidate.get("decision") == "macro_calibrated"
                and self.context["task_type"] == "classification"
                and len(X) >= 100 and pd.Series(y).value_counts().min() >= 4):
            # Thresholds use an INNER calibration split, never the scored holdout.
            a, b = train_test_split(np.arange(len(X)), test_size=.2, stratify=y, random_state=self.seed+17)
            self._fit_base(X.iloc[a], y.iloc[a])
            probabilities = self.model.predict_proba(self.features.transform(X.iloc[b]))
            classes = np.asarray(self.model.classes_)
            truth = y.iloc[b]
            weights = np.ones(len(classes))
            best = f1_score(truth, classes[np.argmax(probabilities, axis=1)], average="macro", zero_division=0)
            initial = best
            for _ in range(2):
                for j in range(len(classes)):
                    winner = weights[j]
                    for multiplier in [.5, .75, 1., 1.5, 2., 3.]:
                        candidate_weights = weights.copy()
                        candidate_weights[j] = multiplier
                        score = f1_score(truth, classes[np.argmax(probabilities*candidate_weights, axis=1)], average="macro", zero_division=0)
                        if score > best + 1e-6:
                            best, winner = score, multiplier
                    weights[j] = winner
            self.decision_weights_ = weights
            self.calibration_ = {"rows": len(b), "initial_macro_f1": float(initial), "tuned_macro_f1": float(best),
                                 "weights": {str(c): float(w) for c,w in zip(classes, weights)}}
        self._fit_base(X, y)
        return self

    def _fit_base(self, X, y):
        X = self.features.fit_transform(X)
        categorical = X.select_dtypes(exclude="number").columns.tolist()
        numeric = [c for c in X if c not in categorical]
        family = self.candidate["family"]
        params = self.candidate.get("params", {}).copy()
        classification = self.context["task_type"] == "classification"
        if not classification:
            params.pop("class_weight", None)
            params.pop("auto_class_weights", None)
        if family == "catboost":
            from catboost import CatBoostClassifier, CatBoostRegressor
            defaults = dict(iterations=450, depth=6, learning_rate=.06, l2_leaf_reg=5)
            defaults.update(params)
            self.model = (CatBoostClassifier if classification else CatBoostRegressor)(
                **defaults, random_seed=self.seed, thread_count=self.threads,
                verbose=False, allow_writing_files=False, cat_features=categorical)
        else:
            numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                     ("scale", StandardScaler() if family == "linear" else "passthrough")])
            if family == "linear":
                cat_encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=3, max_categories=128)
            else:
                cat_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            prep = ColumnTransformer([("numeric", numeric_pipe, numeric), ("categorical", cat_encoder, categorical)])
            if family == "lightgbm":
                from lightgbm import LGBMClassifier, LGBMRegressor
                defaults = dict(n_estimators=550, learning_rate=.05, num_leaves=31, reg_lambda=2, verbosity=-1)
                defaults.update(params)
                estimator = (LGBMClassifier if classification else LGBMRegressor)(**defaults, random_state=self.seed, n_jobs=self.threads)
            elif family == "extra_trees":
                defaults = dict(n_estimators=220, min_samples_leaf=2, max_features=.9)
                defaults.update(params)
                estimator = (ExtraTreesClassifier if classification else ExtraTreesRegressor)(**defaults, random_state=self.seed, n_jobs=self.threads)
            else:
                if classification:
                    params.pop("alpha", None)
                    estimator = LogisticRegression(**params, max_iter=1000, random_state=self.seed)
                else:
                    params.pop("C", None)
                    estimator = Ridge(**params, solver="lsqr")
            self.model = Pipeline([("preprocessing", prep), ("estimator", estimator)])
        self.model.fit(X, y)
        if family == "extra_trees":
            # Parallel tree-probability accumulation can change an exact class
            # tie by a few ULPs. Keep training parallel, prediction deterministic.
            self.model[-1].set_params(n_jobs=1)
        if classification:
            self.classes_ = self.model.classes_
        return self

    def predict(self, X):
        if self.candidate["family"] == "extra_trees":
            self.model[-1].set_params(n_jobs=1)
        transformed = self.features.transform(X)
        if self.decision_weights_ is not None:
            return self.classes_[np.argmax(self.model.predict_proba(transformed)*self.decision_weights_, axis=1)]
        return np.asarray(self.model.predict(transformed)).reshape(-1)

    def predict_proba(self, X):
        if self.candidate["family"] == "extra_trees":
            self.model[-1].set_params(n_jobs=1)
        return self.model.predict_proba(self.features.transform(X))

    def importance(self):
        native = self.candidate["family"] == "catboost"
        model = self.model if native else self.model[-1]
        values = getattr(model, "feature_importances_", None)
        if values is None:
            return {}
        names = self.features.columns_ if native else [n.split("__", 1)[-1] for n in self.model[0].get_feature_names_out()]
        if len(values) != len(names):
            return {}
        return dict(sorted(zip(names, map(float, values)), key=lambda z: -z[1])[:20])
