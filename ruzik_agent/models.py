"""Reliable model adapters; transforms always fit on training data only."""
import ast
import types
import joblib
import re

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
    for key in {'iterations', 'n_estimators', 'depth', 'num_leaves', 'min_samples_leaf', 'min_child_samples'}:
        if key in params and type(params[key]) is not int:
            raise ValueError(f'{key} должен быть целым числом')
    if 'max_depth' in params and params['max_depth'] is not None and type(params['max_depth']) is not int:
        raise ValueError('max_depth должен быть целым числом или None')
    if "max_depth" in params and params["max_depth"] is not None and not (params["max_depth"] == -1 or 2 <= params["max_depth"] <= 24):
        raise ValueError("max_depth должен быть None, -1 или 2..24")
    if 'class_weight' in params and params['class_weight'] not in (None, 'balanced'):
        raise ValueError('class_weight должен быть balanced или None')
    if 'auto_class_weights' in params and params['auto_class_weights'] not in (None, 'Balanced', 'SqrtBalanced'):
        raise ValueError('Неизвестный auto_class_weights')
    if 'colsample_bytree' in params and (type(params['colsample_bytree']) not in (int, float) or not 0 < params['colsample_bytree'] <= 1):
        raise ValueError('colsample_bytree должен быть в (0, 1]')
    if 'max_features' in params:
        value = params['max_features']
        if not (value is None or isinstance(value, str) and value in {'sqrt', 'log2'} or
                type(value) is int and 1 <= value <= 10000 or type(value) is float and 0 < value <= 1):
            raise ValueError('Недопустимый max_features')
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
        self.dates_ = [c for c in self.categories if re.search(r'date|timestamp|дата', c, re.I)
                       and pd.to_datetime(X[c], errors='coerce', utc=True).notna().mean() > .95]
        self.columns_ = self._transform(X.iloc[:min(5, len(X))]).columns.tolist()
        return self

    def _transform(self, X):
        frame = X.copy()
        for c in self.categories:
            if c in frame:
                frame[c] = frame[c].fillna("__MISSING__").astype(str)
        for c in self.numeric_:
            frame[c] = pd.to_numeric(frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        for c in self.dates_:
            values = pd.to_datetime(frame[c], errors='coerce', utc=True)
            frame[c] = values.map(lambda v: v.timestamp()/86400 if pd.notna(v) else np.nan)
            frame[c+'__month'] = values.dt.month
            frame[c+'__weekday'] = values.dt.dayofweek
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


def prepared_features(X, y, categories, mode, code, operations, context, seed):
    from .features import FeatureOperations
    features = Features(tuple(categories), mode, code)
    learned = FeatureOperations(operations, context, seed)
    frame = learned.fit_transform(features.fit_transform(X), y)
    return features, learned, frame


class PreparedModel:
    def __init__(self, candidate, context, seed, threads):
        from .schemas import normalize
        self.candidate = normalize(candidate)
        validate_candidate(self.candidate)
        self.context, self.seed, self.threads = context, seed, threads
        if context['task_type'] == 'classification' and (self.candidate['target_transform'] != 'none' or self.candidate['offset'] != 'none'):
            raise ValueError('Преобразования таргета и offset доступны только для регрессии')
        if self.candidate['target_transform'] == 'gamma' and self.candidate['family'] != 'lightgbm':
            raise ValueError('Gamma поддерживается только LightGBM')

    def fit(self, X, y, fixed_iterations=None):
        from .validation import inner_split
        self.decision_weights_, self.calibration_ = None, None
        self.best_iteration_ = fixed_iterations
        self.inner_strategy_ = None
        self.early_stopping_error_ = None
        family = self.candidate['family']
        if fixed_iterations is None and family in {'catboost', 'lightgbm'} and len(X) >= 100:
            try:
                a, b = inner_split(X, y, self.context, self.seed+17)
                self.inner_strategy_ = self.context.get('time_column') or self.context.get('group_column') or 'group_or_stratified'
                self._fit_base(X.iloc[a], y.iloc[a], evaluation=(X.iloc[b], y.iloc[b]))
                self.best_iteration_ = int(self.model.get_best_iteration()+1 if family == 'catboost' else self.model.best_iteration_)
            except ValueError as error:
                # Small/rare-class tasks may not permit a valid inner split.
                self.early_stopping_error_ = str(error)
                self.best_iteration_ = None
        if (self.candidate['decision'] == 'macro_calibrated' and self.context['task_type'] == 'classification'
                and len(X) >= 100 and pd.Series(y).value_counts().min() >= 4):
            a, b = inner_split(X, y, self.context, self.seed+29, .2)
            self._fit_base(X.iloc[a], y.iloc[a])
            probabilities = self.predict_proba(X.iloc[b])
            classes = np.asarray(self.model.classes_)
            truth = y.iloc[b]
            weights = np.ones(len(classes))
            best = f1_score(truth, classes[np.argmax(probabilities, axis=1)], average='macro', zero_division=0)
            initial = best
            for _ in range(2):
                for j in range(len(classes)):
                    winner = weights[j]
                    for multiplier in [.5, .75, 1., 1.5, 2., 3.]:
                        candidate_weights = weights.copy()
                        candidate_weights[j] = multiplier
                        score = f1_score(truth, classes[np.argmax(probabilities*candidate_weights, axis=1)], average='macro', zero_division=0)
                        if score > best+1e-6:
                            best, winner = score, multiplier
                    weights[j] = winner
            self.decision_weights_ = weights
            self.calibration_ = {'rows': len(b), 'initial_macro_f1': float(initial), 'tuned_macro_f1': float(best),
                                 'weights': {str(c): float(w) for c, w in zip(classes, weights)}}
        self._fit_base(X, y)
        return self

    def _prepare(self, frame, fit=False):
        frame = frame.copy()
        if fit:
            self.cat_columns_ = frame.select_dtypes(exclude='number').columns.tolist()
            self.cat_levels_ = {c: sorted(frame[c].fillna('__MISSING__').astype(str).unique()) for c in self.cat_columns_}
        for c in self.cat_columns_:
            values = frame[c].fillna('__MISSING__').astype(str)
            frame[c] = pd.Categorical(values, categories=self.cat_levels_[c]) if self.candidate['family'] == 'lightgbm' else values
        return frame

    def _response(self, y, frame):
        values = np.asarray(y, dtype=float)
        if self.candidate['offset'] == 'lag':
            values = values - frame[self.lag_column_].fillna(self.offset_fallback_).to_numpy()
        transform = self.candidate['target_transform']
        if transform == 'log1p':
            if np.any(values < 0):
                raise ValueError('log1p требует неотрицательный таргет')
            values = np.log1p(values)
        elif transform == 'sqrt':
            if np.any(values < 0):
                raise ValueError('sqrt требует неотрицательный таргет')
            values = np.sqrt(values)
        elif transform == 'gamma' and np.any(values <= 0):
            raise ValueError('Gamma требует строго положительный таргет')
        return values

    def _fit_base(self, X, y, evaluation=None):
        context = {k: v for k, v in self.context.items() if k != 'cache_dir'}
        builder = joblib.Memory(self.context.get('cache_dir'), verbose=0).cache(prepared_features)
        # Cache hashes include X, y, schema, code, seed and fold training data.
        # Nothing fitted on another fold can be reused by accident.
        self.features, self.operations, frame = builder(X, y, self.context['categories'],
            self.candidate['features'], self.candidate['feature_code'], self.candidate['operations'], context, self.seed)
        self.columns_ = frame.columns.tolist()
        classification = self.context['task_type'] == 'classification'
        if self.candidate['offset'] == 'lag':
            columns = [f'op_{i}_target_lag' for i, op in enumerate(self.candidate['operations']) if op['op'] == 'target_lag']
            if not columns:
                raise ValueError('offset=lag требует target_lag')
            if self.candidate['target_transform'] != 'none':
                raise ValueError('lag-offset проверяется отдельно от преобразования таргета')
            self.lag_column_ = columns[0]
            # Constant fallback used only where history is absent.
            self.offset_fallback_ = 0.
        target = y if classification else self._response(y, frame)
        frame = self._prepare(frame, fit=True)
        categorical = self.cat_columns_
        numeric = [c for c in frame if c not in categorical]
        family = self.candidate['family']
        params = self.candidate['params'].copy()
        if not classification:
            params.pop('class_weight', None)
            params.pop('auto_class_weights', None)
        fit_args = {}
        self.native_ = family in {'catboost', 'lightgbm'}
        if family == 'catboost':
            from catboost import CatBoostClassifier, CatBoostRegressor
            defaults = dict(iterations=1800, depth=6, learning_rate=.05, l2_leaf_reg=5)
            defaults.update(params)
            if self.context.get('metric') == 'mae' and not classification:
                defaults['loss_function'] = 'MAE'
            if self.best_iteration_:
                defaults['iterations'] = max(1, self.best_iteration_)
            if self.candidate['target_transform'] == 'gamma':
                raise ValueError('Gamma поддерживается только LightGBM')
            self.model = (CatBoostClassifier if classification else CatBoostRegressor)(
                **defaults, random_seed=self.seed, thread_count=self.threads,
                verbose=False, allow_writing_files=False, cat_features=categorical)
        elif family == 'lightgbm':
            from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
            defaults = dict(n_estimators=2400, learning_rate=.04, num_leaves=31, reg_lambda=2, verbosity=-1)
            defaults.update(params)
            if self.context.get('metric') == 'mae' and not classification:
                defaults['objective'] = 'regression_l1'
            if self.best_iteration_:
                defaults['n_estimators'] = max(1, self.best_iteration_)
            if self.candidate['target_transform'] == 'gamma':
                defaults['objective'] = 'gamma'
            self.model = (LGBMClassifier if classification else LGBMRegressor)(**defaults, random_state=self.seed, n_jobs=self.threads)
            if evaluation:
                fit_args['callbacks'] = [early_stopping(self.candidate['early_stopping_rounds'], verbose=False)]
        else:
            numeric_pipe = Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                                     ('scale', StandardScaler() if family == 'linear' else 'passthrough')])
            encoder = (OneHotEncoder(handle_unknown='ignore', min_frequency=3, max_categories=128) if family == 'linear'
                       else OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
            prep = ColumnTransformer([('numeric', numeric_pipe, numeric), ('categorical', encoder, categorical)])
            if family == 'extra_trees':
                defaults = dict(n_estimators=220, min_samples_leaf=2, max_features=.9)
                defaults.update(params)
                estimator = (ExtraTreesClassifier if classification else ExtraTreesRegressor)(**defaults, random_state=self.seed, n_jobs=self.threads)
            elif classification:
                params.pop('alpha', None)
                estimator = LogisticRegression(**params, max_iter=1000, random_state=self.seed)
            else:
                params.pop('C', None)
                estimator = Ridge(**params, solver='lsqr')
            self.model = Pipeline([('preprocessing', prep), ('estimator', estimator)])
        if evaluation:
            ex, ey = evaluation
            ef = self.operations.transform(self.features.transform(ex))
            et = ey if classification else self._response(ey, ef)
            fit_args['eval_set'] = [(self._prepare(ef), et)]
            if family == 'catboost':
                fit_args.update(early_stopping_rounds=self.candidate['early_stopping_rounds'], use_best_model=True)
        self.model.fit(frame, target, **fit_args)
        if family == 'extra_trees':
            self.model[-1].set_params(n_jobs=1)
        if classification:
            self.classes_ = self.model.classes_
        return self

    def _frame(self, X):
        return self.operations.transform(self.features.transform(X))

    def predict(self, X):
        frame = self._frame(X)
        prepared = self._prepare(frame)
        if self.decision_weights_ is not None:
            return self.classes_[np.argmax(self.model.predict_proba(prepared)*self.decision_weights_, axis=1)]
        prediction = np.asarray(self.model.predict(prepared)).reshape(-1)
        if self.context['task_type'] == 'regression':
            if self.candidate['target_transform'] == 'log1p':
                prediction = np.expm1(np.clip(prediction, -30, 30))
            elif self.candidate['target_transform'] == 'sqrt':
                prediction = np.maximum(prediction, 0)**2
            if self.candidate['offset'] == 'lag':
                prediction += frame[self.lag_column_].fillna(self.offset_fallback_).to_numpy()
        return prediction

    def predict_proba(self, X):
        return self.model.predict_proba(self._prepare(self._frame(X)))

    def importance(self):
        model = self.model if self.native_ else self.model[-1]
        values = getattr(model, 'feature_importances_', None)
        names = self.columns_ if self.native_ else [n.split('__', 1)[-1] for n in self.model[0].get_feature_names_out()]
        if values is None or len(values) != len(names):
            return {}
        return dict(sorted(zip(names, map(float, values)), key=lambda z: -z[1])[:20])
