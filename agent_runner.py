"""Главный цикл агента: понять задачу -> бейзлайн -> [диагностика -> гипотезы -> эксперименты] -> финальная модель."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import traceback
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FuturesTimeout
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from agent_diagnostics import diagnose, _segments_regression
from agent_features import FIT_DEPENDENT_OPS, apply_ops, apply_target_ops, find_entity_keys, split_target_ops
from agent_llm import LLM, LLMError
from agent_metrics import better, score
from agent_models import Model
from agent_researcher import LLMResearcher, OfflineResearcher, normalize_spec
from agent_task import _expand_text, discover, profile
from agent_validation import adversarial_check, choose_split, stopping_split


class Agent:
    def __init__(self, task_path, time_budget: float = 600, seed: int = 42, n_jobs: int | None = None,
                 offline: bool = False, run_dir: str | None = None, experiments_per_round: int = 2, n_folds: int = 2, started_at: float | None = None):
        self.t0 = time.monotonic() if started_at is None else started_at
        self.task_path = Path(task_path).resolve()
        self.time_budget = float(time_budget)
        self.seed = seed
        self.n_jobs = n_jobs or min(8, os.cpu_count() or 4)
        self.offline = offline
        self.per_round = experiments_per_round
        self.n_folds = n_folds
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = Path(run_dir) if run_dir else self.task_path.parent / "agent_runs" / stamp
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.run_dir = Path(tempfile.mkdtemp(prefix="agent_run_"))
        self.history: list[dict] = []
        self.errors: list[str] = []
        self.best: dict | None = None
        self.seen_specs: set[str] = set()
        self.seen_inputs: dict[str, str] = {}  # отпечаток фактических входов -> exp_id
        self._columns_by_spec: dict[str, list[str]] = {}
        self._dropped_constant: list[str] = []
        self._pending_drops: list[str] = []
        self.llm_seconds: list[float] = []
        self.fold_preds: dict[str, list] = {}  # exp_id -> предсказания на валидации каждого фолда (для ансамбля)
        self.fold_prediction_limit = 128 * 1024**2
        self.submission_path = self.task_path.parent / "submission.csv"
        self._saved_milestones: set[int] = set()
        self._published_leader = None
        self._full_checkpoint = None
        self._refit_durations: dict[str, float] = {}
        self._next_checkpoint = 0.0

    # ---------- служебное ----------
    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    @property
    def remaining(self) -> float:
        return self.time_budget - self.elapsed

    def log(self, message: str) -> None:
        line = f"[{self.elapsed:7.1f}s] {message}"
        print(line, file=sys.stderr, flush=True)
        with open(self.run_dir / "agent.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def journal(self, record: dict) -> None:
        with open(self.run_dir / "experiments.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"elapsed_seconds": round(self.elapsed, 2), **record},
                               ensure_ascii=False, default=str) + "\n")

    # ---------- подготовка ----------
    def _prior_predictions(self, y, size):
        if self.task.task_type == "regression":
            numeric = pd.to_numeric(y, errors="coerce")
            if self.task.metric == "mae":
                constant = numeric.median()
            elif self.task.metric == "rmsle" and (numeric >= 0).all():
                constant = np.expm1(np.log1p(numeric).mean())
            else:
                constant = numeric.mean()
            return np.full(size, float(constant))
        shares = y.astype(str).value_counts(normalize=True)
        return np.tile([shares.get(str(c), 0.0) for c in self.task.classes], (size, 1))

    def _write_prior(self) -> bool:
        self.y = self.train[self.task.target].reset_index(drop=True)
        try:
            self.write_submission(self._prior_predictions(self.y, len(self.test)),
                                  note="prior (запасной, до моделей)")
            return True
        except Exception as exc:
            self.log(f"Запасной submission не записан: {exc}")
            return False

    def _score_prior(self):
        values = []
        for fit, valid in self.split["folds"]:
            try:
                value = score(self.task, self.y.iloc[valid], self._prior_predictions(self.y.iloc[fit], len(valid)))
                values.append(float(value) if np.isfinite(value) else None)
            except ValueError:
                values.append(None)
        finite = [x for x in values if x is not None]
        return {"metric": self.task.metric, "fold_scores": values,
                "mean": float(np.mean(finite)) if finite else None}

    def setup(self) -> None:
        saved = False

        def checkpoint(task, train, test):
            nonlocal saved
            self.task, self.train, self.test = task, train, test
            saved = self._write_prior()

        self.task, self.train, self.test = discover(self.task_path, on_base=checkpoint, expand_text=False)
        t = self.task
        if t.db_schema:
            self.log(f"Источник PostgreSQL: обнаружено таблиц {len(t.db_schema)}")
        self.log(f"Задача: {t.task_type}, target={t.target}, метрика={t.metric} "
                 f"({'max' if t.maximize else 'min'}), признаков={len(t.feature_cols)}, категориальных={len(t.cat_cols)}")
        if not saved:
            self._write_prior()
        cleaning = getattr(t, "cleaning", {})
        if cleaning.get("dropped_empty") or cleaning.get("renamed"):
            self.log(f"Колонки: удалены пустые {cleaning['dropped_empty']}, переименованы {cleaning['renamed']}")
        self.profile = profile(t, self.train, self.test)
        if cleaning.get("values") or cleaning.get("dropped_labels"):
            self.profile["cleaning"] = cleaning
            self.journal({"event": "data_cleaning", **cleaning})
        self.split = choose_split(t, self.train, self.test, seed=self.seed, n_folds=self.n_folds)
        if t.db_joins:
            for join in t.db_joins:
                columns = [c for c in join.get("feature_columns", []) if c in t.feature_cols]
                join["feature_columns"] = columns
                if columns:
                    usable = self.train[columns].notna().any(axis=1)
                    join["usable_coverage_by_fold"] = [
                        {"fit": round(float(usable.iloc[fit].mean()), 4),
                         "valid": round(float(usable.iloc[valid].mean()), 4)}
                        for fit, valid in self.split["folds"]
                    ]
                self.journal({"event": "database_join", **join})
            self.profile["database_joins"] = t.db_joins
        self.log(f"Валидация: {self.split['note']}")
        self.y = self.train[t.target].reset_index(drop=True)
        self.all_X = pd.concat([self.train[t.feature_cols], self.test[t.feature_cols]], ignore_index=True)
        self.n_train = len(self.train)
        col = self.split["column"]
        self.time_values = (pd.to_numeric(self.all_X[col], errors="coerce").to_numpy() if col else None)
        self.prior_validation = self._score_prior()
        self.log(f"Константный прогноз на тех же фолдах: {self.prior_validation}")
        self.journal({"event": "prior_validation", **self.prior_validation})
        group_column = self.split.get("group_column")
        groups = self.train[group_column].to_numpy() if group_column else None
        self.stopping_rows = [
            stopping_split(self.y.iloc[fit], times=self.time_values[fit] if col else None,
                           groups=groups[fit] if group_column else None, seed=self.seed,
                           classification=t.task_type == "classification")
            if col or group_column else None
            for fit, _ in self.split["folds"]
        ]
        self._text_cache = {}
        self._text_cache_bytes = 0
        try:
            exclude = [self.split["column"]] if self.split["column"] else []
            self.shift = adversarial_check(t, self.train, self.test, seed=self.seed, n_jobs=self.n_jobs, exclude=exclude)
            if self.split["column"]:
                self.shift["note"] = f"'{self.split['column']}' исключён: test целиком в другом периоде по нему"
            self.log(f"Сдвиг train/test: AUC={self.shift.get('auc')} — {self.shift.get('verdict')}; "
                     f"топ: {[d['feature'] for d in self.shift.get('top_shifted_features', [])[:5]]}")
        except Exception as exc:  # диагностика не должна ронять агента
            self.shift = {"error": str(exc)[:300]}
        try:
            exclude = [self.split["column"]] if self.split["column"] else []
            self.entity_keys, self.te_candidates = find_entity_keys(self.train, self.test, t.feature_cols, t.target,
                                                                    t.task_type, exclude=exclude)
            for k in self.entity_keys:
                self.log(f"Найдена повторяющаяся комбинация {k['cols']}: {k['test_rows_with_known_key']:.0%} строк test встречаются в train, "
                         f"однородность таргета внутри ключа {k['target_purity_within_key']}")
        except Exception as exc:
            self.entity_keys, self.te_candidates = [], []
            self.log(f"Поиск ключа сущности не удался: {exc}")
        self.profile["entity_keys"] = self.entity_keys
        # Лимит токенов — от бюджета времени: фиксированные 400 тыс. кончились на 94-й минуте 3-часового запуска.
        tokens = int(os.getenv("AGENT_MAX_TOKENS") or max(400_000, 250_000 * self.time_budget / 3600))
        llm = LLM(max_total_tokens=tokens)
        if not self.offline and llm.available:
            self.researcher = LLMResearcher(llm, self.log, self.run_dir)
            self.llm = llm
            self.log(f"Исследователь: LLM {llm.model}")
        else:
            self.llm = None
            self.researcher = OfflineResearcher(t, self.profile)
            self.log("Исследователь: offline-плейбук (LLM не задана или --offline)")
        self.fallback = self.researcher if self.llm is None else OfflineResearcher(t, self.profile)
        (self.run_dir / "context.json").write_text(json.dumps(
            {"task": t.summary(), "validation": {k: v for k, v in self.split.items() if not k.endswith("_idx")},
             "shift": self.shift, "prior_validation": self.prior_validation, "profile": self.profile}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # ---------- эксперимент ----------
    def _text_features(self, fit_rows):
        if not self.task.cat_cols:
            return self.all_X
        key = np.asarray(fit_rows, dtype=np.int64).tobytes()
        if key in self._text_cache:
            return self._text_cache[key]
        train, test = self.all_X.iloc[:self.n_train], self.all_X.iloc[self.n_train:]
        expanded, test_expanded = _expand_text(train, test, set(), fit_rows=fit_rows)
        result = self.all_X if expanded is train else pd.concat([expanded, test_expanded], ignore_index=True)
        size = int(result.memory_usage(index=True).sum()) if result is not self.all_X else 0
        if self._text_cache_bytes + size <= 32 * 1024 * 1024:
            self._text_cache[key] = result
            self._text_cache_bytes += size
        return result

    def _plain_features(self, spec, fit_rows=None):
        plain, target_ops = split_target_ops(spec.get("features"))
        # drop — в самом конце: иначе удалённый столбец может понадобиться ключу target_encode.
        drops = [op for op in plain if op.get("op") == "drop"]
        plain = [op for op in plain if op.get("op") != "drop"]
        raw_feats, cats = apply_ops(self.all_X, self.task.cat_cols, plain, fit_rows=fit_rows)
        text_feats = self._text_features(np.arange(self.n_train) if fit_rows is None else fit_rows)
        removed = self.all_X.columns.difference(text_feats.columns)
        generated = text_feats.columns.difference(self.all_X.columns, sort=False)
        if len(removed):
            generated = generated.difference(raw_feats.columns, sort=False)
            required_keys = {col for op in target_ops for col in op["cols"]}
            feats = pd.concat([raw_feats.drop(columns=[c for c in removed if c not in required_keys]),
                               text_feats[generated]], axis=1)
        else:
            feats = raw_feats
        dropped = {c for op in drops for c in op.get("cols", [])}
        dropped.update(out for out in generated if any(out.startswith(c + "__") for c in removed if c in dropped))
        self._pending_drops = sorted(dropped)
        # Константы (например missing_flags по столбцу без пропусков) модели ничего не дают, но делают опыт
        # «новым» на бумаге — убираем, чтобы отпечаток входов совпал с уже проверенным.
        keys = {c for op in target_ops for c in op.get("cols", [])}
        self._dropped_constant = [c for c in feats.columns if c not in keys and feats[c].nunique(dropna=False) <= 1]
        if self._dropped_constant:
            feats = feats.drop(columns=self._dropped_constant)
        cats = [c for c in cats if c not in self._pending_drops and c in feats.columns]
        return feats, cats, target_ops

    def _fingerprint(self, spec: dict, feats: pd.DataFrame, cats: list[str], target_ops: list[dict]) -> str:
        """Отпечаток фактических входов: содержимое столбцов (без имён) + модель/таргет/target-операции.
        Ловит повторы с разным текстом spec: другой порядок операций, явные дефолты, no-op признаки."""
        import hashlib

        digests = sorted(
            hashlib.md5(pd.util.hash_pandas_object(feats[c], index=False).to_numpy().tobytes()
                        + (b"C" if c in cats else b"N")).hexdigest()
            for c in feats.columns if c not in self._pending_drops)
        model = {k: v for k, v in spec.items() if k != "features"}
        fitted_ops = [op for op in spec.get("features", []) if op["op"] in FIT_DEPENDENT_OPS]
        payload = json.dumps({"m": model, "t": sorted(json.dumps(o, sort_keys=True) for o in target_ops),
                              "fit_ops": fitted_ops, "x": digests},
                             sort_keys=True, default=str)
        return hashlib.md5(payload.encode()).hexdigest()

    def _applied(self, spec: dict, base: dict | None, feats: pd.DataFrame) -> dict:
        """Что эксперимент РЕАЛЬНО меняет относительно базы — уходит в историю для LLM (гипотеза ≠ код)."""
        base = base or {}
        out = {}
        for k in ("family", "target_transform", "offset", "class_weight", "early_stopping_rounds"):
            if spec.get(k) != base.get(k) and (spec.get(k), base.get(k)) not in {("none", None), (None, "none")}:
                out[k] = f"{base.get(k)} -> {spec.get(k)}"
        p0 = base.get("params", {}) if base.get("family") == spec["family"] else {}
        params = {k: v for k, v in spec["params"].items() if p0.get(k) != v}
        params.update({k: "default" for k in p0 if k not in spec["params"]})
        if params:
            out["params"] = params
        f0 = {json.dumps(o, sort_keys=True) for o in base.get("features", [])}
        f1 = {json.dumps(o, sort_keys=True) for o in spec.get("features", [])}
        if f1 - f0:
            out["added_ops"] = [json.loads(s)["op"] + str(json.loads(s).get("cols", ""))[:60] for s in sorted(f1 - f0)]
        if f0 - f1:
            out["removed_ops"] = [json.loads(s)["op"] + str(json.loads(s).get("cols", ""))[:60] for s in sorted(f0 - f1)]
        base_cols = self._columns_by_spec.get(json.dumps(base, sort_keys=True)) if base else None
        final = [c for c in feats.columns if c not in self._pending_drops]  # drop выполняется последним
        if base_cols is not None:
            new = [c for c in final if c not in base_cols]
            gone = [c for c in base_cols if c not in final]
            out["columns"] = f"+{len(new)} {new[:6]} / -{len(gone)} {gone[:6]}"
        if self._dropped_constant:
            out["dropped_constant_columns"] = self._dropped_constant[:8]
        import re

        assigned = {c for op in spec.get("features", []) if op.get("op") == "custom"
                    for c in re.findall(r"df\[['\"]([^'\"]+)['\"]\]\s*=(?!=)", op.get("code", ""))}
        recreated = [c for c in self._pending_drops if c in assigned]
        if recreated:
            out["warning"] = (f"drop выполняется ПОСЛЕ остальных операций: столбцы {recreated[:6]} удалены, даже если "
                              "custom/другая операция создала их заново — переименуйте новые столбцы")
        return out or {"nothing": "фактически ничего не меняется"}

    def _with_target_ops(self, feats, target_ops, train_rows):
        """train_rows — строки train, чьи таргеты можно использовать (fit-часть фолда / весь train в финале)."""
        if target_ops:
            classes = self.task.classes if self.task.task_type == "classification" else None
            feats = apply_target_ops(feats, target_ops, self.y.to_numpy(), self.n_train, np.asarray(train_rows), classes,
                                     self.seed, time_values=self.time_values)
        drops = [c for c in getattr(self, "_pending_drops", []) if c in feats.columns]
        if drops:
            feats = feats.drop(columns=drops)
        return feats.iloc[:self.n_train].reset_index(drop=True), feats.iloc[self.n_train:].reset_index(drop=True)

    def _avg_experiment_seconds(self) -> float:
        times = [h["seconds"] for h in self.history if h["status"] == "ok"]
        return float(np.median(times)) if times else 60.0

    def _member_refit_seconds(self, record: dict) -> float:
        measured = self._refit_durations.get(record["id"])
        if measured is not None:
            return max(0.1, measured * 1.25)
        fit_rows = np.mean([len(fit) for fit, _ in self.split["folds"]])
        return max(0.1, record["seconds"] / len(self.split["folds"]) * self.n_train / max(fit_rows, 1) * 1.3)

    def _refit_estimate(self) -> float:
        if not self.best:
            return 30.0
        seeds = max(1, int(os.getenv("AGENT_FINAL_SEEDS", 3)))
        if self.time_budget < 1200:
            ratio = self.n_train / max(len(self.split["fit_idx"]), 1)
            leader = self.best["seconds"] / len(self.split["folds"]) * ratio * 1.3
            return leader + 15
        leader = self._member_refit_seconds(self.best)
        other_costs = [self._member_refit_seconds(record)
                       for record in self.history
                       if record["id"] in self.fold_preds and record["id"] != self.best["id"]]
        # First reserve one pass, then reserve additional seeds within the time allowance.
        allowance = max(leader, self.time_budget / 3)
        first_pass = leader + sum(sorted(other_costs, reverse=True)[:2])
        return min(first_pass + leader * (seeds - 1), allowance) + 15

    def run_experiment(self, hypothesis: str, raw_spec: dict, source: str, base_spec: dict | None = None) -> dict:
        """base_spec — от чего считать extends_best (по умолчанию текущая лучшая модель)."""
        exp_id = f"exp_{len(self.history) + 1:03d}"
        record = {"id": exp_id, "source": source, "hypothesis": hypothesis, "status": "error"}
        started = time.time()
        try:
            base = base_spec if base_spec is not None else (self.best["spec"] if self.best else None)
            spec = normalize_spec(raw_spec, self.task, base)
            if source == "llm" and any(op["op"] == "custom" for op in spec.get("features", [])):
                raise ValueError("LLM может предлагать только операции из каталога без исполнения Python")
            record["spec"] = spec
            key = json.dumps(spec, sort_keys=True)
            if key in self.seen_specs:
                raise ValueError("такая спецификация уже проверялась")
            self.seen_specs.add(key)
            folds = self.split["folds"]
            fit_dependent = bool(self.task.cat_cols) or any(op["op"] in FIT_DEPENDENT_OPS for op in spec.get("features", []))
            feats, cats, target_ops = self._plain_features(spec, folds[0][0] if fit_dependent else None)
            record["applied"] = self._applied(spec, base, feats)
            fingerprint = self._fingerprint(spec, feats, cats, target_ops)
            if fingerprint in self.seen_inputs:
                raise ValueError(f"такая спецификация уже проверялась по сути: фактические входы и параметры "
                                 f"совпадают с {self.seen_inputs[fingerprint]}")
            self.seen_inputs[fingerprint] = exp_id
            self._columns_by_spec[key] = [c for c in feats.columns if c not in self._pending_drops]
            limit = max(30.0, min(self.remaining - self._refit_estimate() - 10, max(90.0, 0.35 * self.time_budget)))
            fold_scores, iterations, first, preds = [], [], None, []
            # Use the same validation windows for both candidates. A pilot never enters
            # leader selection or ensembling, which require predictions on every fold.
            reference = self.best
            if target_ops and base is not None:
                reference = next((h for h in reversed(self.history)
                                  if h["status"] == "ok" and h["spec"] == base), reference)
            pilot = (len(folds) >= 5 and self.split["kind"] != "time" and reference is not None
                     and (target_ops or spec["family"] in {"catboost", "xgboost", "histgb", "extratrees"})
                     and len(reference["fold_scores"]) == len(folds))
            for i, (fit_idx, valid_idx) in enumerate(folds):
                if i and fit_dependent:
                    feats, cats, target_ops = self._plain_features(spec, fit_idx)
                X, X_test = self._with_target_ops(feats, target_ops, fit_idx)
                model = Model(spec, self.task, seed=self.seed, n_jobs=self.n_jobs)
                model.fit(X.iloc[fit_idx], self.y.iloc[fit_idx], cats, seconds=limit / len(folds), stopping_rows=self.stopping_rows[i])
                pred = model.predict(X.iloc[valid_idx])
                value = score(self.task, self.y.iloc[valid_idx], pred)
                if not np.isfinite(value):
                    raise ValueError("метрика не конечна")
                fold_scores.append(value)
                if pilot and i == 2:
                    direction = 1 if self.task.maximize else -1
                    gains = direction * (np.asarray(fold_scores) - np.asarray(reference["fold_scores"][:3]))
                    margin = max(1e-6, 0.003 * abs(float(reference["score"])))
                    if np.all(gains < -margin):
                        record.update(status="screened_out", pilot_fold_scores=fold_scores,
                                      pilot_reference=reference["id"],
                                      verdict="кандидат заметно хуже на всех трёх проверенных фолдах",
                                      seconds=round(time.time() - started, 1))
                        break
                preds.append(np.asarray(pred, dtype=np.float32))
                if model.best_iteration:
                    iterations.append(model.best_iteration)
                if i == 0:
                    first = (model, X, X_test, fit_idx, valid_idx, pred)
            if record["status"] != "screened_out":
                value = float(np.mean(fold_scores))
                previous = self.best["score"] if self.best else None
                if self.task.metric == "average_precision" and self.best:
                    gains = np.asarray(fold_scores) - np.asarray(self.best["fold_scores"])
                    record["paired_ap"] = {
                        "reference": self.best["id"],
                        "gains": gains.round(6).tolist(),
                        "wins": int((gains > 1e-6).sum()),
                        "losses": int((gains < -1e-6).sum()),
                    }
                improved = better(value, previous, self.task.maximize)
                noise = improved and previous is not None and not self._beats_noise(fold_scores, self.best["fold_scores"])
                if noise:
                    improved = False
                best_iteration = int(np.mean(iterations)) if iterations else None
                record.update(score=round(value, 6), fold_scores=[round(v, 6) for v in fold_scores],
                              best_iteration=best_iteration,
                              delta_vs_best=None if previous is None else round(value - previous, 6),
                              verdict="улучшение — новая лучшая модель" if improved else
                              ("лучше в среднем, но в пределах шума фолдов — не принято" if noise else "не лучше текущей лучшей"))
                record["seconds"] = round(time.time() - started, 1)
                if improved:
                    model, X, X_test, fit_idx, valid_idx, pred = first
                    diag = diagnose(self.task, model, X.iloc[fit_idx], self.y.iloc[fit_idx], X.iloc[valid_idx],
                                    self.y.iloc[valid_idx], pred, self.train.iloc[valid_idx][self.task.feature_cols])
                    diag["validation_windows"] = [
                        {"fold": i, "rows": len(indices), "score": fold_scores[i],
                         **({"mean_residual": float(np.mean(self.y.iloc[indices].to_numpy() - preds[i]))}
                            if self.task.task_type == "regression" else {})}
                        for i, (_, indices) in enumerate(folds)
                    ]
                    if self.task.task_type == "regression":
                        rows = np.concatenate([indices for _, indices in folds])
                        columns = list(dict.fromkeys(s["feature"] for s in diag["worst_segments"]))
                        diag["segments_across_folds"] = _segments_regression(
                            self.train.iloc[rows].reset_index(drop=True),
                            self.y.iloc[rows].to_numpy() - np.concatenate(preds), columns,
                        )
                    self.journal({"event": "leader_diagnostics", "experiment_id": exp_id,
                                  "detailed_diagnostic_fold": 0, "diagnostics": diag})
                    self.best = {"id": exp_id, "score": value, "fold_scores": fold_scores, "spec": spec,
                                 "seconds": record["seconds"], "best_iteration": best_iteration, "diagnostics": diag}
                    if self._full_checkpoint is None:
                        self.write_submission(model.predict(X_test), note=f"safety ({exp_id}, обучена на fit-части)")
                        self._published_leader = exp_id
                record["status"] = "ok"
                self.fold_preds[exp_id] = preds
                if os.getenv("AGENT_SAVE_PREDS"):
                    (self.run_dir / "fold_preds").mkdir(exist_ok=True)
                    np.savez_compressed(self.run_dir / "fold_preds" / f"{exp_id}.npz", *preds)
        except Exception as exc:
            if source == "llm":
                reason = str(exc)[:300]
                self.errors = [e for e in self.errors if e != reason][-11:] + [reason]
            record.pop("verdict", None)
            record["error"] = f"{type(exc).__name__}: {exc}"[:1500]
            record["seconds"] = round(time.time() - started, 1)
            if not isinstance(exc, (ValueError, KeyError)):
                record["traceback"] = traceback.format_exc()[-1500:]
        self.history.append(record)
        if exp_id in self.fold_preds:
            self._prune_fold_predictions()
        self.journal(record)
        self._refresh_full_checkpoint()
        self._snapshot_submission()
        mark = "★" if record.get("verdict", "").startswith("улучшение") else " "
        self.log(f"{mark} {exp_id} [{source}] {record['status']} "
                 f"{self.task.metric}={record.get('score')} {record.get('fold_scores', '')} ({record['seconds']}s) — {hypothesis[:140]}"
                 + (f" | ошибка: {record['error'][:200]}" if "error" in record else ""))
        return record

    # ---------- исследование ----------
    def _prune_fold_predictions(self) -> None:
        size = sum(array.nbytes for folds in self.fold_preds.values() for array in folds)
        if size <= self.fold_prediction_limit:
            return
        leader = self.best["id"] if self.best else None
        removable = [h for h in self.history if h["id"] in self.fold_preds and h["id"] != leader]
        removable.sort(key=lambda h: h["score"], reverse=not self.task.maximize)
        for record in removable:
            if size <= self.fold_prediction_limit:
                break
            size -= sum(array.nbytes for array in self.fold_preds.pop(record["id"]))

    def _refresh_full_checkpoint(self):
        if not self.best or self.best["id"] == self._full_checkpoint or self.elapsed < self._next_checkpoint:
            return
        ratio = self.n_train / max(len(self.split["fit_idx"]), 1)
        estimate = 2 + self.best["seconds"] * ratio / len(self.split["folds"])
        available = self.remaining - self._refit_estimate() - 8
        if available < 2 * estimate:
            return
        started = self.elapsed
        try:
            pred, _ = self._refit(self.best, seconds=min(2 * estimate, available), seed=self.seed)
            leader = self.best["id"]
            self.write_submission(pred, note=f"safety ({leader}, весь train)")
            self._full_checkpoint = self._published_leader = leader
            self._refit_durations[leader] = self.elapsed - started
            self.journal({"event": "full_train_checkpoint", "experiment_id": leader,
                          "training_rows": self.n_train, "seconds": round(self.elapsed - started, 2)})
        except Exception as exc:
            self.log(f"Промежуточное дообучение не удалось: {exc}")
        self._next_checkpoint = self.elapsed + max(30, min(300, self.time_budget / 12), 8 * (self.elapsed - started))

    def _snapshot_submission(self) -> None:
        if not self._published_leader:
            return
        reached = [t for t in (600, 1800, 3600, 5400)
                   if self.elapsed >= t and t not in self._saved_milestones]
        if not reached:
            return
        self._saved_milestones.update(reached)
        path = self.run_dir / "checkpoints" / f"{reached[-1]}s.csv"
        temp = path.with_suffix(".tmp")
        try:
            path.parent.mkdir(exist_ok=True)
            shutil.copyfile(self.submission_path, temp)
            os.replace(temp, path)
        except OSError as exc:
            self.log(f"Не удалось сохранить промежуточный прогноз: {exc}")
            return
        self.journal({"event": "prediction_checkpoint", "milestones_seconds": reached,
                      "experiment_id": self._published_leader, "path": str(path),
                      "prediction_type": "full_train" if self._full_checkpoint else "safety_fit_subset"})

    def _offline_tuning_on_plateau(self) -> bool:
        recent = []
        for record in reversed(self.history):
            is_tuning = record.get("hypothesis", "").startswith("тюнинг ")
            if not is_tuning and record.get("verdict", "").startswith("улучшение —"):
                break
            if is_tuning and record.get("status") == "ok":
                recent.append(record)
                if len(recent) >= 40:
                    break
        if len(recent) < 40 or self.best is None:
            return False
        gain = sum(abs(record.get("delta_vs_best") or 0) for record in recent
                   if record.get("verdict", "").startswith("улучшение —"))
        return gain < max(abs(self.best["score"]) * 0.001, 1e-9)

    def _state(self, max_experiments: int) -> dict:
        history = [{k: h.get(k) for k in ("id", "source", "hypothesis", "spec", "status", "score", "fold_scores", "delta_vs_best",
                                          "verdict", "seconds", "best_iteration", "error", "applied")} for h in self.history]
        best = None
        if self.best:
            best = {k: self.best[k] for k in ("id", "score", "fold_scores", "spec", "best_iteration", "diagnostics")}
        return {"task": self.task.summary(), "description": self.task.description, "profile": self.profile,
                "host_findings": self._findings(), "prior_validation": self.prior_validation,
                "validation": {"kind": self.split["kind"], "column": self.split["column"],
                               "note": self.split["note"], "folds": len(self.split["folds"]),
                               "fit_rows": len(self.split["fit_idx"]), "valid_rows": len(self.split["valid_idx"]),
                               "how_to_read": "score — среднее по фолдам; fold_scores показывают шум: разница между "
                                              "экспериментами меньше разброса фолдов может быть случайной"},
                "shift": self.shift, "history": history, "best": best, "errors": self.errors,
                "seen_specs": self.seen_specs, "allow_offline_tuning": not self._offline_tuning_on_plateau(),
                "tuning_plateau": self._offline_tuning_on_plateau(),
                "budget": {"remaining_seconds": round(self.remaining), "typical_experiment_seconds": round(self._avg_experiment_seconds()),
                           "max_experiments": max_experiments}}

    def _strong_phase(self, first: dict) -> None:
        """Фаза 1: сильные ходы (ключ сущности, лаг, log-таргет, веса классов, смена семейства).

        Проверяются цепочкой на быстрой модели (LightGBM), независимо от того, с какого семейства начат запуск:
        жадный цикл со старта CatBoost застревал — поверх CatBoost+TE лаг и log-таргет не принимались,
        хотя на LightGBM они давали −2.5 и −1.1 RMSE. Найденный набор признаков переносится на лучшее семейство.
        """
        fast = "lightgbm"
        chain = first if first.get("status") == "ok" and first["spec"]["family"] == fast else \
            self.run_experiment(f"быстрая модель для отбора признаков: {fast}", {"family": fast}, "host")
        if chain.get("status") != "ok":
            chain = first
        if chain.get("status") != "ok":
            return
        chain_spec, chain_score = chain["spec"], chain["score"]
        llm_ready = self.llm is not None and self.llm.available
        # Leave time for a first API-guided round even when the initial fits are costly.
        strong_until = self.elapsed + self.time_budget * 0.08 if llm_ready else float("inf")
        while self._can_start_experiment() and self.elapsed < strong_until:
            state = self._state(1)
            state["best"] = {**(state["best"] or {}), "spec": chain_spec}
            proposal = self.fallback.propose(state, strong_only=True)
            if not proposal["experiments"]:
                break
            exp = proposal["experiments"][0]
            record = self.run_experiment(exp["hypothesis"], exp["spec"], "host-strong", base_spec=chain_spec)
            if record.get("status") == "ok" and better(record["score"], chain_score, self.task.maximize):
                chain_spec, chain_score = record["spec"], record["score"]
        # Перенос: признаки цепочки — на семейство лучшей модели, если оно другое (и наоборот).
        if self.best and self._can_start_experiment():
            best_spec = self.best["spec"]
            for target in {best_spec["family"], first.get("spec", {}).get("family")} - {chain_spec["family"], None}:
                spec = {**chain_spec, "family": target, "params": best_spec["params"] if target == best_spec["family"] else {}}
                try:
                    if json.dumps(normalize_spec(spec, self.task, None), sort_keys=True) in self.seen_specs:
                        continue
                except ValueError:
                    continue
                self.run_experiment(f"перенос признаков быстрой цепочки на {target}", spec, "host-strong")

    def baseline_family(self) -> str:
        """Бейзлайн — LightGBM + early stopping: быстрый «движок» для отбора признаков.

        Проверено: сам по себе CatBoost-бейзлайн лучше (регрессия 46.2 vs 49.1 RMSE, бинарная 0.825 vs 0.820 AUC),
        но жадный цикл с него застревает: поверх CatBoost+TE лаг и log-таргет уже не дают прироста, опыты в
        2–4 раза медленнее, и за 600 с итог хуже (35.38 vs 34.05). CatBoost пробуется сильным ходом сразу после
        признаков. В мультиклассе CatBoost хуже и медленнее в 34 раза (0.560 vs 0.601, 888 с vs 26 с).
        """
        return os.getenv("AGENT_BASELINE", "lightgbm")

    def _beats_noise(self, new: list[float], old: list[float]) -> bool:
        """При ≥5 фолдах улучшение должно превышать разброс парных разностей."""
        if len(new) != len(old):
            return False
        if len(new) < 5:
            return True
        d = (np.asarray(new) - np.asarray(old)) * (1 if self.task.maximize else -1)
        sd = d.std(ddof=1)
        return d.mean() > 0 and (sd == 0 or d.mean() / (sd / np.sqrt(len(d))) > 1.0)

    def _playbook_move(self, reason: str) -> bool:
        proposal = self.fallback.propose(self._state(1))
        if proposal["experiments"] and self._can_start_experiment():
            exp = proposal["experiments"][0]
            self.run_experiment(exp["hypothesis"], exp["spec"], "offline")
            return True
        return False

    def _ask(self, researcher, state) -> dict:
        """Спрашиваем исследователя. Если это LLM — пока она думает, хост сам гоняет ходы плейбука/тюнинга:
        ответ LLM идёт десятки секунд–минуты, эксперимент — секунды, процессор не должен простаивать."""
        if researcher is self.fallback:
            return researcher.propose(state)
        started = time.time()
        # daemon-нить: если LLM не успеет к концу бюджета, она не задержит выход процесса
        future: Future = Future()

        def call():
            try:
                future.set_result(researcher.propose(state))
            except BaseException as exc:  # noqa: BLE001 — передаём в основной поток
                future.set_exception(exc)

        threading.Thread(target=call, daemon=True).start()
        busy = 0
        while (getattr(self.llm, "provider", None) != "ollama"
               and not future.done() and self._can_start_experiment()):
            if not self._playbook_move("пока LLM думает"):
                break
            busy += 1
        wait = max(1.0, self.remaining - self._refit_estimate() - 10)
        try:
            proposal = future.result(timeout=wait)
        except FuturesTimeout:
            raise LLMError(f"LLM не успела ответить до резерва времени ({wait:.0f}s)") from None
        self.llm_seconds.append(time.time() - started)
        if busy:
            self.log(f"Пока LLM думала ({time.time() - started:.0f}s), хост провёл {busy} эксп.")
        return proposal

    def _findings(self) -> list[str]:
        """Главные факты, которые хост нашёл сам, — коротко и на первом месте в промпте."""
        out = [self.split["note"]]
        for k in self.entity_keys:
            out.append(f"Кандидат в группирующий ключ {k['cols']}: {k['test_rows_with_known_key']:.0%} строк test имеют такой же ключ в train, "
                       f"таргет внутри ключа однороден (purity {k['target_purity_within_key']}). "
                       "Пользу кодирования или лагов нужно проверять на валидации.")
        if self.te_candidates:
            out.append("Кандидаты для target_encode (столбец: однородность таргета внутри значения, покрытие test): "
                       + ", ".join(f"{d['col']} ({d['purity']}, {d['test_coverage']:.0%})" for d in self.te_candidates))
        if self.shift.get("auc"):
            top = [d["feature"] for d in self.shift.get("top_shifted_features", [])[:5]]
            out.append(f"Adversarial AUC train vs test = {self.shift['auc']} ({self.shift.get('verdict')}); сильнее всего сдвинуты {top}.")
        if self.best:
            applied = [op.get("op") + str(op.get("cols", ""))[:60] for op in self.best["spec"].get("features", [])]
            out.append(f"В лучшей модели {self.best['id']} уже применено: family={self.best['spec']['family']}, "
                       f"features={applied}; extends_best=true сохраняет всё это.")
        return out

    def _can_start_experiment(self) -> bool:
        return self.remaining > self._refit_estimate() + self._avg_experiment_seconds() * 1.1 + 10

    def research(self) -> str:
        family = self.baseline_family()
        baseline = {"family": family}
        if self.task.metric == "mae" and family == "lightgbm":
            baseline["params"] = {"objective": "regression_l1", "metric": "l1"}
        if self.task.metric == "rmsle" and self.y.min() >= 0:
            baseline["target_transform"] = "log1p"
        first = self.run_experiment(f"бейзлайн: {family} с дефолтами и early stopping", baseline, "host")
        for other in ("catboost", "extratrees", "linear", "xgboost"):
            if first.get("status") == "ok" or not self._can_start_experiment():
                break
            if other != family:  # бейзлайн упал на этих данных — другое семейство может справиться
                first = self.run_experiment(f"бейзлайн {family} упал: пробуем {other}", {"family": other}, "host")
        self._strong_phase(first)
        llm_failures = 0
        rounds = 0
        while self._can_start_experiment():
            rounds += 1
            fit = int((self.remaining - self._refit_estimate()) // max(self._avg_experiment_seconds(), 1))
            per_round = self.per_round
            if self.llm is not None and self.llm_seconds:
                # Ответ LLM дорогой, эксперимент дешёвый — проверяем за раунд больше гипотез.
                per_round = int(np.clip(np.median(self.llm_seconds) / max(self._avg_experiment_seconds(), 1), self.per_round, 4))
            state = self._state(max(1, min(per_round, fit)))
            if self.researcher is not self.fallback and self.llm is not None and not self.llm.available:
                self.log("Лимит LLM исчерпан, дальнейшие гипотезы предлагает локальный плейбук")
                self.researcher = self.fallback
            researcher = self.researcher
            try:
                proposal = self._ask(researcher, state)
            except (LLMError, ValueError) as exc:
                llm_failures += 1
                self.errors.append(f"researcher: {exc}")
                self.journal({"event": "researcher_error", "round": rounds,
                              "researcher": researcher.name, "error": str(exc),
                              "fallback": self.fallback.name})
                self.log(f"Исследователь {researcher.name} не ответил ({exc}); раунд делает offline-плейбук")
                if llm_failures >= 3:
                    self.researcher = self.fallback
                proposal = self.fallback.propose(state)
                researcher = self.fallback
            self.journal({"round": rounds, "researcher": researcher.name, "analysis": proposal["analysis"],
                          "experiments": proposal["experiments"]})
            if proposal["analysis"]:
                self.log(f"Анализ ({researcher.name}): {proposal['analysis'][:400]}")
            if not proposal["experiments"] and researcher is not self.fallback:
                # LLM остановилась или ничего не предложила — время ещё есть, добираем плейбуком.
                self.log("LLM не предложила экспериментов; дальше работает offline-плейбук")
                if proposal["stop"]:
                    self.researcher = self.fallback
                proposal = self.fallback.propose(state)
                researcher = self.fallback
                self.journal({"event": "fallback_proposal", "round": rounds,
                              "researcher": researcher.name, "analysis": proposal["analysis"],
                              "experiments": proposal["experiments"]})
            if not proposal["experiments"] and self.researcher is not self.fallback:
                # Плейбук пуст, но LLM ещё в строю (сбой был разовым) — спрашиваем её снова в следующем раунде.
                continue
            if not proposal["experiments"]:
                if not state["allow_offline_tuning"]:
                    self.log("Плато тюнинга: за 40 попыток выигрыш меньше 0,1%, новые гипотезы исчерпаны")
                    return "offline_tuning_plateau"
                self.log("Идеи закончились — переходим к финальной модели")
                return "no_more_proposals"
            for exp in proposal["experiments"][:state["budget"]["max_experiments"]]:
                if not self._can_start_experiment():
                    break
                record = self.run_experiment(str(exp.get("hypothesis", ""))[:500], exp.get("spec") or {}, researcher.name)
                if "уже проверялась" in record.get("error", "") and researcher is not self.fallback:
                    self._playbook_move("повтор от LLM заменён ходом плейбука")
        return "time_reserved_for_refit"

    # ---------- финал ----------
    def _blend_scores(self, members: list[str], folds=None) -> list[float]:
        out = []
        for i, (_, valid_idx) in enumerate(self.split["folds"]):
            if folds is not None and i not in folds:
                continue
            pred = np.mean([self.fold_preds[m][i] for m in members], axis=0)
            out.append(score(self.task, self.y.iloc[valid_idx], pred))
        return out

    def _greedy(self, candidates: list[str], folds, max_steps: int, blend_scores=None) -> list[str]:
        """Жадный отбор с повторами (Caruana) по среднему скору на заданных фолдах."""
        maximize = self.task.maximize
        evaluate = blend_scores or self._blend_scores
        mean = lambda ms: float(np.mean(evaluate(ms, folds)))  # noqa: E731
        chosen = [(max if maximize else min)(candidates, key=lambda c: mean([c]))]
        current = mean(chosen)
        for _ in range(max_steps):
            value, cid = (max if maximize else min)((mean(chosen + [c]), c) for c in candidates)
            if not better(value, current, maximize):
                break
            chosen.append(cid)
            current = value
        return chosen

    @staticmethod
    def _consistent_gain(gains) -> bool:
        return (bool(gains) and np.mean(gains) > 0
                and 3 * np.count_nonzero(np.asarray(gains) > 0) >= 2 * len(gains))

    def select_ensemble(self, max_candidates: int = 10, max_steps: int = 15) -> list[str]:
        """Ансамбль принимается, если он честно обобщается: отбор на одном фолде, проверка на другом.

        Для каждого фолда A: жадный отбор только по A и лучшая одиночная модель по A; обе оцениваются на
        остальных фолдах. Если в среднем ансамбль выигрывает на НЕвиденных фолдах — берём ансамбль,
        отобранный по всем фолдам. Иначе выигрыш — подгонка под валидацию, берём одну модель.
        """
        maximize = self.task.maximize
        ok = [h for h in self.history if h["status"] == "ok" and h["id"] in self.fold_preds]
        n_folds = len(self.split["folds"])
        if len(ok) < 2 or n_folds < 2:
            return [self.best["id"]]

        def pool(fold=None):
            ranked = sorted(ok, key=lambda h: h["score"] if fold is None else h["fold_scores"][fold],
                            reverse=maximize)
            by_family = {}
            for record in ranked:
                by_family.setdefault(record["spec"]["family"], record["id"])
            return list(dict.fromkeys([h["id"] for h in ranked[:max_candidates]] + list(by_family.values())))

        candidates = pool()
        cache: dict[tuple[tuple[str, ...], int], float] = {}

        def evaluate(members, folds=None):
            indices = range(n_folds) if folds is None else folds
            scores = []
            members_key = tuple(members)
            for index in indices:
                key = (members_key, index)
                if key not in cache:
                    cache[key] = self._blend_scores(members, (index,))[0]
                scores.append(cache[key])
            return scores

        gains = []
        for a in range(n_folds):
            others = [i for i in range(n_folds) if i != a]
            training_pool = pool(a)
            members = self._greedy(training_pool, [a], max_steps, evaluate)
            single = self._greedy(training_pool, [a], 0, evaluate)
            blend_score = float(np.mean(evaluate(members, others)))
            single_score = float(np.mean(evaluate(single, others)))
            gains.append((blend_score - single_score) * (1 if maximize else -1))
        chosen = self._greedy(candidates, None, max_steps, evaluate)
        single = evaluate([self.best["id"]])
        blend = evaluate(chosen)
        if (len(set(chosen)) < 2 or not self._consistent_gain(gains)
                or not better(float(np.mean(blend)), float(np.mean(single)), maximize)):
            self.log(f"Ансамбль не обобщается: выигрыш на невиденных фолдах {[round(g, 5) for g in gains]} — берём одну модель")
            return [self.best["id"]]
        self.ensemble_scores = {"single": single, "ensemble": blend, "cross_fold_gains": gains}
        self.log(f"Ансамбль: {dict(pd.Series(chosen).value_counts())} — {self.task.metric} "
                 f"{np.mean(single):.5f} → {np.mean(blend):.5f} (по фолдам {[round(v, 5) for v in blend]}); "
                 f"выигрыш на невиденных фолдах {[round(g, 5) for g in gains]}")
        return chosen

    @staticmethod
    def _best_f1_threshold(truth_pos: np.ndarray, p: np.ndarray) -> tuple[float, float]:
        """Точный максимум бинарной F1 по всем порогам: (порог, F1)."""
        order = np.argsort(-p, kind="stable")
        tp = np.cumsum(truth_pos[order])
        ends = np.r_[np.flatnonzero(np.diff(p[order]) != 0), len(order) - 1]
        f1 = 2 * tp[ends] / np.maximum(1, truth_pos.sum() + ends + 1)
        k = int(np.argmax(f1))
        nxt = p[order[ends[k] + 1]] if ends[k] + 1 < len(order) else 0.0
        return float((p[order[ends[k]]] + nxt) / 2), float(f1[k])

    def _binary_threshold(self, members: list[str]) -> float | None:
        """Бинарная F1: порог вместо argmax (0.5), если он честно обобщается — выбор на одном фолде, проверка на других."""
        t = self.task
        if t.metric != "f1" or len(t.classes) != 2 or t.output_mode != "label" or len(self.split["folds"]) < 2:
            return None
        pos = str(t.classes[1])
        folds = []
        for i, (_, valid_idx) in enumerate(self.split["folds"]):
            p = np.mean([self.fold_preds[m][i] for m in members], axis=0)[:, 1].astype(float)
            folds.append((self.y.iloc[valid_idx].astype(str).to_numpy() == pos, p))

        def f1_at(truth, p, thr):
            pred = p >= thr
            denom = truth.sum() + pred.sum()
            return 2 * (truth & pred).sum() / denom if denom else 0.0

        gains, chosen = [], []
        for a, (truth_a, p_a) in enumerate(folds):
            thr, _ = self._best_f1_threshold(truth_a, p_a)
            chosen.append(thr)
            for b, (truth_b, p_b) in enumerate(folds):
                if b != a:
                    gains.append(f1_at(truth_b, p_b, thr) - f1_at(truth_b, p_b, 0.5))
        thr = float(np.median(chosen))
        if not self._consistent_gain(gains):
            self.log(f"Порог F1 не обобщается (выигрыш на невиденных фолдах {np.round(gains, 4).tolist()}) — оставляем 0.5")
            return None
        self.log(f"Порог F1 для класса {pos}: {thr:.4f} вместо 0.5; выигрыш на невиденных фолдах {np.round(gains, 4).tolist()}")
        return thr

    def _refit(self, record: dict, seconds: float, seed: int):
        spec = record["spec"]
        feats, cats, target_ops = self._plain_features(spec, np.arange(self.n_train))
        X, X_test = self._with_target_ops(feats, target_ops, np.arange(self.n_train))
        n_est = None
        if record.get("best_iteration"):
            scale = self.n_train / max(len(self.split["fit_idx"]), 1)
            n_est = max(1, round(record["best_iteration"] * min(scale, 1.3)))
        model = Model(spec, self.task, seed=seed, n_jobs=self.n_jobs)
        model.fit(X, self.y, cats, seconds=seconds, n_estimators=n_est)
        return model.predict(X_test), n_est

    def finalize(self) -> None:
        """Дообучение на всём train. Каждый член ансамбля — на нескольких seed (среднее): разброс одной модели
        от seed заметный, усреднение 3 seed дало −0.5 RMSE и +0.015 Macro F1 на обоих фолдах."""
        if not self.best:
            self.log("Ни один эксперимент не завершился успешно — остаётся запасной prior-submission")
            self.final_members = []
            return
        by_id = {h["id"]: h for h in self.history}
        try:
            members = self.select_ensemble()
        except Exception as exc:
            self.log(f"Отбор ансамбля не удался ({exc}); берём одну модель")
            members = [self.best["id"]]
        counts = pd.Series(members).value_counts()
        order = list(counts.index)
        leader = self.best["id"]
        refit_order = [leader, *[member for member in order if member != leader]]
        try:
            self.threshold = self._binary_threshold(list(members))
        except Exception as exc:
            self.log(f"Подбор порога не удался ({exc}); оставляем argmax")
            self.threshold = None
        n_seeds = max(1, int(os.getenv("AGENT_FINAL_SEEDS", 3)))
        self.log(f"Финал: {order} {self.task.metric}={self.best['score']:.6f} (лучшая одиночная); "
                 f"дообучаем на всём train, до {n_seeds} seed на модель")
        per_member: dict[str, list] = {m: [] for m in refit_order}
        self.final_members = []
        for round_ in range(n_seeds):
            updated = False
            for exp_id in refit_order:
                record = by_id[exp_id]
                available = self.remaining - 8
                need = self._member_refit_seconds(record)
                if available <= 0 or (available < need and (self._full_checkpoint or updated or self.final_members)):
                    continue
                started = self.elapsed
                try:
                    pred, n_est = self._refit(record, seconds=available, seed=self.seed + round_)
                    per_member[exp_id].append(pred)
                    measured = self.elapsed - started
                    self._refit_durations[exp_id] = max(measured, self._refit_durations.get(exp_id, 0))
                    updated = True
                    self.log(f"  дообучена {exp_id} seed={self.seed + round_} ({n_est} итераций, {measured:.1f} с)")
                except Exception as exc:
                    self.log(f"  дообучение {exp_id} seed={self.seed + round_} не удалось: {exc}")
            if not updated:
                break
            done = [m for m in order if per_member[m]]
            if not done:
                done = [leader]
            preds = [np.mean(per_member[m], axis=0) for m in done]
            weights = np.asarray([counts.get(m, 1) for m in done], float)
            blend = np.average(np.stack(preds), axis=0, weights=weights)
            seeds_used = {m: len(per_member[m]) for m in done}
            self.write_submission(blend, note=f"final ({seeds_used} seed, весь train)",
                                  use_threshold=done == order)
            self.final_members = done
            self.journal({"event": "final_predictions_published", "round": round_ + 1,
                          "seeds": seeds_used, "remaining_seconds": round(self.remaining, 2)})
        if not self.final_members:
            self.log("Финальное дообучение не удалось; остаётся safety-submission")
        if per_member[leader]:
            try:
                self.write_submission(np.mean(per_member[leader], axis=0),
                                      note=f"single ({leader}, весь train)",
                                      path=self.run_dir / "submission_single.csv",
                                      use_threshold=False)
            except (OSError, ValueError) as exc:
                self.log(f"Не удалось сохранить прогноз одиночной модели: {exc}")

    def write_submission(self, pred, note: str, *, path=None, use_threshold=True) -> None:
        t = self.task
        sample = t.sample
        columns = list(sample.columns) if sample is not None else [t.id_col, t.target]
        ids = self.test[t.id_col].to_numpy() if t.id_col else np.arange(len(self.test))
        pred = np.asarray(pred, dtype=float)
        if pred.ndim == 0 or len(pred) != len(ids) or not np.isfinite(pred).all():
            raise ValueError("Некорректный размер или нечисловые предсказания")
        if t.task_type == "classification":
            if pred.shape != (len(ids), len(t.classes)):
                raise ValueError("Неверная форма матрицы вероятностей")
            if ((pred < 0) | (pred > 1)).any():
                raise ValueError("Вероятности вне [0, 1]")
        if t.output_mode == "proba_multi":
            proba = np.asarray(pred, float)
            by_name = {str(c): j for j, c in enumerate(t.classes)}
            out = pd.DataFrame({columns[0]: ids, **{c: proba[:, by_name[str(c)]] for c in columns[1:]}})
        else:
            if t.task_type == "regression":
                # Жёсткий клип к [min, max] train портил экстраполяцию линейной модели: одна точка test за
                # диапазоном train дала RMSE 25.9 вместо 21.1. Деревья за диапазон и так не выходят — клип
                # оставлен только как защита от взрыва прогноза (±50% диапазона; 0 — для неотрицательного таргета).
                y = pd.to_numeric(self.y, errors="coerce").astype(float)
                span = float(y.max() - y.min()) or 1.0
                lo = 0.0 if y.min() >= 0 else y.min() - 0.5 * span
                values = np.clip(np.asarray(pred, float), lo, y.max() + 0.5 * span)
            elif t.output_mode == "proba":
                values = np.asarray(pred)[:, 1]
            elif use_threshold and getattr(self, "threshold", None) is not None:
                values = np.asarray(t.classes, dtype=object)[(np.asarray(pred)[:, 1] >= self.threshold).astype(int)]
            else:
                values = np.asarray(t.classes, dtype=object)[np.argmax(pred, axis=1)]
            out = pd.DataFrame({columns[0]: ids, columns[1]: values})
        if len(out) != len(self.test) or out.isna().any().any():
            raise ValueError("некорректные предсказания для submission")
        actual_ids = pd.Index(out.iloc[:, 0].astype(str))
        if out.iloc[:, 0].isna().any() or not actual_ids.is_unique or (actual_ids == "").any():
            raise ValueError("ID test должны быть непустыми и уникальными")
        if sample is not None:
            if not t.id_col or columns[0] != t.id_col:
                raise ValueError("ID в sample_submission не совпадает с test")
            sample_ids = pd.Index(sample[t.id_col].astype(str))
            positions = actual_ids.get_indexer(sample_ids)
            if not sample_ids.is_unique or len(sample_ids) != len(actual_ids) or (positions < 0).any():
                raise ValueError("Наборы ID в sample_submission и test различаются")
            out = out.iloc[positions]
        destination = path or self.submission_path
        tmp = destination.with_suffix(".tmp")
        out.to_csv(tmp, index=False)
        os.replace(tmp, destination)
        self.log(f"{destination.name} записан: {note}")

    def run(self) -> dict:
        self.setup()
        try:
            stop_reason = self.research()
        except Exception as exc:
            self.log(f"Цикл исследования прерван: {exc}")
            stop_reason = "research_error"
        self.journal({"event": "research_finished", "reason": stop_reason,
                      "remaining_seconds": round(self.remaining, 2)})
        self.finalize()
        report = {"task": self.task.summary(), "validation": self.split["note"], "shift": self.shift,
                  "final_members": getattr(self, "final_members", None),
                  "prior_validation": self.prior_validation,
                  "ensemble_scores": getattr(self, "ensemble_scores", None),
                  "worst_leader_fold": (min if self.task.maximize else max)(self.best["fold_scores"]) if self.best else None,
                  "best": {k: v for k, v in (self.best or {}).items() if k != "diagnostics"},
                  "experiments": len(self.history), "elapsed_seconds": round(self.elapsed, 1),
                  "llm": {"model": self.llm.model, "calls": self.llm.calls, "tokens": self.llm.used_tokens,
                          "cost_rub": round(self.llm.cost, 2)} if self.llm else None,
                  "submission": str(self.submission_path), "run_dir": str(self.run_dir)}
        (self.run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        self.log(f"Готово за {self.elapsed:.0f}s: лучший {report['best'].get('id')} = {report['best'].get('score')}")
        return report
