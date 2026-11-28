"""Главный цикл агента: понять задачу -> бейзлайн -> [диагностика -> гипотезы -> эксперименты] -> финальная модель."""

from __future__ import annotations

import hashlib
import json
import os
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

from agent_diagnostics import diagnose
from agent_features import fold_features, needs_fit, apply_ops, apply_target_ops, find_entity_keys, split_target_ops
from agent_llm import LLM, LLMError
from agent_llm_report import write as write_llm_report
from agent_metrics import better, score
from agent_clean import summary as clean_summary
from agent_knowledge import select as select_knowledge
from agent_models import Model, valid_params
from agent_researcher import LLMResearcher, OfflineResearcher, normalize_spec
from agent_task import discover, prepare_base, profile
from agent_validation import adversarial_check, choose_split, stopping_split


class Agent:
    def __init__(self, task_path, time_budget: float = 600, seed: int = 42, n_jobs: int | None = None,
                 offline: bool = False, run_dir: str | None = None, experiments_per_round: int = 2, n_folds: int = 2,
                 submission_paths: list | None = None, multi_agent: bool = False, memory: bool | None = None,
                 review: bool | None = None, author: bool | None = None,
                 spec_mode: str | None = None):
        self.t0 = time.time()
        self.multi_agent = multi_agent  # --multi-agent: две роли LLM + портфель баз (agent_multi.py)
        # Переключатели этапов (каждый отдельно — чтобы измерить вклад): memory — подборка из памяти гипотез в
        # контексте ролей вместо краткой истории; review — выборочный ревьюер; author — автор кода новой операции.
        env = lambda name, default: os.getenv(name, default) == "1"  # noqa: E731
        self.use_memory = env("AGENT_MEMORY", "1") if memory is None else memory
        self.use_review = env("AGENT_REVIEW", "0") if review is None else review
        self.use_author = env("AGENT_AUTHOR", "0") if author is None else author
        self.memory = None
        self.diagnostics: dict[str, dict] = {}  # exp_id -> диагностика фолда 0 (в режиме multi-agent — для каждой базы)
        self.multi_report: dict | None = None
        self.task_path = Path(task_path).resolve()
        self.time_budget = float(time_budget)
        self.seed = seed
        self.n_jobs = n_jobs or min(8, os.cpu_count() or 4)
        self.spec_mode = spec_mode
        self.offline = offline
        # Гипотез за раунд: LLM отвечает за секунды, а запрос стоит одинаково при 2 и 4 гипотезах — просим больше.
        self.per_round = int(os.getenv("AGENT_PER_ROUND", max(experiments_per_round, 3)))
        self.per_round_max = max(self.per_round, int(os.getenv("AGENT_PER_ROUND_MAX", 4)))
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
        self.seen_inputs: dict[str, str] = {}
        self._fold_fingerprints = {}  # отпечаток фактических входов -> exp_id
        self._columns_by_spec: dict[str, list[str]] = {}
        self._dropped_constant: list[str] = []
        self._pending_drops: list[str] = []
        self.llm_seconds: list[float] = []
        self.final_notes: list[str] = []  # почему финал именно такой — для llm_report.md
        self.final_counts: dict[str, int] = {}
        self.fold_preds: dict[str, list] = {}  # exp_id -> предсказания на валидации каждого фолда (для ансамбля)
        # Куда писать ответ: по умолчанию рядом с task.md; в режиме БД — туда, где его ждёт платформа
        # (первый путь — основной, остальные — копии на случай другого соглашения о месте файла).
        paths = [Path(p) for p in (submission_paths or [])] or [self.task_path.parent / "submission.csv"]
        self.submission_path = paths[0]
        self.extra_submission_paths = paths[1:]

    # ---------- служебное ----------
    @property
    def elapsed(self) -> float:
        return time.time() - self.t0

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
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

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
        self.task, self.train, self.test = discover(self.task_path)
        t = self.task
        self.log(f"Задача: {t.task_type}, target={t.target}, метрика={t.metric} "
                 f"({'max' if t.maximize else 'min'}), признаков={len(t.feature_cols)}, категориальных={len(t.cat_cols)}")
        self._write_prior()
        cleaning = getattr(t, "cleaning", {})
        if cleaning.get("dropped_empty") or cleaning.get("renamed"):
            self.log(f"Колонки: удалены пустые {cleaning['dropped_empty']}, переименованы {cleaning['renamed']}")
        self.log(f"Очистка значений: {clean_summary(cleaning.get('values', {}))}")
        self.profile = profile(t, self.train, self.test)
        self.split = choose_split(t, self.train, self.test, seed=self.seed, n_folds=self.n_folds)
        self.prior_validation = self._score_prior()
        digest = hashlib.sha256()
        for fold in self.split["folds"]:
            for indices in fold:
                digest.update(len(indices).to_bytes(8, "little"))
                digest.update(np.asarray(indices, dtype="<i8").tobytes())
        self.fold_fingerprint = digest.hexdigest()
        self.log(f"Валидация: {self.split['note']}")
        if os.getenv("AGENT_SAVE_FOLDS"):  # границы фолдов — для разбора результата на стенде сравнения
            np.savez_compressed(self.run_dir / "folds.npz", **{f"fold{i}_{part}": idx for i, (fit, valid) in
                                                               enumerate(self.split["folds"])
                                                               for part, idx in (("fit", fit), ("valid", valid))})
        self.y = self.train[t.target].reset_index(drop=True)
        self._base_cache = {}
        self._base_cache_bytes = 0
        self.all_X = pd.concat([self.train[t.feature_cols], self.test[t.feature_cols]], ignore_index=True)
        self.n_train = len(self.train)
        col = self.split["column"]
        self.time_values = (pd.to_numeric(self.all_X[col], errors="coerce").to_numpy() if col else None)
        group_col = self.split.get("group_column")
        self.stopping_rows = [
            stopping_split(self.y.iloc[fit], times=self.time_values[fit] if self.time_values is not None else None,
                           groups=self.train[group_col].iloc[fit] if group_col else None,
                           seed=self.seed, classification=t.task_type == "classification")
            if self.time_values is not None or group_col else None
            for fit, _ in self.split["folds"]
        ]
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
                self.log(f"Найден ключ сущности {k['cols']}: {k['test_rows_with_known_key']:.0%} строк test встречаются в train, "
                         f"однородность таргета внутри ключа {k['target_purity_within_key']}")
        except Exception as exc:
            self.entity_keys, self.te_candidates = [], []
            self.log(f"Поиск ключа сущности не удался: {exc}")
        self.profile["entity_keys"] = self.entity_keys
        if self.split["kind"] == "time" and self.entity_keys:
            # Временная задача, где те же сущности есть в test: их прошлое — честная история (лаги, кодировки
            # по прошлым периодам). Фиксируем это явно, чтобы было видно, на что опирается валидация.
            k0 = self.entity_keys[0]
            self.split["entity_overlap"] = {"key": k0["cols"], "test_rows_with_known_key": k0["test_rows_with_known_key"]}
            self.log(f"Валидация по времени; в test встречаются сущности train по ключу {k0['cols']} "
                     f"({k0['test_rows_with_known_key']:.0%} строк) — их прошлое доступно как история")
        self.log(f"Протокол признаков: статистики (частоты, средние групп, бины) — по "
                 + {"fold": "fit-части каждого фолда, в финале по всему train",
                    "batch": "fit + прогнозируемому батчу (AGENT_FEATURE_SCOPE=batch)",
                    "all": "train + test (AGENT_FEATURE_SCOPE=all, прежний режим)"}[self.feature_scope])
        # Лимит токенов — от бюджета времени: фиксированные 400 тыс. кончились на 94-й минуте 3-часового запуска.
        # 400 тыс. отключали LLM при 11–17 ₽ из 25 (сравнение 28.11): основной лимит — рубли, токены — страховка.
        # Лимит токенов выключен по умолчанию (AGENT_MAX_TOKENS=0): основной и единственный лимит — рубли.
        llm = LLM()
        if not self.offline and llm.available:
            self.researcher = LLMResearcher(llm, self.log, self.run_dir, spec_mode=self.spec_mode, seed=self.seed)
            self.llm = llm
            self.log(f"Исследователь: LLM {llm.model}")
        else:
            self.llm = None
            self.researcher = OfflineResearcher(t, self.profile)
            self.log("Исследователь: offline-плейбук (LLM не задана или --offline)")
        self.fallback = self.researcher if self.llm is None else OfflineResearcher(t, self.profile)
        from agent_memory import HypothesisMemory, protocol_of

        # Память гипотез ведётся всегда (журнал — источник фактов, хост — единственный писатель);
        # флаг memory управляет только тем, видят ли роли подборку из неё.
        self.memory = HypothesisMemory(t.maximize, protocol_of(self), writer=self.journal)
        self.log(f"Протокол измерения: {self.memory.protocol}; этапы: память в контексте "
                 f"{'да' if self.use_memory else 'нет'}, ревью {'да' if self.use_review else 'нет'}, "
                 f"автор кода {'да' if self.use_author else 'нет'}")
        (self.run_dir / "context.json").write_text(json.dumps(
            {"task": t.summary(), "validation": {k: v for k, v in self.split.items() if not k.endswith("_idx")},
             "shift": self.shift, "profile": self.profile}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # ---------- эксперимент ----------
    # ---------- протокол признаков ----------
    @property
    def feature_scope(self) -> str:
        """Какие строки видят статистики признаков (частоты, средние групп, границы бинов):
        fold  — по умолчанию: fit-часть фолда; в финале — весь train. Так же, как при реальном прогнозе;
        batch — явный режим «весь прогнозируемый батч известен»: fit + valid фолда; в финале — train + test;
        all   — прежнее поведение: train + test всегда (только для сравнения)."""
        scope = os.getenv("AGENT_FEATURE_SCOPE", "fold")
        return scope if scope in ("fold", "batch", "all") else "fold"

    def _ref_rows(self, fit_idx=None, valid_idx=None):
        """Строки all_X, по которым оцениваются статистики признаков. fit_idx=None — финал / описание опыта."""
        if self.feature_scope == "all":
            return None
        if fit_idx is None:
            train = np.arange(self.n_train)
            return train if self.feature_scope == "fold" else np.arange(len(self.all_X))
        rows = np.asarray(fit_idx)
        if self.feature_scope == "batch" and valid_idx is not None:
            rows = np.concatenate([rows, np.asarray(valid_idx)])
        return rows

    def _base_for_rows(self, rows):
        key = np.asarray(rows, dtype=np.int64).tobytes()
        if key in self._base_cache:
            return self._base_cache[key]
        raw = self.task.raw_features
        other = np.setdiff1d(np.arange(len(raw)), rows)
        fit, query, cats, _ = prepare_base(raw.iloc[rows].copy(), raw.iloc[other].copy(), self.task.dictionary,
                                          self.task.history_metadata)
        frame = pd.concat([fit, query]).reindex(raw.index)
        size = int(frame.memory_usage(deep=True).sum()) + len(key)
        if self._base_cache_bytes + size <= 64 * 1024**2:
            self._base_cache[key] = frame, cats
            self._base_cache_bytes += size
        return frame, cats

    def _fold_inputs(self, spec, ref_rows, target_rows):
        base, cats = self._base_for_rows(ref_rows)
        frame, cats, removed, notes = fold_features(
            base, cats, spec.get("features", []), ref_rows, y=self.y.to_numpy(),
            classes=self.task.classes, seed=self.seed, time_values=self.time_values, target_rows=target_rows)
        self._pending_drops = []
        self._dropped_constant = removed
        return frame.iloc[:self.n_train], frame.iloc[self.n_train:], cats, notes

    def _plain_features(self, spec, ref_rows="final"):
        """ref_rows: "final" — статистики по всему разрешённому train (финал, описание и отпечаток опыта);
        массив — по этим строкам (fit-часть фолда)."""
        if isinstance(ref_rows, str):
            ref_rows = self._ref_rows()
        plain, target_ops = split_target_ops(spec.get("features"))
        # drop — в самом конце: иначе удалённый столбец может понадобиться ключу target_encode.
        drops = [op for op in plain if op.get("op") == "drop"]
        plain = [op for op in plain if op.get("op") != "drop"]
        feats, cats = apply_ops(self.all_X, self.task.cat_cols, plain, ref_rows=ref_rows)
        self._pending_drops = sorted({c for op in drops for c in op.get("cols", [])})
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
        payload = json.dumps({"m": model, "t": sorted(json.dumps(o, sort_keys=True) for o in target_ops), "x": digests},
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

    def _niche_best(self, spec: dict, value: float) -> bool:
        """Лучше ли value всех успешных опытов той же ниши (семейство + набор признаков)."""
        niche = json.dumps([spec.get("family"), spec.get("features", [])], sort_keys=True)
        rivals = [h["score"] for h in self.history if h.get("status") == "ok" and h.get("spec")
                  and json.dumps([h["spec"].get("family"), h["spec"].get("features", [])], sort_keys=True) == niche]
        return all(better(value, r, self.task.maximize) for r in rivals)

    def _best_cv_candidate(self) -> dict | None:
        ok = [h for h in self.history if h.get("status") == "ok" and h.get("score") is not None]
        if not ok:
            return None
        sign = 1 if self.task.maximize else -1
        h = max(ok, key=lambda r: sign * r.get("score_raw", r["score"]))
        return {"id": h["id"], "score": h["score"], "fold_scores": h.get("fold_scores"), "outcome": h.get("outcome")}

    @staticmethod
    def _min_gain(reference: float | None) -> float:
        """Допуск сравнения: разница меньше него — «практически равно». AGENT_MIN_REL_GAIN — доля от метрики."""
        rel = float(os.getenv("AGENT_MIN_REL_GAIN", 1e-5))
        return max(abs(reference or 0.0) * rel, 1e-9)

    def _avg_experiment_seconds(self) -> float:
        times = [h["seconds"] for h in self.history if h["status"] == "ok"]
        return float(np.median(times)) if times else 60.0

    def _refit_estimate(self) -> float:
        if not self.best:
            return 30.0
        ratio = self.n_train / max(len(self.split["fit_idx"]), 1)
        # по фактическим временам вероятных членов финала: лидер и лучшие опыты других семейств (дорогое
        # семейство в ансамбле раньше не учитывалось, и финал мог не успеть)
        sign = 1 if self.task.maximize else -1
        tops: dict = {}
        for h in self.history:
            if h.get("status") == "ok" and h.get("seconds"):
                fam = (h.get("spec") or {}).get("family")
                if fam not in tops or sign * h["score"] > sign * tops[fam]["score"]:
                    tops[fam] = h
        slowest = max([self.best["seconds"]] + [h["seconds"] for h in tops.values()][:3])
        single = slowest / len(self.split["folds"]) * ratio * 1.3
        # финал: несколько seed и (в длинном запуске) несколько моделей ансамбля
        seeds = max(1, int(os.getenv("AGENT_FINAL_SEEDS", 3)))
        members = 3 if self.time_budget >= 1200 and len(self.fold_preds) >= 3 else 1
        # на коротком бюджете не отдаём финалу больше трети времени: лишние seed просто не успеют
        return min(single * seeds * members, max(single, self.time_budget / 3)) + 15

    def run_experiment(self, hypothesis: str, raw_spec: dict, source: str, base_spec: dict | None = None,
                       proposal: dict | None = None, base: dict | None = None, meta: dict | None = None) -> dict:
        """base_spec — от чего считать extends_best (по умолчанию текущая лучшая модель).
        base — опыт, относительно которого писалась гипотеза: с ним сравниваются метрики по фолдам.
        meta — поля режима multi-agent (роль, id предложения, база), попадают в запись журнала.

        outcome различает исходы: invalid_spec (спецификация не прошла проверку), duplicate (повтор до обучения),
        train_error (сбой обучения/метрики), improved / noise / no_improvement (опыт выполнен корректно)."""
        exp_id = f"exp_{len(self.history) + 1:03d}"
        record = {"id": exp_id, "source": source, "hypothesis": hypothesis, "status": "error"}
        if meta:
            record.update(meta)
        record.update(mode=self.spec_mode or "legacy", fold_fingerprint=self.fold_fingerprint,
                      execution_base_id=(base or self.best or {}).get("id"))
        if proposal:
            record.update({k: proposal[k] for k in ("request_id", "attempt", "base_id", "sent_hint_ids", "proposal_index", "transfer") if k in proposal})
            record["proposal"] = proposal  # {round, index}: какое предложение исследователя проверяем
        if self.best:
            record["best_before"] = {"id": self.best["id"], "score": round(self.best["score"], 6)}
            # полная точность — для памяти гипотез: сравнение с лидером отдельно от сравнения с базой
            record["leader_before"] = {"id": self.best["id"], "score": float(self.best["score"]),
                                       "fold_scores": [float(v) for v in self.best["fold_scores"]]}
        record["elapsed"] = round(self.elapsed, 1)
        started = time.time()
        stage = "invalid_spec"
        from_spec = None
        try:
            from_spec = base_spec if base_spec is not None else (self.best["spec"] if self.best else None)
            spec = normalize_spec(raw_spec, self.task, from_spec)
            record["spec"] = spec
            key = json.dumps(spec, sort_keys=True)
            if key in self.seen_specs:
                stage = "duplicate"
                raise ValueError("такая спецификация уже проверялась")
            self.seen_specs.add(key)
            isolated = self.feature_scope == "fold"
            if not isolated:
                feats, cats, target_ops = self._plain_features(spec)
                record["applied"] = self._applied(spec, from_spec, feats)
            record["preprocessing"] = []
            digests = []
            stage = "train_error"
            folds = self.split["folds"]
            limit = max(30.0, min(self.remaining - self._refit_estimate() - 10, max(90.0, 0.35 * self.time_budget)))
            fold_scores, iterations, first, preds, fold_seconds = [], [], None, [], []
            per_fold = needs_fit(split_target_ops(spec.get("features"))[0]) and self.feature_scope != "all"
            for i, (fit_idx, valid_idx) in enumerate(folds):
                fold_started = time.time()
                refs = self._ref_rows(fit_idx, valid_idx)
                if isolated:
                    X, X_test, cats, notes = self._fold_inputs(spec, refs, fit_idx)
                    record["preprocessing"].append({"fit_rows": len(refs), "columns": X.shape[1], "notes": notes})
                    digest = self._fingerprint(spec, pd.concat([X, X_test]), cats, [])
                    digests.append(digest)
                    if i == 0 and digest in self._fold_fingerprints:
                        candidates = self._fold_fingerprints[digest]
                        probes = [digest]
                        for fit_probe, valid_probe in folds[1:]:
                            x_probe, test_probe, probe_cats, _ = self._fold_inputs(
                                spec, self._ref_rows(fit_probe, valid_probe), fit_probe)
                            probes.append(self._fingerprint(spec, pd.concat([x_probe, test_probe]), probe_cats, []))
                        match = candidates.get(tuple(probes))
                        if match is not None:
                            stage = "duplicate"
                            raise ValueError(f"фактические входы совпадают на всех фолдах с {match}")
                    if i == 0:
                        record["applied"] = self._applied(spec, from_spec, X)
                        self._columns_by_spec[key] = list(X.columns)
                else:
                    if per_fold:
                        feats, cats, target_ops = self._plain_features(spec, refs)
                    X, X_test = self._with_target_ops(feats, target_ops, fit_idx)
                model = Model(spec, self.task, seed=self.seed, n_jobs=self.n_jobs)
                model.fit(X.iloc[fit_idx], self.y.iloc[fit_idx], cats, seconds=limit / len(folds),
                          stopping_rows=self.stopping_rows[i] if isolated else None)
                pred = model.predict(X.iloc[valid_idx])
                value = score(self.task, self.y.iloc[valid_idx], pred)
                if not np.isfinite(value):
                    raise ValueError("метрика не конечна")
                fold_scores.append(value)
                fold_seconds.append(round(time.time() - fold_started, 2))
                preds.append(np.asarray(pred, dtype=np.float32))
                if model.best_iteration:
                    iterations.append(model.best_iteration)
                if i == 0:
                    first = (model, X, X_test, fit_idx, valid_idx, pred)
            value = float(np.mean(fold_scores))
            previous = self.best["score"] if self.best else None
            improved = better(value, previous, self.task.maximize)
            # Разница меньше допуска (миллионные доли метрики) — практически равный результат, а не улучшение:
            # иначе такие «победы» закрепляются как подтверждённые гипотезы и сдвигают лидера по шуму округления.
            tie = improved and previous is not None and abs(value - previous) <= self._min_gain(previous)
            noise = improved and not tie and previous is not None and not self._beats_noise(fold_scores, self.best["fold_scores"])
            if tie or noise:
                improved = False
            record["score_raw"], record["fold_scores_raw"] = value, [float(v) for v in fold_scores]
            if base is not None:  # результат относительно модели, для которой писалась гипотеза
                gain = value - base["score"]
                record["vs_base"] = {"id": base["id"], "score": round(base["score"], 6),
                                     "score_raw": float(base["score"]), "delta_raw": float(gain),
                                     "delta": round(gain, 10),
                                     "confirmed": bool(better(value, base["score"], self.task.maximize)
                                                       and abs(gain) > self._min_gain(base["score"])
                                                       and self._beats_noise(fold_scores, base["fold_scores"]))}
                if len(base.get("fold_scores") or []) == len(fold_scores):  # те же фолды -> разница по каждому
                    record["vs_base"]["fold_deltas_raw"] = [float(a - b) for a, b in zip(fold_scores, base["fold_scores"])]
                    record["vs_base"]["fold_deltas"] = [round(d, 10) for d in record["vs_base"]["fold_deltas_raw"]]
            best_iteration = int(np.mean(iterations)) if iterations else None
            record.update(score=round(value, 6), fold_scores=[round(v, 6) for v in fold_scores],
                          best_iteration=best_iteration,
                          delta_vs_best=None if previous is None else round(value - previous, 6),
                          delta_vs_best_raw=None if previous is None else float(value - previous),
                          verdict="улучшение — новая лучшая модель" if improved else
                          ("практически равный результат (разница меньше допуска) — не принято" if tie else
                           "лучше в среднем, но в пределах шума фолдов — не принято" if noise else "не лучше текущей лучшей"))
            record["seconds"] = round(time.time() - started, 1)
            record["fold_seconds"] = fold_seconds
            record["outcome"] = "improved" if improved else ("tie" if tie else "noise" if noise else "no_improvement")
            diag = None
            if improved or (self.multi_agent and self._niche_best(spec, value)):
                # в multi-agent базой портфеля может стать лучший опыт своей ниши (семейство + признаки) — только ему
                # нужна диагностика; раньше она считалась после каждого опыта и съедала время (311 опытов против 441)
                model, X, X_test, fit_idx, valid_idx, pred = first
                try:
                    diag = diagnose(self.task, model, X.iloc[fit_idx], self.y.iloc[fit_idx], X.iloc[valid_idx],
                                    self.y.iloc[valid_idx], pred, self.train.iloc[valid_idx][self.task.feature_cols])
                except Exception as exc:  # noqa: BLE001 — диагностика не должна отменять успешный опыт
                    if improved:
                        raise
                    diag = {"error": str(exc)[:200]}
                self.diagnostics[exp_id] = diag
            if improved:
                model, X, X_test, fit_idx, valid_idx, pred = first
                self.best = {"id": exp_id, "score": value, "fold_scores": fold_scores, "spec": spec,
                             "seconds": record["seconds"], "best_iteration": best_iteration, "diagnostics": diag}
                self.write_submission(model.predict(X_test), note=f"safety ({exp_id}, обучена на fit-части)", fit_y=self.y.iloc[fit_idx])
            record["status"] = "ok"
            if isolated:
                self._fold_fingerprints.setdefault(digests[0], {})[tuple(digests)] = exp_id
            record["improved"] = bool(improved and previous is not None)
            self.fold_preds[exp_id] = preds
            if os.getenv("AGENT_SAVE_PREDS"):
                (self.run_dir / "fold_preds").mkdir(exist_ok=True)
                np.savez_compressed(self.run_dir / "fold_preds" / f"{exp_id}.npz", *preds)
        except Exception as exc:
            record.pop("verdict", None)
            record["outcome"] = stage
            record["error"] = f"{type(exc).__name__}: {exc}"[:1500]
            record["seconds"] = round(time.time() - started, 1)
            if not isinstance(exc, (ValueError, KeyError)):
                record["traceback"] = traceback.format_exc()[-1500:]
        record["elapsed_seconds"] = round(self.elapsed, 3)
        self.history.append(record)
        self.journal(record)
        if self.memory is not None and not (meta or {}).get("proposal_id"):
            try:  # опыты ролей закрывает поиск (с гипотезой и базой предложения); здесь — хост и плейбук
                self.memory.observe(record, base_spec=from_spec)
            except Exception as exc:  # noqa: BLE001 — память не должна ронять опыт
                self.log(f"Память гипотез: запись {exp_id} не удалась: {exc}")
        mark = "★" if record.get("verdict", "").startswith("улучшение") else " "
        self.log(f"{mark} {exp_id} [{source}] {record['status']} "
                 f"{self.task.metric}={record.get('score')} {record.get('fold_scores', '')} ({record['seconds']}s) — {hypothesis[:140]}"
                 + (f" | ошибка: {record['error'][:200]}" if record["status"] != "ok" else ""))
        return record

    # ---------- исследование ----------
    def _offline_tuning_on_plateau(self):
        successful = 0
        for record in reversed(self.history):
            if record.get("status") != "ok":
                continue
            if record.get("hypothesis", "").startswith("тюнинг "):
                successful += 1
            if record.get("verdict", "").startswith("улучшение"):
                break
        return successful >= 40

    def _state(self, max_experiments: int) -> dict:
        history = [{k: h.get(k) for k in ("id", "source", "hypothesis", "spec", "status", "score", "fold_scores", "delta_vs_best",
                                          "verdict", "seconds", "best_iteration", "error", "applied", "fold_fingerprint")} for h in self.history]
        best = None
        if self.best:
            best = {k: self.best[k] for k in ("id", "score", "fold_scores", "spec", "best_iteration", "diagnostics")}
        return {"task": self.task.summary(), "description": self.task.description, "profile": self.profile,
                "host_findings": self._findings(),
                "validation": {"kind": self.split["kind"], "note": self.split["note"],
                               **({"fold_fingerprint": self.fold_fingerprint} if self.spec_mode else {}), "folds": len(self.split["folds"]),
                               "fit_rows": len(self.split["fit_idx"]), "valid_rows": len(self.split["valid_idx"]),
                               "how_to_read": "score — среднее по фолдам; fold_scores показывают шум: разница между "
                                              "экспериментами меньше разброса фолдов может быть случайной"},
                "shift": self._shift_for_llm(), "allowed_params": self._allowed_params(),
                "knowledge": {} if self.spec_mode else select_knowledge(self.task.summary(), self.profile, self.split["kind"]), "history": history, "best": best, "errors": self.errors,
                "seen_specs": self.seen_specs, "database": self._database_report(),
                "allow_offline_tuning": not self._offline_tuning_on_plateau(),
                "prompt_chars": self.llm.prompt_chars() if self.llm is not None else None,
                "budget": {"remaining_seconds": round(self.remaining), "typical_experiment_seconds": round(self._avg_experiment_seconds()),
                           "max_experiments": max_experiments}}

    def _database_report(self) -> dict | None:
        """Сведения о выбранной базе (db_report.json рядом с task.md, его пишет agent_db.prepare) — для LLM."""
        if not hasattr(self, "_db_report"):
            path = self.task_path.parent / "db_report.json"
            try:
                self._db_report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            except (OSError, ValueError):
                self._db_report = None
        return self._db_report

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
        while self._can_start_experiment():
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
        """При ≥5 фолдах улучшение принимается, только если оно больше шума: парный t по фолдам > 1; при 2–4 — только
        если оно на каждом фолде.

        Иначе на маленьких данных из сотен опытов «побеждает» тот, кому повезло с фолдами (проклятие победителя).
        С 2 фолдами t-критерий не работает — требуется улучшение на каждом фолде.
        """
        if len(new) != len(old):
            return True
        d = (np.asarray(new) - np.asarray(old)) * (1 if self.task.maximize else -1)
        if len(new) < 5:
            # 2–4 фолда: t-критерий бессилен, но «лучше в среднем» пропускало +0.001 MAE с разными знаками по фолдам —
            # широкий поиск (сотни опытов) подбирал такие под валидацию. Требуем улучшения на каждом фолде.
            return bool((d > 0).all())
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
        while not future.done() and self._can_start_experiment():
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
            out.append(f"Ключ сущности {k['cols']}: {k['test_rows_with_known_key']:.0%} строк test имеют такой же ключ в train, "
                       f"таргет внутри ключа однороден (purity {k['target_purity_within_key']}). "
                       + (f"Доля повторов в train: {k['train_rows_repeated']:.0%}." if self.spec_mode else
                          "Операции target_encode / target_lag по этому ключу обычно дают самый большой выигрыш."))
        if self.te_candidates:
            out.append(("Измерения" if self.spec_mode else "Кандидаты для target_encode") + " (столбец: однородность таргета внутри значения, покрытие test): "
                       + ", ".join(f"{d['col']} ({d['purity']}, {d['test_coverage']:.0%})" for d in self.te_candidates))
        if self.shift.get("auc") and self.shift["auc"] < 0.55:
            out.append(f"Adversarial AUC train vs test = {self.shift['auc']}: сдвига между train и test нет.")
        elif self.shift.get("auc"):
            top = [d["feature"] for d in self.shift.get("top_shifted_features", [])[:5]]
            out.append(f"Adversarial AUC train vs test = {self.shift['auc']} ({self.shift.get('verdict')}); сильнее всего сдвинуты {top}.")
        if self.best:
            applied = [op.get("op") + str(op.get("cols", ""))[:60] for op in self.best["spec"].get("features", [])]
            out.append(f"В лучшей модели {self.best['id']} уже применено: family={self.best['spec']['family']}, "
                       f"features={applied}; extends_best=true сохраняет всё это.")
        return out

    def _shift_for_llm(self) -> dict:
        """При AUC около 0.5 «топ сдвинутых признаков» — шум, а LLM строила на нём гипотезы (10 из 45 в тесте)."""
        if not self.shift.get("auc") or self.shift["auc"] >= 0.55:
            return self.shift
        return {"auc": self.shift["auc"], "verdict": self.shift.get("verdict"),
                "note": "AUC < 0.55: train и test неразличимы, сдвига признаков нет"}

    def _allowed_params(self) -> dict:
        """Имена параметров семейства лучшей модели: LLM путала их (l2_leaf_weight, feature_fraction у CatBoost)."""
        family = self.best["spec"]["family"] if self.best else "lightgbm"
        try:
            names = sorted(valid_params(family))
        except Exception:
            return {}
        if family == "lightgbm":  # у LightGBM сотни алиасов — показываем основные имена
            import inspect

            import lightgbm as lgb

            names = sorted(set(inspect.signature(lgb.LGBMModel.__init__).parameters) - {"self", "kwargs"})
        return {family: [n for n in names if n not in {"self", "kwargs"}]}

    def _fast_base(self, seen: dict | None, raw_spec: dict) -> dict | None:
        """Если лидер медленный (CatBoost — минуты на опыт), гипотезу о признаках/весах сначала проверяем на лучшей
        LightGBM: в тесте 64 из 78 опытов были CatBoost по 1–4 мин. Подтвердилась — переносится на лидера."""
        if not seen or not raw_spec.get("extends_best") or {"family", "params", "early_stopping_rounds"} & set(raw_spec):
            return None
        if seen["spec"].get("family") == "lightgbm":
            return None
        by_id = {h["id"]: h for h in self.history}
        fast = [h for h in self.history if h.get("status") == "ok" and h.get("spec", {}).get("family") == "lightgbm"
                and h.get("fold_scores")]
        if not fast:
            return None
        sign = 1 if self.task.maximize else -1
        candidate = max(fast, key=lambda h: sign * h["score"])
        slow = by_id.get(seen["id"], {}).get("seconds", 0)
        return candidate if slow > 5 * max(candidate.get("seconds", 0), 1.0) else None

    def _llm_ahead_of_pace(self) -> bool:
        """Доля потраченных рублей обгоняет долю прошедшего времени больше чем на AGENT_LLM_PACE_SLACK."""
        if self.llm is None or os.getenv("AGENT_LLM_PACE", "1") == "0" or self.llm.max_cost <= 0:
            return False
        slack = float(os.getenv("AGENT_LLM_PACE_SLACK", 0.15))
        return self.llm.cost / self.llm.max_cost > self.elapsed / self.time_budget + slack

    def _can_start_experiment(self) -> bool:
        return self.remaining > self._refit_estimate() + self._avg_experiment_seconds() * 1.1 + 10

    def research(self) -> None:
        family = self.baseline_family()
        base = {}
        if self.task.task_type == "regression" and self.task.metric == "rmsle" \
                and float(pd.to_numeric(self.y, errors="coerce").min()) > -1:
            # RMSLE — это RMSE в шкале log1p: обучение на log1p-таргете точно соответствует метрике. Раньше
            # log1p пробовался только при skew > 1, и на умеренно скошенном таргете модель учила не ту величину.
            base = {"target_transform": "log1p"}
        first = self.run_experiment(f"бейзлайн: {family} с дефолтами и early stopping", {"family": family, **base}, "host")
        for other in ("catboost", "extratrees", "linear", "xgboost"):
            if first.get("status") == "ok" or not self._can_start_experiment():
                break
            if other != family:  # бейзлайн упал на этих данных — другое семейство может справиться
                first = self.run_experiment(f"бейзлайн {family} упал: пробуем {other}", {"family": other, **base}, "host")
        self._strong_phase(first)
        if self.multi_agent:
            if self.llm is not None:
                from agent_multi import MultiAgentSearch

                search = MultiAgentSearch(self)
                try:
                    search.run()
                finally:
                    self.multi_report = search.summary()
                return
            self.log("--multi-agent без LLM: роли недоступны, работает обычный цикл с offline-плейбуком")
        llm_failures = 0  # подряд: разовые сбои за два часа не должны выключать LLM до конца
        llm_retry_at, llm_researcher = None, None
        rounds = 0
        while self._can_start_experiment():
            rounds += 1
            if llm_retry_at is not None and self.elapsed >= llm_retry_at and self.llm.available:
                self.researcher, llm_retry_at = llm_researcher, None
                llm_failures = 2  # одна проба: новый сбой — снова пауза
                self.log("Пауза после сбоев закончилась — снова спрашиваем LLM")
            fit = int((self.remaining - self._refit_estimate()) // max(self._avg_experiment_seconds(), 1))
            per_round = self.per_round
            if self.llm is not None and self.llm_seconds:
                # Ответ LLM дорогой, эксперимент дешёвый — проверяем за раунд больше гипотез.
                per_round = int(np.clip(np.median(self.llm_seconds) / max(self._avg_experiment_seconds(), 1), self.per_round,
                                            self.per_round_max))
            state = self._state(max(1, min(per_round, fit)))
            researcher = asked = self.researcher
            llm_error, slots_round, paced = None, rounds, None
            if researcher is not self.fallback and self._llm_ahead_of_pace():
                # Рубли тратятся быстрее времени: на быстрых данных лимит кончался на 11-й минуте из 40.
                # Раунд отдаём плейбуку; если у него идей нет — всё же спрашиваем LLM, простаивать хуже.
                paced = self.fallback.propose(state)
                if paced["experiments"]:
                    self.log(f"Темп расходов LLM: {self.llm.cost:.1f} ₽ из {self.llm.max_cost:.0f} за "
                             f"{self.elapsed / self.time_budget:.0%} времени — раунд делает offline-плейбук")
                    researcher = asked = self.fallback
            try:
                proposal = paced if researcher is self.fallback and paced else self._ask(researcher, state)
            except (LLMError, ValueError) as exc:
                llm_failures += 1
                llm_error = str(exc)[:500]
                self.errors.append(f"researcher: {exc}")
                self.log(f"Исследователь {researcher.name} не ответил ({exc}); раунд делает offline-плейбук")
                if llm_failures >= 3 and asked is not self.fallback:
                    llm_researcher, llm_retry_at = asked, self.elapsed + float(os.getenv("AGENT_LLM_PAUSE", 300))
                    self.researcher = self.fallback
                    self.log("Три сбоя LLM подряд — пауза, работает offline-плейбук")
                proposal = self.fallback.propose(state)
                researcher = self.fallback
            if llm_error is None and asked is not self.fallback:
                llm_failures = 0
            origin = {k: proposal[k] for k in ("request_id", "attempt", "sent_hint_ids") if k in proposal}
            if origin:
                origin["base_id"] = (state["best"] or {}).get("id")
            self.journal({**origin, "mode": self.spec_mode or "legacy", "round": rounds, "researcher": researcher.name, "analysis": proposal["analysis"],
                          "experiments": proposal["experiments"], "stop": bool(proposal.get("stop")),
                          "llm_calls": list(getattr(asked, "round_calls", [])), "llm_error": llm_error,
                          "llm_role": getattr(asked, "last_role", None) if asked is not self.fallback else None})
            if proposal["analysis"]:
                self.log(f"Анализ ({researcher.name}): {proposal['analysis'][:400]}")
            if not proposal["experiments"] and researcher is not self.fallback:
                # LLM остановилась или ничего не предложила — время ещё есть, добираем плейбуком.
                self.log("LLM не предложила экспериментов; дальше работает offline-плейбук")
                if proposal["stop"]:
                    self.researcher = self.fallback
                proposal = self.fallback.propose(state)
                researcher = self.fallback
                origin = {}
                slots_round = None  # это ход плейбука, а не предложение из записанного раунда
            if not proposal["experiments"] and self.researcher is not self.fallback:
                # Плейбук пуст, но LLM ещё в строю (сбой был разовым) — спрашиваем её снова в следующем раунде.
                continue
            if not proposal["experiments"]:
                self.log("Идеи закончились — переходим к финальной модели")
                break
            total, allowed = len(proposal["experiments"]), state["budget"]["max_experiments"]
            skipped = [{"index": i, "reason": f"лимит раунда: {allowed} эксп."} for i in range(allowed, total)]
            for i, exp in enumerate(proposal["experiments"][:allowed]):
                if not self._can_start_experiment():
                    skipped += [{"index": j, "reason": "не хватило времени до резерва финала"}
                                for j in range(i, min(allowed, total))]
                    break
                hypothesis, raw_spec = str(exp.get("hypothesis", ""))[:500], exp.get("spec") or {}
                # Гипотеза LLM проверяется на модели, которую LLM видела: пока она думала, плейбук мог сменить лучшую.
                seen = state["best"] if researcher is not self.fallback else None
                seen = self._fast_base(seen, raw_spec) or seen
                moved = bool(seen and self.best and self.best["id"] != seen["id"])
                record = self.run_experiment(hypothesis, raw_spec, researcher.name,
                                             base_spec=seen["spec"] if moved else None,
                                             proposal={**origin, "round": slots_round, "index": i, "proposal_index": i} if slots_round else None,
                                             base=seen if moved else None)
                if moved and raw_spec.get("extends_best") and record.get("vs_base", {}).get("confirmed") \
                        and self.best["id"] not in (record["id"], seen["id"]) and self._can_start_experiment():
                    self.run_experiment(f"перенос подтверждённой гипотезы на новую лучшую: {hypothesis}"[:500],
                                        raw_spec, researcher.name, proposal={**origin, "round": slots_round,
                                        "index": i, "proposal_index": i, "transfer": True})
                if "уже проверялась" in record.get("error", "") and researcher is not self.fallback:
                    self._playbook_move("повтор от LLM заменён ходом плейбука")
            if skipped and slots_round:
                self.journal({**origin, "round": slots_round, "skipped": skipped, "outcome": "budget_skipped"})

    # ---------- финал ----------
    # ---------- финал ----------
    def _blend_scores(self, members: list[str], folds=None) -> list[float]:
        out = []
        for i, (_, valid_idx) in enumerate(self.split["folds"]):
            if folds is not None and i not in folds:
                continue
            pred = np.mean([self.fold_preds[m][i] for m in members], axis=0)
            out.append(score(self.task, self.y.iloc[valid_idx], pred))
        return out

    def _greedy(self, candidates: list[str], folds, max_steps: int) -> list[str]:
        """Жадный отбор с повторами (Caruana) по среднему скору на заданных фолдах."""
        maximize = self.task.maximize
        mean = lambda ms: float(np.mean(self._blend_scores(ms, folds)))  # noqa: E731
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
        """Выигрыш на невиденных фолдах принимается, если он положителен в среднем И на ≥ 2/3 фолдов (строго > 0).

        Раньше хватало mean > 0: на 2 временных фолдах по 900 строк ансамбль с выигрышем [0.0, 0.0024] и порог
        0.5008 с [-0.0002, 0.0027] проходили — это шум, на test F1 упал 0.427 -> 0.417 (churn_f1)."""
        g = np.asarray(gains, float)
        return bool(len(g)) and float(g.mean()) > 0 and float((g > 0).mean()) >= 2 / 3

    def select_ensemble(self, max_candidates: int = 10, max_steps: int = 15) -> list[str]:
        """Ансамбль принимается, если он честно обобщается: отбор на одном фолде, проверка на другом.

        Для каждого фолда A: жадный отбор только по A и лучшая одиночная модель по A; обе оцениваются на
        остальных фолдах. Если в среднем ансамбль выигрывает на НЕвиденных фолдах — берём ансамбль,
        отобранный по всем фолдам. Иначе выигрыш — подгонка под валидацию, берём одну модель.
        """
        maximize = self.task.maximize
        ok = [h for h in self.history if h["status"] == "ok" and h["id"] in self.fold_preds]
        ok.sort(key=lambda h: h["score"], reverse=maximize)
        candidates = [h["id"] for h in ok[:max_candidates]]
        # Плюс лучшая модель КАЖДОГО семейства (находка Олега): топ-10 по скору бывает целиком из вариантов одного
        # семейства (десяток Lasso), и смесь линейной модели с бустингом не проверялась вовсе. Лишний кандидат
        # безопасен: ансамбль принимается, только если выигрывает на невиденных фолдах.
        families = set()
        for h in ok:
            family = (h.get("spec") or {}).get("family")
            if family not in families:
                families.add(family)
                if h["id"] not in candidates:
                    candidates.append(h["id"])
        n_folds = len(self.split["folds"])
        if len(candidates) < 2:
            return [self.best["id"]]
        gains = []
        if n_folds >= 2:
            for a in range(n_folds):
                others = [i for i in range(n_folds) if i != a]
                members = self._greedy(candidates, [a], max_steps)
                single = self._greedy(candidates, [a], 0)
                blend_score = float(np.mean(self._blend_scores(members, others)))
                single_score = float(np.mean(self._blend_scores(single, others)))
                gains.append((blend_score - single_score) * (1 if maximize else -1))
        chosen = self._greedy(candidates, None, max_steps)
        single = self._blend_scores([self.best["id"]])
        blend = self._blend_scores(chosen)
        if len(set(chosen)) < 2 or (gains and not self._consistent_gain(gains)):
            self.final_notes.append("Ансамбль не обобщается: выигрыш на невиденных фолдах "
                                    f"{[round(g, 5) for g in gains]} — берём одну модель")
            self.log(self.final_notes[-1])
            return [self.best["id"]]
        self.ensemble_scores = {"single": single, "ensemble": blend, "cross_fold_gains": gains}
        self.final_notes.append(f"Ансамбль: {dict(pd.Series(chosen).value_counts())} — {self.task.metric} "
                                f"{np.mean(single):.5f} → {np.mean(blend):.5f} (по фолдам {[round(v, 5) for v in blend]}); "
                                f"выигрыш на невиденных фолдах {[round(g, 5) for g in gains]}")
        self.log(self.final_notes[-1])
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

    # Бинарные метрики по меткам, у которых оптимальный порог обычно не 0.5 (при дисбалансе — сильно ниже).
    # recall/precision сюда не входят: их максимум вырожден (всё — положительный класс / почти ничего).
    THRESHOLD_METRICS = {"f1", "macro_f1", "weighted_f1", "mcc", "balanced_accuracy", "cohen_kappa"}

    def _binary_threshold(self, members: list[str]) -> float | None:
        """Порог вместо argmax (0.5) для бинарных метрик по меткам, если он честно обобщается: выбор на одном
        фолде, проверка на других. Раньше — только для F1; balanced accuracy / MCC / kappa / macro-F1 при
        дисбалансе оставались с порогом 0.5."""
        from agent_metrics import METRICS

        t = self.task
        if (t.metric not in self.THRESHOLD_METRICS or len(t.classes) != 2 or t.output_mode != "label"
                or len(self.split["folds"]) < 2):
            return None
        classes = [str(c) for c in t.classes]
        pos = classes[1]
        fn = METRICS[t.metric].fn
        folds = []
        for i, (_, valid_idx) in enumerate(self.split["folds"]):
            p = np.mean([self.fold_preds[m][i] for m in members], axis=0)[:, 1].astype(float)
            folds.append((self.y.iloc[valid_idx].astype(str).to_numpy(), p))

        def metric_at(truth, p, thr):
            hit = (p >= thr).astype(float)
            return float(fn(truth, np.c_[1.0 - hit, hit], classes))

        def best_thr(truth, p):
            if t.metric == "f1":
                return self._best_f1_threshold(truth == pos, p)[0]
            grid = np.unique(np.r_[np.quantile(p, np.linspace(0.01, 0.99, 99)), 0.5])
            values = [metric_at(truth, p, g) for g in grid]
            return float(grid[int(np.argmax(values))])

        gains, chosen = [], []
        for a, (truth_a, p_a) in enumerate(folds):
            thr = best_thr(truth_a, p_a)
            chosen.append(thr)
            for b, (truth_b, p_b) in enumerate(folds):
                if b != a:
                    gains.append(metric_at(truth_b, p_b, thr) - metric_at(truth_b, p_b, 0.5))
        thr = float(np.median(chosen))
        if not self._consistent_gain(gains):
            self.log(f"Порог {t.metric} не обобщается (выигрыш на невиденных фолдах {np.round(gains, 4).tolist()}) — оставляем 0.5")
            return None
        self.log(f"Порог {t.metric} для класса {pos}: {thr:.4f} вместо 0.5; выигрыш на невиденных фолдах {np.round(gains, 4).tolist()}")
        return thr

    def _refit(self, record: dict, seconds: float, seed: int):
        spec = record["spec"]
        rows = np.arange(self.n_train)
        if self.feature_scope == "fold":
            X, X_test, cats, notes = self._fold_inputs(spec, rows, rows)
            if notes:
                self.log(f"refit preprocessing: {notes}")
        else:
            feats, cats, target_ops = self._plain_features(spec)
            X, X_test = self._with_target_ops(feats, target_ops, rows)
        n_est = None
        if record.get("best_iteration"):
            scale = self.n_train / max(len(self.split["fit_idx"]), 1)
            n_est = max(50, int(record["best_iteration"] * min(scale, 1.3)))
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
            self.final_notes.append(f"Отбор ансамбля не удался ({exc}); берём одну модель")
            self.log(self.final_notes[-1])
            members = [self.best["id"]]
        counts = pd.Series(members).value_counts()
        # Самые весомые — первыми; при равенстве — лучшая одиночная: на коротком бюджете она терялась из финала.
        order = sorted(counts.index, key=lambda m: (-counts[m], m != self.best["id"]))
        self.final_counts = {str(k): int(v) for k, v in counts.items()}
        try:
            self.threshold = self._binary_threshold(list(members))
        except Exception as exc:
            self.log(f"Подбор порога не удался ({exc}); оставляем argmax")
            self.threshold = None
        n_seeds = max(1, int(os.getenv("AGENT_FINAL_SEEDS", 3)))
        self.log(f"Финал: {order} {self.task.metric}={self.best['score']:.6f} (лучшая одиночная); "
                 f"дообучаем на всём train, до {n_seeds} seed на модель")
        ratio = self.n_train / max(len(self.split["fit_idx"]), 1)
        per_member: dict[str, list] = {m: [] for m in order}
        self.final_refits = []

        def write_blend(note: str) -> None:
            done_ = [m for m in order if per_member[m]]
            preds_ = [np.mean(per_member[m], axis=0) for m in done_]
            blend_ = np.average(np.stack(preds_), axis=0, weights=np.asarray([counts[m] for m in done_], float))
            self.write_submission(blend_, note=f"{note} ({ {m: len(per_member[m]) for m in done_} } seed, весь train)")

        # Сначала — один полный refit и запись пригодного ответа; потом остальные члены и seed по кругу, пока есть время.
        # Сбой или нехватка времени на любом следующем шаге уже не оставляет финал без файла.
        written = False
        for round_ in range(n_seeds):
            for exp_id in order:
                record = by_id[exp_id]
                need = record["seconds"] / len(self.split["folds"]) * ratio * 1.3 + 5
                if any(per_member.values()) and self.remaining - 10 < need:
                    self.final_refits.append({"member": exp_id, "seed": self.seed + round_, "status": "skipped_no_time",
                                              "need_seconds": round(need, 1)})
                    continue
                started = time.time()
                try:
                    pred, n_est = self._refit(record, seconds=max(20.0, self.remaining - 10), seed=self.seed + round_)
                    per_member[exp_id].append(pred)
                    self.final_refits.append({"member": exp_id, "seed": self.seed + round_, "status": "ok",
                                              "seconds": round(time.time() - started, 1), "n_estimators": n_est})
                    self.log(f"  дообучена {exp_id} seed={self.seed + round_} ({n_est} итераций)")
                    if not written:
                        write_blend("final-first")
                        written = True
                except Exception as exc:
                    self.final_refits.append({"member": exp_id, "seed": self.seed + round_, "status": "error",
                                              "error": str(exc)[:200]})
                    self.log(f"  дообучение {exp_id} seed={self.seed + round_} не удалось: {exc}")
            if written and round_ < n_seeds - 1:
                write_blend(f"final-round{round_ + 1}")
        done = [m for m in order if per_member[m]]
        if done:
            preds = [np.mean(per_member[m], axis=0) for m in done]
            weights = np.asarray([counts[m] for m in done], float)
            blend = np.average(np.stack(preds), axis=0, weights=weights)
            seeds_used = {m: len(per_member[m]) for m in done}
            for fit in self.final_refits:  # вес строки финала (из ветки Раковского): доля члена / число его seed
                if fit.get("status") == "ok" and fit["member"] in seeds_used:
                    fit["weight"] = float(counts[fit["member"]] / weights.sum() / seeds_used[fit["member"]])
            self.finalist_fold_scores = self._blend_scores([m for m in members if m in done])
            self.write_submission(blend, note=f"final ({seeds_used} seed, весь train)")
            if self.threshold is not None:
                self.final_notes.append(f"Порог положительного класса: {self.threshold:.5f}")
            self.final_notes.append(f"Дообучено на всём train, seed на модель: {seeds_used}")
        else:
            self.final_notes.append("Финальное дообучение не удалось; остаётся safety-submission")
            self.log("Финальное дообучение не удалось; остаётся safety-submission")
        order = done
        self.final_members = order

    def _sample_order(self, out: pd.DataFrame, id_col: str) -> pd.DataFrame:
        """Строки — в порядке sample_submission (условие финала), а не test: порядок может различаться."""
        if not self.task.sample_path or not self.task.id_col:
            return out
        if not hasattr(self, "_sample_ids"):
            try:
                self._sample_ids = pd.read_csv(self.task.sample_path, usecols=[id_col], dtype=str)[id_col]
            except Exception:
                self._sample_ids = None
        ids = self._sample_ids
        if ids is None or len(ids) != len(out):
            return out
        key = out[id_col].astype(str)
        if not key.is_unique or not ids.is_unique or set(key) != set(ids):
            return out
        pos = pd.Series(np.arange(len(out)), index=key.to_numpy())
        return out.iloc[pos.loc[ids.to_numpy()].to_numpy()].reset_index(drop=True)

    def write_submission(self, pred, note: str, fit_y=None) -> None:
        t = self.task
        columns = list(pd.read_csv(t.sample_path, nrows=0).columns) if t.sample_path else [t.id_col, t.target]
        ids = self.test[t.id_col].to_numpy() if t.id_col else np.arange(len(self.test))
        # Колонки — по именам, а не по позициям: sample бывает [target, id] или с лишними колонками.
        id_name = t.id_col if t.id_col in columns else columns[0]
        rest = [c for c in columns if c != id_name]
        if t.output_mode == "proba_multi":
            proba = np.asarray(pred, float)
            by_name = {str(c): j for j, c in enumerate(t.classes)}
            out = pd.DataFrame({id_name: ids, **{c: proba[:, by_name[str(c)]] for c in rest if str(c) in by_name}})
        else:
            if t.task_type == "regression":
                # Жёсткий клип к [min, max] train портил экстраполяцию линейной модели: одна точка test за
                # диапазоном train дала RMSE 25.9 вместо 21.1. Деревья за диапазон и так не выходят — клип
                # оставлен только как защита от взрыва прогноза (±50% диапазона; 0 — для неотрицательного таргета).
                y = pd.to_numeric(self.y if fit_y is None else fit_y, errors="coerce").astype(float)
                span = float(y.max() - y.min()) or 1.0
                lo = 0.0 if y.min() >= 0 else y.min() - 0.5 * span
                values = np.clip(np.asarray(pred, float), lo, y.max() + 0.5 * span)
            elif t.output_mode == "proba":
                values = np.asarray(pred)[:, 1]
            elif getattr(self, "threshold", None) is not None:
                values = np.asarray(t.classes, dtype=object)[(np.asarray(pred)[:, 1] >= self.threshold).astype(int)]
            else:
                from agent_metrics import decode_labels

                labels = decode_labels(t.metric, np.asarray(pred), [str(c) for c in t.classes])
                by_str = {str(c): c for c in t.classes}
                values = np.asarray([by_str[v] for v in labels], dtype=object)
            target_name = t.target if t.target in rest else (rest[0] if rest else t.target)
            out = pd.DataFrame({id_name: ids, target_name: values})
        if len(out) != len(self.test) or out.isna().any().any():
            raise ValueError("некорректные предсказания для submission")
        out = self._sample_order(out, id_name)
        extra = [c for c in columns if c not in out.columns]
        if extra:  # лишние колонки sample (комментарий, вес) — как в sample, порядок колонок — как в sample
            try:
                sample = pd.read_csv(t.sample_path, usecols=[id_name] + extra, dtype=str, keep_default_na=False)
                same = len(sample) == len(out) and (sample[id_name].to_numpy() == out[id_name].astype(str).to_numpy()).all()
            except Exception:  # noqa: BLE001
                same = False
            for c in extra:
                out[c] = sample[c].to_numpy() if same else ""
        out = out[[c for c in columns if c in out.columns] + [c for c in out.columns if c not in columns]]
        tmp = self.submission_path.with_suffix(".tmp")
        out.to_csv(tmp, index=False)
        os.replace(tmp, self.submission_path)
        for extra in self.extra_submission_paths:
            try:
                tmp_extra = extra.with_suffix(".tmp")
                out.to_csv(tmp_extra, index=False)
                os.replace(tmp_extra, extra)
            except OSError as exc:
                self.log(f"Копия submission в {extra} не записана: {exc}")
        self.log(f"submission.csv записан: {note}")

    def run(self) -> dict:
        self.setup()
        try:
            self.research()
        except Exception as exc:
            self.log(f"Цикл исследования прерван: {exc}")
        self.finalize()
        report = {"task": self.task.summary(), "validation": self.split["note"], "shift": self.shift,
                  "spec_mode": self.spec_mode or "legacy", "fold_fingerprint": self.fold_fingerprint,
                  "settings": {"seed": self.seed, "n_jobs": self.n_jobs, "n_folds": self.n_folds,
                               "time_budget": self.time_budget, "max_total_tokens": self.llm.max_total_tokens if self.llm else None,
                               "model": self.llm.model if self.llm else None, "provider": self.llm.provider if self.llm else None,
                               "prompt_chars": int(os.getenv("AGENT_PROMPT_CHARS", 36000)), "num_ctx": self.llm.num_ctx if self.llm else None},
                  "finalist_fold_scores": getattr(self, "finalist_fold_scores", self.best["fold_scores"]),
                  "final_members": getattr(self, "final_members", None),
                  "ensemble_scores": getattr(self, "ensemble_scores", None),
                  "final_notes": self.final_notes, "final_counts": self.final_counts,
                  "best": {k: v for k, v in (self.best or {}).items() if k != "diagnostics"},
                  # лидер (принят с учётом шума и допуска) и лучший по среднему CV могут различаться — оба поля
                  "best_cv_candidate": self._best_cv_candidate(),
                  "feature_scope": self.feature_scope, "prior_validation": self.prior_validation,
                  "final_refits": getattr(self, "final_refits", []),
                  "experiments": len(self.history), "elapsed_seconds": round(self.elapsed, 1),
                  "mode": "multi-agent" if self.multi_agent and self.multi_report else "single",
                  "stages": {"memory": self.use_memory, "review": self.use_review, "author": self.use_author},
                  "hypothesis_memory": self.memory.summary() if self.memory is not None else None,
                  "multi_agent": self.multi_report,
                  "llm": {"model": self.llm.model, "calls": self.llm.calls, "tokens": self.llm.used_tokens,
                          "cost_rub": round(self.llm.cost, 2)} if self.llm else None,
                  "submission": str(self.submission_path), "run_dir": str(self.run_dir)}
        (self.run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if self.llm:
            try:  # submission уже записан: сбой отчёта ничего не портит
                self.log(f"Отчёт о решениях LLM: {write_llm_report(self.run_dir)}")
            except Exception as exc:
                self.log(f"Отчёт о решениях LLM не собран: {exc}")
        self.log(f"Готово за {self.elapsed:.0f}s: лучший {report['best'].get('id')} = {report['best'].get('score')}")
        return report
