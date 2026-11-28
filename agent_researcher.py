"""Исследователь: предлагает следующие эксперименты.

LLMResearcher — основной: видит диагностику ошибок и историю, пишет гипотезы.
OfflineResearcher — эвристический плейбук: работает без LLM (разработка, сбой API)
и задаёт нижнюю планку, которую LLM должна обгонять.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import uuid
import json
import os
import re
from pathlib import Path
import time
from typing import get_args

import numpy as np

from agent_context import ContextOverflow, Meter, build_context, default_prompt_chars, limits, retry_messages, role_order
from agent_features import OPS_DOC, TARGET_OPS_DOC
from agent_llm import LLM, LLMError, extract_json
from agent_models import valid_params
from agent_schemas import ExperimentSpec, Family, Proposal, ValidationError, format_validation_error, proposal_json_schema

def normalize_spec(spec: dict, task, best_spec: dict | None) -> dict:
    """Спецификация от LLM/плейбука -> проверенный словарь. Ошибки -> ValueError с понятным текстом.

    Проверку делает pydantic-схема ExperimentSpec (schemas.py); здесь — только слияние с лучшей
    моделью (extends_best / remove_features) и выбор полей под тип задачи.
    """
    if not isinstance(spec, dict):
        raise ValueError("spec должен быть объектом")
    if spec.get("extends_best") and best_spec:
        base = copy.deepcopy(best_spec)
        base["params"] = {**base.get("params", {}), **(spec.get("params") or {})}
        removed = [json.dumps(op, sort_keys=True) for op in spec.get("remove_features") or [] if isinstance(op, dict)]
        kept = [op for op in base.get("features", []) if json.dumps(op, sort_keys=True) not in removed]
        base["features"] = kept + list(spec.get("features") or [])
        for key in ("family", "target_transform", "class_weight", "early_stopping_rounds", "offset", "target_clip",
                    "noise_filter"):
            if key in spec:
                base[key] = spec[key]
        if spec.get("family") and spec["family"] != best_spec.get("family"):
            base["params"] = dict(spec.get("params") or {})
        spec = base
    if spec.get("target_transform") == "gamma" and spec.get("family", "lightgbm") != "lightgbm":
        spec = {**spec, "target_transform": "log1p"}  # gamma есть только у LightGBM; ближайшая замена
    if any(isinstance(op, dict) and op.get("op") == "custom" for op in spec.get("features") or []):
        raise ValueError("custom transform(df) has no fold-isolated fit/transform contract")
    try:
        checked = ExperimentSpec.model_validate(spec)
    except ValidationError as exc:
        raise ValueError(f"spec не прошёл проверку: {format_validation_error(exc)}") from None
    unknown = [k for k in checked.params if k not in valid_params(checked.family)]
    if unknown:
        hints = {k: difflib.get_close_matches(k, sorted(valid_params(checked.family)), n=2) for k in unknown}
        raise ValueError(f"неизвестные параметры для {checked.family}: "
                         + "; ".join(f"{k} (возможно {', '.join(v)})" if v else k for k, v in hints.items()))
    features = [op.model_dump() for op in checked.features]
    target = getattr(task, "target", None)
    for op in features:  # таргет как столбец признака: LLM писала target_lag cols=['cnt'] — это не ключ сущности
        used = [c for key in ("cols", "by") for c in (op.get(key) or []) if isinstance(c, str)]
        used += [c for pair in op.get("pairs") or [] for c in pair if isinstance(c, str)]
        if target and target in used:
            raise ValueError(f"{op['op']}: '{target}' — это таргет, его нет среди признаков. target_lag/target_encode "
                             "принимают КЛЮЧ сущности (столбцы, которые повторяются в train и test, например найденный "
                             "entity_key), а не таргет; лаги таргета хост считает сам")
    out = {"family": checked.family, "params": _canonical_params(checked.family, checked.params, task),
           "features": features}
    if task.task_type == "regression":
        out["target_transform"] = checked.target_transform
        if checked.offset != "none":
            if not any(op["op"] in TARGET_OPS_DOC for op in features):
                # без lag_*/te_* «поправка к прошлому значению» вырождается в центрирование на медиане train —
                # так в 3-ч тесте на Bike Sharing победил exp_1247 с обещанными, но не созданными лагами
                raise ValueError("offset=lag требует target_lag или target_encode в features (иначе это просто "
                                 "вычитание медианы, а не поправка к прошлому значению сущности)")
            out["offset"] = checked.offset
    else:
        out["class_weight"] = checked.class_weight
    if checked.noise_filter != "none":
        out["noise_filter"] = checked.noise_filter
    if checked.target_clip != "none" and task.task_type == "regression":
        out["target_clip"] = checked.target_clip
    if checked.early_stopping_rounds is not None and checked.early_stopping_rounds != 100:
        out["early_stopping_rounds"] = checked.early_stopping_rounds
    return out


def _canonical_params(family: str, params: dict, task) -> dict:
    """Явный дефолт = отсутствие параметра: иначе {'l2_leaf_reg': 3} и {} — «разные» опыты с одинаковой моделью."""
    from agent_models import DEFAULTS

    defaults = dict(DEFAULTS.get(family, {}))
    if family == "linear":  # alpha — только регрессия, C — только классификация
        keep = {"alpha", "penalty", "power", "l1_alpha", "quadratic"} if task.task_type == "regression" else {"C", "power", "quadratic"}
        params = {k: v for k, v in params.items() if k in keep}
    implicit = {"catboost": {"l2_leaf_reg": 3, "random_strength": 1}, "lightgbm": {"min_child_weight": 1e-3},
                "xgboost": {"reg_lambda": 1.0, "gamma": 0.0}}.get(family, {})
    out = {}
    for k, v in sorted(params.items()):
        ref = defaults.get(k, implicit.get(k))
        same = ref is not None and (ref == v or (isinstance(v, (int, float)) and isinstance(ref, (int, float))
                                                  and not isinstance(v, bool) and float(v) == float(ref)))
        if not same:
            out[k] = v
    return out


_PLAYBOOK_CACHE: dict = {}


def _playbook(task_type: str | None) -> str:
    """Плейбуки (agent_playbooks.PLAYBOOKS: общий + под тип задачи): набор приёмов предобработки —
    LLM выбирает из них гипотезы вместо перебора гиперпараметров."""
    key = task_type or "common"
    if key not in _PLAYBOOK_CACHE:
        from agent_playbooks import PLAYBOOKS
        parts = [PLAYBOOKS[n] for n in dict.fromkeys(("common", task_type)) if n in PLAYBOOKS]
        limit = int(os.getenv("AGENT_PLAYBOOK_CHARS", 7000))
        _PLAYBOOK_CACHE[key] = ("\n\n# Плейбук приёмов под эту задачу\n" + "\n\n".join(parts))[:limit] if parts else ""
    return _PLAYBOOK_CACHE[key]


SYSTEM_PROMPT = """Ты — ведущий ML-исследователь в автономном агенте для табличных задач.
Хост сам обучает модели, сам считает метрику на СВОЕЙ валидации и сам выбирает лучшую — ты не видишь меток валидации и не можешь «объявить» скор.
Твоя работа — цикл AutoResearch: посмотреть, ПОЧЕМУ текущая лучшая модель ошибается (диагностика ниже), сформулировать проверяемые гипотезы и описать эксперименты.

Как думать:
- Сначала прочитай host_findings: это факты, которые хост уже проверил (схема валидации, ключи сущностей, сдвиг).
- Начинай с диагностики: какие сегменты/классы дают основную ошибку, есть ли смещение (mean_residual), недопрогноз хвостов, путаница классов, переобучение (train_part_score vs valid_score), сдвиг train/test.
- Каждая гипотеза должна опираться на конкретный факт из диагностики или профиля и менять ОДНУ понятную вещь относительно лучшей модели (признаки ИЛИ модель ИЛИ таргет ИЛИ веса). Так результат интерпретируем.
- Не повторяй уже проверенные спецификации: полный список проверенного — already_tried (семейство|таргет|операции|параметры => скор). Повтор отклоняется без обучения и тратит раунд. Если гипотеза не подтвердилась — учти это, не долби одно направление; после нескольких неудач меняй тип хода (признаки ↔ семейство ↔ таргет ↔ веса).
- Гипотеза должна совпадать со spec: обещаешь лаги — добавь target_lag по ключу сущности; обещаешь log1p — поставь target_transform. Поле applied в истории показывает, что реально изменилось.
- Признаки, сильно отличающиеся между train и test (adversarial check), могут вредить — проверяй их удаление.
- Не используй id и не пытайся восстановить таргет из test.

Формат спецификации эксперимента (spec):
{
  "family": "lightgbm" | "catboost" | "xgboost" | "histgb" | "extratrees" | "linear",  (histgb — sklearn HistGradientBoosting: learning_rate, max_leaf_nodes, min_samples_leaf, l2_regularization, max_depth, loss)
  "params": {гиперпараметры семейства; число деревьев подбирается early stopping, n_jobs/seed задаёт хост},
  "target_transform": "none" | "log1p" | "sqrt" | "gamma",  (только регрессия; gamma — LightGBM с objective=gamma: прогноз среднего, а не медианы, для положительного скошенного таргета; только при таргете > 0)
  "offset": "none" | "lag",  (только регрессия) — "lag": модель учит поправку к прошлому значению той же сущности (lag_* от target_lag, если пусто — te_* от target_encode); ТРЕБУЕТ target_lag/target_encode в features, иначе отклоняется
  "class_weight": "none" | "balanced" | "sqrt_balanced",   (только классификация)
  "early_stopping_rounds": 20..1000 — терпение early stopping (по умолчанию 100; больше — для медленного learning_rate),
  "target_clip": "none" | "q995" | "q99",  (регрессия) — обрезать выбросы таргета ТОЛЬКО при обучении (квантили обучающей части)
  "noise_filter": "none" | "drop2" | "drop5" — убрать из обучения 2 или 5 процентов строк, чья метка противоречит остальным данным
      (out-of-fold быстрая модель); валидация хоста по нетронутым меткам покажет, был ли шум,
  "features": [операции признаков, применяются по порядку],
  "extends_best": true,  — взять спецификацию лучшей модели и ДОБАВИТЬ твои features / заменить указанные поля
  "remove_features": [операции лучшей модели, которые надо убрать]  (только вместе с extends_best)
}
Не повторяй в features операции, которые уже есть в лучшей модели — они и так сохраняются.
Операции признаков:
%s

Ответ — ТОЛЬКО JSON без пояснений вокруг:
{
  "analysis": "2-5 предложений: что говорит диагностика о причинах ошибок",
  "experiments": [
    {"hypothesis": "что меняем и почему (со ссылкой на факт)", "expected": "какой эффект ожидаем", "spec": {...}}
  ],
  "stop": false
}
Число экспериментов — не больше max_experiments из budget. "stop": true — только если идеи исчерпаны.
Пиши analysis и hypothesis по-русски.""" % "\n".join(f"- {v}" for v in {**OPS_DOC, **TARGET_OPS_DOC}.values())


_TARGET_OPS_NEUTRAL = {
    "target_encode": '{"op":"target_encode","cols":["a","b"],"smoothing":5} — средний таргет группы и число её строк; хост считает out-of-fold.',
    "target_lag": '{"op":"target_lag","cols":["a","b"]} — таргет сущности в последнем предыдущем периоде; только при временной валидации.',
}
_EXPLICIT_OPS = dict(OPS_DOC)
_EXPLICIT_OPS["log1p"] = '{"op":"log1p","cols":[...]} — sign(x)*log1p(abs(x))'
SPEC_SYSTEM_PROMPT = """Ты — исследователь табличных моделей. Предложи проверяемые эксперименты, опираясь на переданный контекст. Хост сам обучает модели и считает метрики. Сформулируй гипотезы с опорой на факты задачи, ошибки модели или результаты прошлых опытов.
Подсказки, если они есть, дают примеры проверок. Ты можешь развивать собственные гипотезы и выбирать любые доступные операции и семейства моделей.
Если бюджет позволяет несколько опытов, выбирай гипотезы о разных причинах ошибок. Учитывай already_tried и уточняй, что именно проверяет каждый опыт.

Формат спецификации эксперимента:
{"family":"%s","params":{},"target_transform":"none|log1p|sqrt|gamma","offset":"none|lag","class_weight":"none|balanced|sqrt_balanced","early_stopping_rounds":20..1000,"features":[...],"extends_best":true,"remove_features":[...]}
target_transform и offset применяются только в регрессии; class_weight — только в классификации. gamma разрешён только для LightGBM-регрессии с положительным таргетом. Число деревьев, потоки и seed задаёт хост.
offset=lag задаёт поправку к прошлому значению сущности и требует target_lag или target_encode в features. extends_best=true копирует лучшую спецификацию, затем объединяет params, заменяет перечисленные поля и добавляет новые features. remove_features указывается только вместе с extends_best и удаляет операции из копии лучшей спецификации.
Не используй идентификаторы строк и не пытайся восстановить таргет из test.
Операции признаков:
%s

Ответ — только JSON без пояснений:
{"analysis":"...","experiments":[{"hypothesis":"...","expected":"...","spec":{}}],"stop":false}
Учитывай max_experiments из budget. Пиши analysis и hypothesis по-русски.""" % (
    "|".join(get_args(Family)),
    "\n".join(f"- {v}" for v in {**_EXPLICIT_OPS, **_TARGET_OPS_NEUTRAL}.values()),
)


def _compact_profile(profile: dict, limit: int = 80) -> dict:
    """Профиль в одну строку на признак — промпт должен влезать в контекст небольшой модели."""
    lines = []
    for name, info in list(profile.get("features", {}).items())[:limit]:
        parts = [info["dtype"], f"nuniq={info['nunique']}"]
        if info.get("missing_train") or info.get("missing_test"):
            parts.append(f"miss={info['missing_train']:.2f}/{info['missing_test']:.2f}")
        if info.get("unseen_in_test_share"):
            parts.append(f"unseen_in_test={info['unseen_in_test_share']:.2f}")
        if info.get("min") is not None:
            parts.append(f"range=[{info['min']:.4g}, {info['max']:.4g}]")
        if info.get("zeros_share", 0) > 0.05:
            parts.append(f"zeros={info['zeros_share']:.2f}")
        if info.get("description"):
            parts.append(info["description"][:70])
        lines.append(f"{name}: " + "; ".join(parts))
    rest = {k: v for k, v in profile.items() if k != "features"}
    return {**rest, "features (dtype; nunique; missing train/test; ...)": lines}


def _compact_history(history: list[dict], maximize: bool, best_n: int = 6, recent_n: int = 10) -> list[dict]:
    """В промпт — лучшие и последние опыты, а не всё подряд: за час набирается 200+ опытов."""
    ok = [h for h in history if h.get("status") == "ok" and h.get("score") is not None]
    top = sorted(ok, key=lambda h: h["score"], reverse=maximize)[:best_n]
    recent = history[-recent_n:]
    keep = {id(h) for h in top + recent}
    out = []
    for h in [h for h in history if id(h) in keep]:
        item = {k: h.get(k) for k in ("id", "hypothesis", "status", "score", "delta_vs_best", "verdict", "applied")
                if h.get(k) is not None}
        if h.get("spec"):
            item["spec"] = h["spec"]
        if h.get("error"):
            item["error"] = h["error"][:300]
        out.append(item)
    return out


def _tried_summary(history: list[dict], limit: int = 60) -> list[str]:
    """Все проверенные направления одной строкой каждое (без повторов) — чтобы LLM не предлагала их снова.
    В 3-ч тесте 58% предложений LLM были точными повторами: она видела только лучшие и последние опыты."""
    seen, out = set(), []
    for h in reversed(history):
        spec = h.get("spec")
        if not spec:
            continue
        ops = ",".join(sorted({o.get("op", "?") + ("(" + ",".join(map(str, o.get("cols", [])))[:30] + ")" if o.get("cols") else "")
                               for o in spec.get("features", [])}))
        params = ",".join(f"{k}={v}" for k, v in sorted(spec.get("params", {}).items()))
        line = (f"{spec.get('family')}|{spec.get('target_transform', spec.get('class_weight', ''))}"
                f"{'|offset=' + spec['offset'] if spec.get('offset') else ''}|{ops}|{params}")
        if line in seen:
            continue
        seen.add(line)
        score = h.get("score")
        out.append(f"{line} => {score if score is not None else (h.get('error') or 'error')[:40]}")
        if len(out) >= limit:
            break
    return out


# Ответ провайдера «запрос длиннее окна модели» (OpenAI-совместимые API и vLLM пишут по-разному)
_CONTEXT_ERROR = re.compile(r"context[ _-]?(length|window)|maximum context|too (long|many tokens)|"
                            r"exceeds? .{0,40}(context|token)|prompt is too long|max_model_len", re.I)


class LLMResearcher:
    name = "llm"

    def __init__(self, llm: LLM, log, run_dir=None, spec_mode=None, seed=42):
        if spec_mode not in {None, "minimal", "signal", "mixed"}:
            raise ValueError("spec_mode must be one of: None, 'minimal', 'signal', 'mixed'")
        self.llm = llm
        self.log = log
        self.run_dir = run_dir
        self.spec_mode = spec_mode
        self.seed = seed
        self.call_no = 0
        self.round_calls = []
        # --- сборка контекста по ролям (ветка context_memory): используется при spec_mode=None (--spec-mode legacy)
        self.meter = Meter()  # оценка токенов, калибруется по prompt_tokens провайдера
        self.roles = role_order()  # data / model по очереди (AGENT_LLM_ROLES)
        self.round_no = 0
        self.last_role: str | None = None
        self.last_context: dict | None = None  # диагностика сборки последнего запроса
        # лимит запроса: 72 тыс. символов для API, 36 тыс. для Ollama; уменьшается, если провайдер скажет,
        # что запрос не влез в окно модели
        self.prompt_chars = default_prompt_chars(getattr(llm, "provider", None))

    def _base_payload(self, state):
        payload = {
            "host_findings": state.get("host_findings", []),
            "task": state["task"], "task_description": state["description"][:4000],
            "data_profile": _compact_profile(state["profile"]), "validation": state["validation"],
            "train_test_shift": state["shift"], "allowed_params": state.get("allowed_params", {}),
            "knowledge": state.get("knowledge", {}),
            "history": _compact_history(state["history"], state["task"]["maximize"]),
            "history_note": f"показаны лучшие и последние опыты из {len(state['history'])}; applied — что опыт "
                            "РЕАЛЬНО изменил (если там nothing/0 новых столбцов — гипотеза не была проверена)",
            "already_tried": _tried_summary(state["history"]),
            "best": copy.deepcopy(state["best"]), "budget": state["budget"],
            "previous_errors": state.get("errors", [])[-3:],
        }
        if self.spec_mode:
            payload.pop("knowledge")
            cleaning = payload["data_profile"].get("automatic_cleaning")
            if isinstance(cleaning, dict) and cleaning.get("notes"):
                payload["data_profile"]["automatic_cleaning"] = {
                    **cleaning, "notes": [note.partition(" — возможна ошибка ввода")[0] for note in cleaning["notes"]]}

            diagnostics = (payload["best"] or {}).get("diagnostics", {})
            diagnostics.get("fit_vs_valid", {}).pop("note", None)
        return payload

    @staticmethod
    def _fit_prompt(payload: dict, state: dict) -> str:
        """Промпт должен влезать в контекст (у Ollama 16k токенов, ~0.33 токена на символ).
        Урезаем по очереди: историю, детали диагностики, описание задачи, профиль."""
        limit = int(state.get("prompt_chars") or os.getenv("AGENT_PROMPT_CHARS") or 36000) - len(SYSTEM_PROMPT) - len(_playbook(state["task"].get("task_type")))
        dump = lambda: json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))  # noqa: E731
        maximize = state["task"]["maximize"]
        steps = [
            lambda: payload.update(already_tried=_tried_summary(state["history"], limit=30)),
            lambda: payload.update(history=_compact_history(state["history"], maximize, best_n=4, recent_n=6)),
            lambda: payload["best"] and payload["best"].get("diagnostics", {}).pop("largest_errors", None),
            lambda: payload.update(task_description=state["description"][:1500]),
            lambda: payload["best"] and payload["best"].get("diagnostics", {}).pop("error_by_target_decile", None),
            lambda: payload.update(history=_compact_history(state["history"], maximize, best_n=3, recent_n=3)),
            lambda: payload.update(data_profile=_compact_profile(state["profile"], limit=25)),
        ]
        text = dump()
        for step in steps:
            if len(text) <= limit:
                break
            step()
            text = dump()
        return text

    def _selected_hints(self, state: dict, variant: str) -> list[dict]:
        if variant != "signal":
            return []
        from agent_knowledge import select_hints
        return list(select_hints(state, "llm") or [])

    @staticmethod
    def _hint_text(hints: list[dict]) -> str:
        if not hints:
            return ""
        return "\nHINTS (facts and candidate experiments):\n" + json.dumps(
            hints, ensure_ascii=False, default=str, separators=(",", ":"))

    @staticmethod
    def _capped_messages(base: dict, hints: list[dict], state: dict, system: str,
                         repair: str | None = None, previous: str | None = None):
        """Compact the base without slicing JSON, then append only whole hints that fit."""
        limit = int(os.getenv("AGENT_PROMPT_CHARS", 36000))
        compact = copy.deepcopy(base)
        maximize = state["task"]["maximize"]
        steps = [
            lambda: compact.update(history=_compact_history(state["history"], maximize, best_n=4, recent_n=6)),
            lambda: compact["best"] and compact["best"].get("diagnostics", {}).pop("largest_errors", None),
            lambda: compact.update(task_description=state["description"][:1500]),
            lambda: compact["best"] and compact["best"].get("diagnostics", {}).pop("error_by_target_decile", None),
            lambda: compact.update(history=_compact_history(state["history"], maximize, best_n=3, recent_n=3)),
            lambda: compact.update(data_profile=_compact_profile(state["profile"], limit=25)),
        ]
        base_text = json.dumps(compact, ensure_ascii=False, default=str, separators=(",", ":"))
        repair_messages = [] if repair is None else [
            {"role": "assistant", "content": previous or ""}, {"role": "user", "content": repair}]

        def total(base_content, selected):
            hint_text = LLMResearcher._hint_text(selected)
            return len(system) + len(base_content) + len(hint_text) + sum(len(m["content"]) for m in repair_messages)

        for step in steps:
            if total(base_text, []) <= limit:
                break
            step()
            base_text = json.dumps(compact, ensure_ascii=False, default=str, separators=(",", ":"))
        if total(base_text, []) > limit:
            overflow_messages = [{"role": "system", "content": system},
                                 {"role": "user", "content": base_text}] + repair_messages
            return overflow_messages, [], {"limit": limit, "minimum_chars": total(base_text, [])}

        # Fit complete hint records only after the full factual base is guaranteed to fit.
        sent_hints = []
        for hint in hints:
            if total(base_text, sent_hints + [hint]) <= limit:
                sent_hints.append(hint)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": base_text + LLMResearcher._hint_text(sent_hints)}] + repair_messages
        return messages, sent_hints, None

    def _record(self, started, messages, **extra) -> None:
        """Запись вызова в прежнем формате llm_calls.jsonl — её использует RoleResearcher (--multi-agent).
        Одиночный исследователь пишет вызовы через _call_record/_write_call (режимы подсказок)."""
        self._write_call({"call": self.call_no, "seconds": round(time.time() - started, 1),
                          "prompt_chars": sum(len(m["content"]) for m in messages),
                          "prompt_tokens": self.llm.last_prompt_tokens, "reasoning": self.llm.last_reasoning,
                          "finish_reason": self.llm.last_finish, "note": self.llm.last_note,
                          "request": messages[-1]["content"], **extra})

    def _write_call(self, record: dict) -> None:
        if self.run_dir is None:
            return
        with open(self.run_dir / "llm_calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _resolve_variant(self) -> str:
        if self.spec_mode in {"minimal", "signal"}:
            return self.spec_mode
        if self.spec_mode == "mixed":
            if not hasattr(self, "_mixed_next"):
                self._mixed_next = "signal" if hashlib.sha256(f"{self.seed}:llm".encode()).digest()[0] % 2 == 0 else "minimal"
            variant = self._mixed_next
            self._mixed_next = "minimal" if variant == "signal" else "signal"
            return variant
        return "legacy"

    def propose(self, state: dict) -> dict:
        """Два способа собрать запрос одиночного исследователя:
        - spec_mode minimal/signal/mixed (по умолчанию mixed) — подсказки и запись запросов (ветка Раковского);
        - spec_mode=None (--spec-mode legacy) — контекст по ролям data/model с бюджетом блоками (ветка context_memory);
          AGENT_CONTEXT=legacy внутри него — самая старая сборка.
        Режим --multi-agent этот метод не использует: у ролей свой RoleResearcher."""
        if self.spec_mode is None:
            return self._propose_context(state)
        return self._propose_spec(state)

    def _chat(self, messages, context: dict | None = None):
        started = time.time()
        self.call_no += 1
        self.round_calls.append(self.call_no)
        extra = {"context": context} if context is not None else {}
        try:
            text = self.llm.chat(messages, schema=proposal_json_schema())
        except Exception as exc:
            self._record(started, messages, response="", error=f"{type(exc).__name__}: {exc}"[:500], **extra)
            raise
        # Сверка оценки размера с фактом провайдера (usage.prompt_tokens / prompt_eval_count)
        check = self.meter.observe(sum(len(m["content"]) for m in messages), self.llm.last_prompt_tokens)
        if check is not None:
            extra["prompt_size_check"] = check
        self._record(started, messages, response=text, **extra)
        self.log(f"LLM ответила за {time.time() - started:.0f}s (prompt ~{self.llm.last_prompt_tokens} токенов; "
                 f"потрачено {self.llm.cost:.2f} ₽ из {self.llm.max_cost:.0f})")
        return text

    def _legacy_content(self, state: dict) -> str:
        """Прежняя сборка (AGENT_CONTEXT=legacy): лучшие и последние опыты, сокращение по очереди."""
        payload = {
            "host_findings": state.get("host_findings", []),
            "task": state["task"], "task_description": state["description"][:4000],
            "data_profile": _compact_profile(state["profile"]), "validation": state["validation"],
            "train_test_shift": state["shift"], "allowed_params": state.get("allowed_params", {}),
            "knowledge": state.get("knowledge", {}),
            "history": _compact_history(state["history"], state["task"]["maximize"]),
            "history_note": f"показаны лучшие и последние опыты из {len(state['history'])}; applied — что опыт "
                            "РЕАЛЬНО изменил (если там nothing/0 новых столбцов — гипотеза не была проверена)",
            "already_tried": _tried_summary(state["history"]),
            "best": copy.deepcopy(state["best"]), "budget": state["budget"],
            "previous_errors": state.get("errors", [])[-3:],
        }
        return self._fit_prompt(payload, state)

    def _save_state(self, state: dict) -> None:
        """Последнее состояние, по которому собирался запрос: для сравнения сборок (scripts/compare_context.py)."""
        if self.run_dir is None or os.getenv("AGENT_SAVE_LLM_STATE", "1") == "0":
            return
        try:
            safe = {k: v for k, v in state.items() if k != "seen_specs"}
            (self.run_dir / "llm_state_last.json").write_text(
                json.dumps(safe, ensure_ascii=False, default=str), encoding="utf-8")
        except Exception:  # noqa: BLE001 — диагностика не должна ломать раунд
            pass

    def _record_overflow(self, diag: dict, reason: str) -> None:
        if self.run_dir is None:
            return
        with open(self.run_dir / "llm_calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"call": None, "skipped": True, "error": f"ContextOverflow: {reason}"[:500],
                                "context": diag}, ensure_ascii=False, default=str) + "\n")

    def _propose_context(self, state: dict) -> dict:
        """Сборка контекста по ролям data/model с бюджетом блоками (ветка context_memory)."""
        self.round_calls = []
        system = SYSTEM_PROMPT + _playbook(state["task"].get("task_type"))
        self._save_state(state)
        if os.getenv("AGENT_CONTEXT", "roles") == "legacy":
            content = self._legacy_content(state)
            diag = {"role": "legacy", "total_chars": len(system) + len(content)}
        else:
            role = self.roles[self.round_no % len(self.roles)]
            self.round_no += 1
            try:
                content, diag = build_context(state, role, system, self.meter, total_chars=self.prompt_chars)
            except ContextOverflow as exc:
                # обязательный минимум не влезает: причину — в журнал вызовов, раунд — offline-плейбуку
                self._record_overflow(getattr(exc, "diagnostics", {}), str(exc))
                self.log(f"LLM не спрашиваем: {exc}")
                raise
        self.last_role, self.last_context = diag.get("role"), diag
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        try:
            text = self._chat(messages, context=diag)
        except LLMError as exc:
            # Запрос не влез в окно модели (HTTP 400 «context length»): лимит -40%, тот же раунд собираем заново.
            if diag.get("role") == "legacy" or not _CONTEXT_ERROR.search(str(exc)) or self.prompt_chars <= 20000:
                raise
            self.prompt_chars = int(self.prompt_chars * 0.6)
            self.log(f"Запрос не влез в окно модели — лимит запроса теперь {self.prompt_chars} символов")
            content, diag = build_context(state, diag["role"], system, self.meter, total_chars=self.prompt_chars)
            self.last_context = diag
            messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
            text = self._chat(messages, context={**diag, "shrunk_after_context_error": True})
        try:
            answer = Proposal.model_validate(extract_json(text))
        except (ValueError, ValidationError) as exc:
            detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
            retry = retry_messages(messages, text, detail, limits(self.meter, self.prompt_chars))
            retry_diag = {**diag, "retry": True, "total_chars": sum(len(m["content"]) for m in retry)}
            answer = Proposal.model_validate(extract_json(self._chat(retry, context=retry_diag)))
        return {"analysis": answer.analysis[:2000],
                "experiments": [e.model_dump() for e in answer.experiments],
                "stop": answer.stop}


    def _propose_spec(self, state: dict) -> dict:
        self.round_calls = []
        request_id = uuid.uuid4().hex
        base = self._base_payload(state)
        variant = self._resolve_variant()
        base_id = (state.get("best") or {}).get("id")
        hints = self._selected_hints(state, variant)
        selected_ids = [h.get("id") for h in hints]
        selected_facts = {h.get("id"): h.get("facts", []) for h in hints}
        attempt = 0
        last_sent_ids = []
        if variant == "legacy":
            content = self._fit_prompt(base, state)
            messages = [{"role": "system", "content": SYSTEM_PROMPT + _playbook(state["task"].get("task_type"))}, {"role": "user", "content": content}]
        else:
            messages, sent_hints, overflow = self._capped_messages(base, hints, state, SPEC_SYSTEM_PROMPT)
            last_sent_ids = [h.get("id") for h in sent_hints]
            if overflow:
                record = self._call_record(request_id, 1, base_id, variant, selected_ids, [], selected_facts,
                                           messages, time.time(), 0, "context_overflow", str(overflow), "")
                self._write_call(record)
                raise ValueError(f"prompt context overflow: {overflow}")
        while True:
            attempt += 1
            self.call_no += 1
            self.round_calls.append(self.call_no)
            started = time.time()
            tokens = 0
            text = ""
            validation_exc = None
            try:
                if variant == "legacy":
                    text = self.llm.chat(messages, schema=proposal_json_schema())
                else:
                    text = self.llm.chat(messages, schema=proposal_json_schema(), seed=self.seed)
                tokens = getattr(self.llm, "last_prompt_tokens", 0)
                answer = Proposal.model_validate(extract_json(text))
                outcome = "ok"
                error = None
            except (ValueError, ValidationError) as exc:
                validation_exc = exc
                detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
                outcome, error = "schema_error", detail
                answer = None
            except Exception as exc:
                error = f"{type(exc).__name__}: {str(exc)[:300]}"
                outcome = "budget_exhausted" if "token budget exhausted" in str(exc).lower() or "prompt exceeds ollama context" in str(exc).lower() else "transport_error"
                text = ""
                record = self._call_record(request_id, attempt, base_id, variant, selected_ids, last_sent_ids,
                                           selected_facts, messages, started, tokens, outcome, error, text)
                self._write_call(record)
                raise
            self._write_call(self._call_record(request_id, attempt, base_id, variant, selected_ids, last_sent_ids,
                                               selected_facts, messages, started, tokens, outcome, error, text))
            if answer is not None:
                return {"analysis": answer.analysis[:2000],
                        "experiments": [e.model_dump() for e in answer.experiments],
                        "stop": answer.stop, "request_id": request_id, "attempt": attempt,
                        "sent_hint_ids": last_sent_ids}
            if attempt >= 2:
                # Match the legacy second-validation failure type/message behavior.
                if variant == "legacy":
                    raise validation_exc
                raise ValueError(f"LLM proposal failed schema validation: {error}")
            repair = f"Ответ не прошёл проверку ({error}). Верни ТОЛЬКО JSON в описанном формате."
            if variant == "legacy":
                messages += [{"role": "assistant", "content": text[:4000]}, {"role": "user", "content": repair}]
                last_sent_ids = []
            else:
                messages, sent_hints, overflow = self._capped_messages(
                    base, hints, state, SPEC_SYSTEM_PROMPT, repair=repair, previous=text[:4000])
                last_sent_ids = [h.get("id") for h in sent_hints]
                if overflow:
                    self._write_call(self._call_record(request_id, attempt + 1, base_id, variant,
                        selected_ids, [], selected_facts, messages, time.time(), 0, "context_overflow", str(overflow), ""))
                    raise ValueError(f"prompt context overflow: {overflow}")

    def _call_record(self, request_id, attempt, base_id, variant, selected_ids, sent_ids,
                     hint_facts, messages, started, tokens, outcome, error, text):
        locally_declined = outcome in {"context_overflow", "budget_exhausted"}
        if locally_declined:
            messages, sent_ids, tokens = [], [], 0
        return {"call": self.call_no if not locally_declined else None, "reasoning": getattr(self.llm, "last_reasoning", ""),
                "finish_reason": getattr(self.llm, "last_finish", ""), "note": getattr(self.llm, "last_note", ""),
                "request_id": request_id, "attempt": attempt,
                "mode": "legacy" if self.spec_mode is None else self.spec_mode,
                "role": "llm", "variant": variant, "base_id": base_id,
                "selected_hint_ids": selected_ids, "sent_hint_ids": sent_ids,
                "hint_facts": hint_facts, "messages": messages,
                "prompt_chars": sum(len(m["content"]) for m in messages),
                "request": messages[-1]["content"] if messages else "",
                "prompt_tokens": 0 if locally_declined else (tokens or getattr(self.llm, "last_prompt_tokens", 0)),
                "transport": {"attempts": 0 if locally_declined else getattr(self.llm, "last_transport_attempts", 1),
                              "error": error if locally_declined else getattr(self.llm, "last_transport_error", None)},
                "seconds": round(time.time() - started, 2), "outcome": outcome,
                "schema_error": error if outcome == "schema_error" else None,
                "error": error, "response": text}


class OfflineResearcher:
    """Детерминированный плейбук: следующий шаг выбирается по профилю и диагностике."""

    name = "offline"

    def __init__(self, task, profile):
        self.task = task
        self.profile = profile
        self.done: set[str] = set()

    def _plan(self, state) -> list[tuple[str, dict, bool]]:
        """(гипотеза, spec, strong). strong — «сильные ходы» с большим ожидаемым эффектом: хост делает их до LLM."""
        task, prof = self.task, self.profile
        best = (state.get("best") or {}).get("spec") or {}
        diag = (state.get("best") or {}).get("diagnostics") or {}
        missing = [c for c, i in prof["features"].items() if i.get("missing_train", 0) > 0.05]
        cats = [c for c in task.cat_cols if prof["features"].get(c, {}).get("nunique", 0) > 2]
        plan: list[tuple[str, dict, bool]] = []  # бейзлайн запускает сам хост

        def add(hypothesis, spec, strong=False):
            plan.append((hypothesis, spec, strong))

        def add_linear(strong):
            # Дешёвая проверка ДО дорогих семейств: если зависимость близка к линейной, бустинги проигрывают
            # (синтетика из сравнения в main: Ridge 20.4 RMSE против 38.8). Стояла после CatBoost — на коротком
            # бюджете и 10 фолдах маленьких данных до неё не доходило.
            add("линейная модель (Ridge / логистическая регрессия): проверка, не линейна ли зависимость",
                {"extends_best": True, "family": "linear"}, strong=strong)

        for key in prof.get("entity_keys", []):
            add(f"ключ сущности {key['cols']} покрывает {key['test_rows_with_known_key']:.0%} test: "
                "средний таргет той же сущности в train (out-of-fold)",
                {"extends_best": True, "features": [{"op": "target_encode", "cols": key["cols"]}]}, strong=True)
            if state.get("validation", {}).get("kind") == "time":
                add(f"сущность {key['cols']} повторяется по периодам: её таргет в прошлом периоде (лаг)",
                    {"extends_best": True, "features": [{"op": "target_lag", "cols": key["cols"]}]}, strong=True)
        if task.task_type == "regression":
            skew = prof["target"].get("skew", 0)
            if skew > 1:
                add(f"skew таргета {skew}: log1p должен уменьшить влияние хвоста на обучение",
                    {"extends_best": True, "target_transform": "log1p"}, strong=True)
                if prof["target"].get("min", 0) > 0 and task.metric in {"rmse", "mse", "r2"}:
                    # log1p оценивает ближе к медиане, а RMSE минимизирует среднее: на скошенном таргете хвост
                    # занижается. Gamma (лог-связь) оценивает среднее. Помогает не везде — решает валидация.
                    add(f"skew таргета {skew} и метрика {task.metric}: objective=gamma прогнозирует среднее, "
                        "а не медиану, и меньше занижает большие значения",
                        {"extends_best": True, "family": "lightgbm", "target_transform": "gamma"}, strong=True)
            if prof.get("entity_keys") and state.get("validation", {}).get("kind") == "time":
                # rakovskiy_branch: на 6 панелях «сущность × период» −1…−22% RMSE на четырёх, хуже на двух —
                # гипотеза для валидации. Ставится после выбора преобразования таргета (offset в его шкале).
                add("прошлое значение сущности как стартовая точка: модель учит поправку к нему, а не таргет с нуля",
                    {"extends_best": True, "offset": "lag"}, strong=True)
            add_linear(strong=True)  # Ridge — доли секунды даже на сотнях тысяч строк
            add("CatBoost с нативными категориями может лучше использовать категориальные признаки",
                {"extends_best": True, "family": "catboost"}, strong=True)
            add("HistGradientBoosting (sklearn, дефолты + early stopping): другой алгоритм бинов и роста дерева — "
                "на Bike Sharing ненастроенный HGB обогнал наш LightGBM",
                {"extends_best": True, "family": "histgb"}, strong=True)
            if prof["target"].get("min", -1) >= 0:
                add("неотрицательный таргет (счётчик/объём): HistGradientBoosting с loss=poisson (лог-связь, среднее)",
                    {"extends_best": True, "family": "histgb", "target_transform": "none", "offset": "none",
                     "params": {"loss": "poisson"}})
        else:
            add("HistGradientBoosting (sklearn): быстрый другой бустинг — проверка и разнообразие для ансамбля",
                {"extends_best": True, "family": "histgb"})
            imbalance = prof["target"].get("imbalance_ratio", 1)
            worst = (diag.get("per_class") or [{}])[0]
            if imbalance >= 3 and task.metric in {"macro_f1", "f1", "weighted_f1"}:
                add(f"дисбаланс классов x{imbalance}, слабейший класс {worst.get('class')} (F1={worst.get('f1')}): "
                    "мягкие веса классов поднимут recall редких классов",
                    {"extends_best": True, "class_weight": "sqrt_balanced"}, strong=True)
            # логистическая регрессия на 87 тыс. строк UNSW — ~35 с, поэтому сильным ходом только на малых данных
            add_linear(strong=prof.get("train_rows", 0) < 20000)
            add("CatBoost с нативными категориями", {"extends_best": True, "family": "catboost"})
            if imbalance >= 3:
                add("полные balanced-веса классов", {"extends_best": True, "class_weight": "balanced"})
        heavy = sorted((c for c, info in prof["features"].items() if info.get("tail_spread", 0) > 6),
                       key=lambda c: -prof["features"][c]["tail_spread"])[:2]
        for segment in diag.get("worst_segments", []):
            c = segment.get("feature")
            if (segment.get("error_lift", 0) >= 2 and c in prof["features"]
                    and c not in task.cat_cols and prof["features"][c].get("nunique", 0) >= 10):
                add(f"в диапазоне {c} непропорционально велика ошибка: проверить пороговый эффект",
                    {"extends_best": True, "features": [{"op": "bin", "cols": [c], "q": 10}]})
                break
        if heavy and best.get("family") == "linear":
            add(f"широкие хвосты {heavy}: проверить ранговый признак на той же линейной модели",
                {"extends_best": True, "features": [{"op": "quantile_transform", "cols": heavy,
                                                     "distribution": "normal", "n_quantiles": 100}]}, strong=True)
        if heavy:
            add(f"широкие хвосты {heavy}: проверить устойчивость к выбросам",
                {"extends_best": True, "features": [{"op": "quantile_clip", "cols": heavy,
                                                     "lower": 0.01, "upper": 0.99}]})
        if best.get("family") == "linear":
            if task.task_type == "regression" and prof.get("train_rows", 0) * max(prof.get("n_features", 100), 1) < 5e7:
                for r in (0.003, 0.001, 0.01):
                    add(f"линейная модель лидирует: L1 (Lasso, alpha={r}·std) отберёт нужные из коллинеарных признаков",
                        {"extends_best": True, "family": "linear", "params": {"penalty": "l1", "l1_alpha": r}},
                        strong=r == 0.003)
            add("линейная модель лидирует: Йео-Джонсон делает скошенные признаки ближе к нормальным",
                {"extends_best": True, "family": "linear", "params": {"power": True}}, strong=True)
            for value in (0.1, 10.0):
                key = "alpha" if task.task_type == "regression" else "C"
                add(f"линейная модель лидирует: регуляризация {key}={value}",
                    {"extends_best": True, "family": "linear", "params": {key: value}})
        if missing:
            add(f"{len(missing)} признаков с пропусками >5%: явные индикаторы пропусков",
                {"extends_best": True, "features": [{"op": "missing_flags", "cols": missing[:20]}]})
        if cats:
            add("частотное кодирование категорий даёт деревьям порядок по популярности значения",
                {"extends_best": True, "features": [{"op": "freq_encode", "cols": cats[:10]}]})
        shift = state.get("shift") or {}
        shifted = [d["feature"] for d in shift.get("top_shifted_features", [])[:5] if d["importance_share"] > 0.05]
        if shift.get("auc", 0) > 0.8 and shifted:
            add(f"сильный сдвиг train/test (AUC {shift['auc']}): убрать самые сдвинутые признаки {shifted}",
                {"extends_best": True, "features": [{"op": "drop", "cols": shifted}]})
        family = best.get("family", "lightgbm")
        slow = ({"learning_rate": 0.03, "num_leaves": 127} if family == "lightgbm" else
                {"learning_rate": 0.04, "depth": 8} if family == "catboost" else {"learning_rate": 0.03})
        # Шум в метках/таргете: проверяется на валидации по нетронутым меткам — на чистых данных просто не пройдёт.
        if task.task_type == "regression":
            add("выбросы таргета (ошибки ввода, не та единица): обрезать таргет по квантилям 0.5%/99.5% только при обучении",
                {"extends_best": True, "target_clip": "q995"})
        add("шум в метках: убрать из обучения 2% строк, чья метка противоречит модели на соседних фолдах",
            {"extends_best": True, "noise_filter": "drop2"})
        add("более медленное и глубокое обучение бустинга", {"extends_best": True, "params": slow})
        add("другое семейство бустинга для разнообразия", {"extends_best": True, "family": "xgboost"})
        if family != "lightgbm":
            add("LightGBM как альтернативное семейство (разнообразие для ансамбля)", {"extends_best": True, "family": "lightgbm"})
        return plan

    # Диапазоны случайного поиска: (тип, от, до). Непрерывные значения — чтобы варианты не кончались
    # (сетка из 3–5 значений исчерпывалась за ~1000 опытов на маленьких данных, и агент уходил раньше времени).
    SPACE = {
        "lightgbm": {"num_leaves": ("int", 8, 255), "min_child_samples": ("int", 3, 150),
                     "colsample_bytree": ("float", 0.3, 1.0), "subsample": ("float", 0.5, 1.0),
                     "reg_lambda": ("log", 1e-3, 50.0), "learning_rate": ("log", 0.01, 0.15)},
        "catboost": {"depth": ("int", 3, 10), "l2_leaf_reg": ("log", 0.3, 50.0), "learning_rate": ("log", 0.01, 0.15),
                     "random_strength": ("log", 0.1, 10.0)},
        "xgboost": {"max_depth": ("int", 3, 10), "min_child_weight": ("log", 0.5, 50.0),
                    "colsample_bytree": ("float", 0.3, 1.0), "subsample": ("float", 0.5, 1.0),
                    "reg_lambda": ("log", 1e-3, 50.0), "learning_rate": ("log", 0.01, 0.15)},
        "histgb": {"learning_rate": ("log", 0.02, 0.3), "max_leaf_nodes": ("int", 8, 127),
                   "min_samples_leaf": ("int", 3, 100), "l2_regularization": ("log", 1e-3, 20.0)},
    }

    @staticmethod
    def _sample(rng, spec):
        kind, lo, hi = spec
        if kind == "int":
            return int(rng.integers(lo, hi + 1))
        if kind == "log":
            return float(f"{np.exp(rng.uniform(np.log(lo), np.log(hi))):.3g}")
        return round(float(rng.uniform(lo, hi)), 2)

    def _tuning_moves(self, state, n: int = 4) -> list[tuple[str, dict, bool]]:
        """Когда идеи плейбука кончились: случайный поиск вокруг лучшей модели и в других семействах.

        Полезно и само по себе, и как источник разнообразных сильных моделей для финального ансамбля.
        """
        best = (state.get("best") or {}).get("spec") or {}
        rng = np.random.default_rng(len(state.get("seen_specs", ())) + 7)
        weights = []
        family_leaders = {}
        chooser = max if self.task.maximize else min
        for family in self.SPACE:
            attempts = [h for h in state.get("history", []) if (h.get("spec") or {}).get("family") == family]
            valid = [h for h in attempts if h.get("status") == "ok" and h.get("score") is not None]
            leader = chooser(valid, key=lambda h: h["score"]) if valid else None
            if leader:
                family_leaders[family] = leader["spec"]
            cost = sum(h.get("seconds") or 0 for h in attempts)
            distance = abs(leader["score"] - state["best"]["score"]) if leader and state.get("best") else 0
            scale = max(abs((state.get("best") or {}).get("score", 0)), 1e-6)
            weights.append(1 / ((1 + cost / 60) ** 0.5 * (1 + distance / scale)))
        weights = np.asarray(weights) / sum(weights)
        moves = []
        for i in range(n):
            family = best.get("family", "lightgbm") if i % 2 == 0 else str(rng.choice(list(self.SPACE), p=weights))
            if family not in self.SPACE:
                family = "lightgbm"
            space = self.SPACE[family]
            base = family_leaders.get(family)
            keys = rng.choice(list(space), size=min(1 if base and i % 2 == 0 else 3, len(space)), replace=False)
            params = {str(k): self._sample(rng, space[k]) for k in keys}
            spec = ({"extends_best": True, "family": family, "params": params} if base is None
                    else {**base, "params": {**base.get("params", {}), **params}})
            moves.append((f"тюнинг {family}: {params}", spec, False))
        return moves

    def _plateau_moves(self, state):
        best = state.get("best") or {}
        spec = best.get("spec") or {}
        diag = best.get("diagnostics") or {}
        features = self.profile["features"]
        if not spec:
            return []
        variants = []
        unused = [c for c in diag.get("zero_importance_features", []) if c in features]
        if 2 <= len(unused) < len(features):
            variants.append(("Плато: проверить компактную модель без блока признаков с нулевой важностью",
                             {"extends_best": True, "features": [{"op": "drop", "cols": unused[:15]}]}, False))
        eligible = [c for c, info in features.items() if info.get("dtype") != "category"
                    and info.get("nunique", 0) >= 30]
        chosen = [c for c in diag.get("feature_importance_top", {}) if c in eligible][:3]
        if chosen:
            variants.append(("Плато: проверить квантильные интервалы для важных числовых признаков",
                             {"extends_best": True, "features": [{"op": "bin", "cols": chosen, "q": 12}]}, False))
        return variants

    def propose(self, state: dict, strong_only: bool = False) -> dict:
        out = []
        best_spec = (state.get("best") or {}).get("spec")
        plan = self._plan(state)
        if not strong_only:
            plan = plan + (self._tuning_moves(state, n=8) if state.get("allow_offline_tuning", True)
                           else self._plateau_moves(state))
        for hypothesis, spec, strong in plan:
            if strong_only and not strong:
                continue
            key = json.dumps(spec, sort_keys=True)
            try:
                resolved = json.dumps(normalize_spec(spec, self.task, best_spec), sort_keys=True)
            except ValueError:
                continue
            if key in self.done or resolved in state.get("seen_specs", ()):
                continue
            self.done.add(key)
            out.append({"hypothesis": hypothesis, "expected": "проверяется на валидации хоста", "spec": spec})
            if len(out) >= state["budget"]["max_experiments"]:
                break
        return {"analysis": "сильные ходы хоста" if strong_only else "эвристический плейбук (без LLM)",
                "experiments": out, "stop": not out}
