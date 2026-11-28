"""Режим --multi-agent: два ролевых исследователя на одной LLM и портфель баз вместо поиска вокруг одной лучшей.

Роли (одна настроенная LLM, два коротких промпта, разные срезы общего контекста):
- data  — исследователь по данным: профиль признаков, ошибки по сегментам, опыты с теми же операциями/колонками;
          предлагает изменения предобработки существующими операциями;
- model — исследователь по моделям: результаты по семействам и фолдам, диагностика, стоимость обучения;
          предлагает смену семейства, гиперпараметры, веса классов, преобразование таргета.

Хост (детерминированно):
- собирает полную спецификацию из «база + изменение» и проверяет её (поля роли, совместимость с задачей,
  число меняемых аспектов, дубликаты по полной нормализованной конфигурации с порядком операций);
- держит портфель: лидер + до двух альтернативных баз другого семейства или набора признаков;
- держит ограниченную очередь, резервирует долю запусков за альтернативами, переключает фокус на плато;
- оценивает всех кандидатов на тех же фолдах (Agent.run_experiment) и сам решает, когда заканчивать поиск.
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np

from agent_features import OPS_DOC, TARGET_OPS_DOC, apply_ops, split_target_ops
from agent_llm import LLMError, extract_json
from agent_metrics import better
from agent_researcher import LLMResearcher, _compact_profile, _playbook, normalize_spec
from agent_schemas import ROLE_FIELDS, RoleProposal, ValidationError, format_validation_error, role_proposal_json_schema

ROLES = ("data", "model")

_COMMON = """Хост сам обучает модели на СВОИХ фолдах, считает метрику и выбирает лидера — ты не видишь меток валидации.
Ты видишь портфель баз: лидер и альтернативы (другое семейство или набор признаков). Любое предложение — изменение
КОНКРЕТНОЙ базы: укажи base_experiment_id (из portfolio или любой выполненный опыт из истории).
Правила:
- гипотеза опирается на конкретное наблюдение из контекста (поле observation: цифра/сегмент/класс/опыт) и говорит,
  какой эффект ожидается (expected_effect);
- меняй ОДИН аспект за опыт, чтобы эффект был интерпретируем; два аспекта — только если в interaction объяснено,
  почему они работают вместе; больше двух хост отклонит;
- не повторяй уже проверенное (already_tried и relevant_history) — повтор отсеивается без обучения;
- change содержит только поля твоей роли; остальное хост возьмёт из базы.
- stop=true значит «моё направление на этой базе исчерпано»; поиск целиком завершает хост.
Ответ — ТОЛЬКО JSON:
{"analysis": "2-4 предложения", "proposals": [{"base_experiment_id": "exp_…", "hypothesis": "…", "observation": "…",
  "expected_effect": "…", "change": {…}, "interaction": ""}], "new_operations": [], "stop": false}
Число предложений — не больше max_proposals. Пиши по-русски."""

DATA_PROMPT = ("""[role=data] Ты — исследователь по ДАННЫМ в автономном AutoML-агенте для табличных задач.
Твоя зона — предобработка и признаки. Модель, гиперпараметры, веса и таргет не трогай: это делает другая роль.
change: {"features": [операции, добавляются в конец списка базы], "remove_features": [операции базы, которые убрать]}.
Доступные операции (других нет; custom-код в этом режиме НЕ исполняется):
%s
Если нужна операция, которой нет, опиши её в new_operations (name, description, observation) — хост её запишет,
но исполнять пока не будет.
""" % "\n".join(f"- {v}" for k, v in {**OPS_DOC, **TARGET_OPS_DOC}.items() if k != "custom")) + _COMMON

MODEL_PROMPT = """[role=model] Ты — исследователь по МОДЕЛЯМ в автономном AutoML-агенте для табличных задач.
Твоя зона — семейство модели, гиперпараметры, веса классов, моделирование таргета. Признаки не трогай.
change: {"family": "lightgbm"|"catboost"|"xgboost"|"histgb"|"extratrees"|"linear", "params": {...},
  "target_transform": "none"|"log1p"|"sqrt"|"gamma" (регрессия), "offset": "none"|"lag" (регрессия, нужен target_lag/te в базе),
  "class_weight": "none"|"balanced"|"sqrt_balanced" (классификация), "early_stopping_rounds": 20..1000}
Смена family = один аспект (params при этом — для нового семейства). Число деревьев, n_jobs, seed задаёт хост.
В params пиши ТОЛЬКО меняемые ключи, не копируй параметры базы. Не меняй early_stopping_rounds попутно.
Смотри aspect_stats и results_by_family: если такой тип изменения уже не раз проигрывал базе (gain_vs_base < 0),
не повторяй его без нового довода. Веса классов почти не меняют метрики ранжирования (roc_auc, average_precision,
logloss); преобразование таргета имеет смысл при скошенном таргете (skew в data_summary).
Учитывай стоимость: seconds у базы — время обучения на всех фолдах; дорогое семейство съедает бюджет.
""" + _COMMON


# ---------------------------------------------------------------- подготовка предложения (хост)

@dataclass
class Prepared:
    proposal_id: str
    role: str
    request_id: str
    index: int
    base_id: str
    base_spec: dict
    spec: dict
    key: str
    hypothesis: str
    observation: str
    expected: str
    interaction: str
    aspects: list
    leader_at_request: str | None
    change: dict = field(default_factory=dict)
    queued_at: float = field(default_factory=time.time)


def _op_key(op: dict) -> str:
    return json.dumps(op, sort_keys=True, ensure_ascii=False)


def change_aspects(role: str, change: dict, base_spec: dict) -> list[str]:
    """Что именно меняется относительно базы — каждый аспект отдельно."""
    if role == "data":
        have = {_op_key(op) for op in base_spec.get("features", [])}
        added = [op for op in change.get("features") or [] if isinstance(op, dict) and _op_key(op) not in have]
        removed = [op for op in change.get("remove_features") or [] if isinstance(op, dict) and _op_key(op) in have]
        return ([f"+{op.get('op')}{op.get('cols') or op.get('pairs') or op.get('by') or ''}" for op in added]
                + [f"-{op.get('op')}{op.get('cols') or op.get('pairs') or op.get('by') or ''}" for op in removed])
    out = []
    family_changed = "family" in change and change["family"] != base_spec.get("family")
    if family_changed:
        extra = [f"{k}={change[k]}" for k in ("target_transform", "offset") if change.get(k) not in (None, "")]
        out.append(f"family {base_spec.get('family')}->{change['family']}" + (f" ({', '.join(extra)})" if extra else ""))
    if change.get("params") and not family_changed:
        out.append("params " + ",".join(sorted(change["params"])))
    for key in ("target_transform", "offset", "class_weight", "early_stopping_rounds"):
        if family_changed and key in ("target_transform", "offset"):
            continue  # часть смены семейства
        if key in change and change[key] != base_spec.get(key, {"early_stopping_rounds": 100}.get(key, "none")):
            out.append(f"{key}->{change[key]}")
    return out


def _op_inputs(op: dict) -> set[str]:
    cols = set()
    for key in ("cols", "by"):
        v = op.get(key) or []
        cols.update(v if isinstance(v, list) else [v])
    for pair in op.get("pairs") or []:
        if isinstance(pair, (list, tuple)):
            cols.update(pair)
    return {str(c) for c in cols}


def _op_outputs(op: dict, sample, cat_cols, base_ops) -> set[str]:
    """Столбцы, которые операция создаёт поверх базы (по пробному применению на маленьком срезе)."""
    if sample is None:
        return set()
    from agent_features import apply_ops

    plain = [o for o in base_ops if o.get("op") not in TARGET_OPS_DOC and o.get("op") != "drop"]
    try:
        before, _ = apply_ops(sample, cat_cols, plain)
        after, _ = apply_ops(before, cat_cols, [op] if op.get("op") not in TARGET_OPS_DOC else [])
    except Exception:  # noqa: BLE001 — ошибку покажет build_spec
        return set()
    return set(after.columns) - set(before.columns)


def split_change(role: str, change: dict, base_spec: dict, sample=None, cat_cols=()) -> list[dict]:
    """Изменение из нескольких НЕЗАВИСИМЫХ аспектов -> отдельные опыты. Зависимые идут вместе одним опытом:
    - data: операция, читающая столбец, который создаёт другая добавляемая операция (combine -> target_lag по нему);
    - model: смена семейства вместе со своими params и преобразованием таргета/offset («XGBoost с log1p таргета» —
      одна гипотеза, а не две разных)."""
    if role == "data":
        have = {_op_key(op) for op in base_spec.get("features", [])}
        added = [op for op in change.get("features") or [] if isinstance(op, dict) and _op_key(op) not in have]
        removed = [op for op in change.get("remove_features") or [] if isinstance(op, dict) and _op_key(op) in have]
        base_ops = list(base_spec.get("features", []))
        outputs = [_op_outputs(op, sample, cat_cols, base_ops + added[:i]) for i, op in enumerate(added)]
        group = list(range(len(added)))  # union-find по зависимостям «вход одной = выход другой»

        def root(i):
            while group[i] != i:
                i = group[i]
            return i

        for i, op in enumerate(added):
            for j in range(i):
                if _op_inputs(op) & outputs[j]:
                    group[root(i)] = root(j)
        parts: dict[int, list] = {}
        for i, op in enumerate(added):
            parts.setdefault(root(i), []).append(op)
        out = [{"features": ops} for ops in parts.values()]
        out += [{"remove_features": [op]} for op in removed]
        return out
    out = []
    family_changed = "family" in change and change["family"] != base_spec.get("family")
    if family_changed:
        part = {"family": change["family"]}
        for key in ("params", "target_transform", "offset"):
            if change.get(key) not in (None, {}, ""):
                part[key] = change[key]
        out.append(part)
    elif change.get("params"):
        out.append({"params": change["params"]})
    for key in ("target_transform", "offset", "class_weight", "early_stopping_rounds"):
        if family_changed and key in ("target_transform", "offset"):
            continue
        if key in change and change[key] != base_spec.get(key, {"early_stopping_rounds": 100}.get(key, "none")):
            out.append({key: change[key]})
    return out


class ProposalError(ValueError):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status


def build_spec(agent, role: str, change: dict, base_spec: dict) -> dict:
    """Полная спецификация = база + изменение роли. Проверки до обучения; ошибка -> ProposalError(status, reason)."""
    task = agent.task
    if not isinstance(change, dict) or not change:
        raise ProposalError("invalid_spec", "пустое изменение")
    foreign = sorted(set(change) - set(ROLE_FIELDS[role]))
    if foreign:
        raise ProposalError("invalid_spec", f"поля {foreign} вне зоны роли {role}")
    ops = list(change.get("features") or []) + list(change.get("remove_features") or [])
    if any(not isinstance(op, dict) for op in ops):
        raise ProposalError("invalid_spec", "операция признаков должна быть объектом")
    if any(op.get("op") == "custom" for op in change.get("features") or []):
        raise ProposalError("new_operation", "custom-код (сгенерированный Python) в режиме multi-agent не исполняется")
    if task.task_type == "regression" and change.get("class_weight") not in (None, "none"):
        raise ProposalError("invalid_spec", "class_weight несовместим с регрессией")
    if task.task_type != "regression" and any(change.get(k) not in (None, "none") for k in ("target_transform", "offset")):
        raise ProposalError("invalid_spec", "target_transform/offset несовместимы с классификацией")
    if any(op.get("op") == "target_lag" for op in change.get("features") or []) and agent.time_values is None:
        raise ProposalError("invalid_spec", "target_lag требует временной валидации, а она не временная")
    try:
        spec = normalize_spec({"extends_best": True, **copy.deepcopy(change)}, task, copy.deepcopy(base_spec))
    except ValueError as exc:
        raise ProposalError("invalid_spec", str(exc)) from None
    if json.dumps(spec, sort_keys=True) == json.dumps(base_spec, sort_keys=True):
        raise ProposalError("invalid_spec", "спецификация совпадает с базой: изменение ничего не меняет")
    plain, target_ops = split_target_ops(spec.get("features"))
    plain_no_drop = [op for op in plain if op.get("op") != "drop"]
    try:  # вся цепочка в порядке исполнения, на маленьком срезе, до обучения
        probe, _ = apply_ops(agent.all_X.head(200), task.cat_cols, plain_no_drop)
    except Exception as exc:  # noqa: BLE001
        raise ProposalError("invalid_spec", f"операции признаков не применяются: {type(exc).__name__}: {exc}"[:300]) from None
    # Ключи target_encode/target_lag проверяем ПОСЛЕ цепочки: столбец может создать предыдущий combine
    # (раньше такой лаг отклонялся), а несуществующий 'id' (exp_073) — отклоняется до обучения.
    for op in target_ops:
        missing = [c for c in op.get("cols") or [] if c not in probe.columns]
        if missing:
            raise ProposalError("invalid_spec", f"{op.get('op')}: нет столбцов {missing} (в т.ч. после операций признаков)")
        cols = list(op.get("cols") or [])
        if cols and all(c in agent.all_X.columns for c in cols):
            key = agent.all_X.iloc[:agent.n_train][cols].astype(str).agg("|".join, axis=1) if len(cols) > 1 \
                else agent.all_X.iloc[:agent.n_train][cols[0]].astype(str)
            if key.nunique() >= 0.95 * agent.n_train:
                raise ProposalError("invalid_spec", f"{op.get('op')}: ключ {cols} почти уникален для каждой строки train — "
                                                    "истории у сущности нет, признак будет пустым")
    _check_model_compat(agent, spec)
    return spec


def _check_model_compat(agent, spec: dict) -> None:
    """Семейство, параметры, функция потерь и преобразование таргета должны быть совместимы с задачей и данными."""
    task = agent.task
    if task.task_type != "regression":
        return
    import pandas as pd

    y = pd.to_numeric(agent.y, errors="coerce")
    y_min = float(y.min()) if len(y) else 0.0
    tt = spec.get("target_transform") or "none"
    need = {"log1p": (y_min > -1, "log1p требует таргет > -1"), "sqrt": (y_min >= 0, "sqrt требует таргет ≥ 0"),
            "gamma": (y_min > 0, "gamma требует таргет > 0")}
    if tt in need and not need[tt][0]:
        raise ProposalError("invalid_spec", f"{need[tt][1]}, а минимум таргета {y_min:.4g}")
    params = spec.get("params") or {}
    loss = str(params.get("objective") or params.get("loss") or params.get("loss_function") or "").lower()
    if any(w in loss for w in ("poisson", "gamma", "tweedie")):
        if y_min < 0 or ("gamma" in loss and y_min <= 0):
            raise ProposalError("invalid_spec", f"функция потерь {loss} требует неотрицательный (gamma — положительный) таргет")
        if tt != "none":
            raise ProposalError("invalid_spec", f"функция потерь {loss} вместе с target_transform={tt}: таргет преобразуется "
                                                "дважды — выбери одно")


# ---------------------------------------------------------------- портфель баз

class Portfolio:
    """Лидер (agent.best) + до n_alt альтернатив: лучшие опыты других ниш (семейство или набор признаков)."""

    def __init__(self, agent, n_alt: int = 2, patience: int = 4, max_gap: float = 0.15):
        self.agent = agent
        self.n_alt = n_alt
        self.patience = patience  # столько опытов от базы подряд без улучшения её самой -> база «исчерпана»
        self.max_gap = max_gap  # альтернатива не хуже лидера больше чем на эту долю метрики
        self.stats: dict[str, dict] = {}

    @staticmethod
    def niche(record: dict) -> str:
        spec = record.get("spec") or {}
        return json.dumps([spec.get("family"), spec.get("features", [])], sort_keys=True)

    def stat(self, base_id: str) -> dict:
        return self.stats.setdefault(base_id, {"children": 0, "streak": 0, "wins": 0})

    def exhausted(self, base_id: str) -> bool:
        # Лидер не исчерпывается: в сравнении 28.11 после 4 неудач фокус уходил с него, и 137 из 160 опытов ролей
        # шли на альтернативы, которые не могли честно обогнать лидера (ROC-AUC 0.8347 против 0.8381 у контроля).
        if self.agent.best and base_id == self.agent.best["id"]:
            return False
        return self.stat(base_id)["streak"] >= self.patience

    def bases(self) -> list[dict]:
        agent = self.agent
        if not agent.best:
            return []
        by_id = {h["id"]: h for h in agent.history}
        leader = {**by_id.get(agent.best["id"], {}), **agent.best, "role_in_portfolio": "leader"}
        out = [leader]
        sign = 1 if agent.task.maximize else -1
        ok = [h for h in agent.history if h.get("status") == "ok" and h.get("spec") and h.get("fold_scores")]
        ok.sort(key=lambda h: -sign * h["score"])
        seen = {self.niche(leader)}
        scale = abs(agent.best["score"]) or 1.0
        fresh, tired = [], []
        for h in ok:
            n = self.niche(h)
            if n in seen:
                continue
            seen.add(n)
            gap = (agent.best["score"] - h["score"]) * sign / scale
            if gap > self.max_gap:
                continue
            (tired if self.exhausted(h["id"]) else fresh).append(h)
        pool = fresh + tired  # исчерпанные — только если свежих не хватает
        # Первая альтернатива — по возможности другого семейства: иначе портфель легко заполняется вариантами
        # признаков лидера, и поиск снова крутится вокруг одной модели.
        other = [h for h in pool if h["spec"].get("family") != leader["spec"].get("family")]
        chosen = other[:1]
        chosen += [h for h in pool if h not in chosen][:self.n_alt - len(chosen)]
        for h in sorted(chosen, key=lambda h: -sign * h["score"]):
            out.append({**h, "role_in_portfolio": "alternative"})
        return out

    def record_result(self, base_id: str, record: dict, maximize: bool) -> None:
        st = self.stat(base_id)
        st["children"] += 1
        vs = record.get("vs_base") or {}
        if record.get("status") == "ok" and vs.get("confirmed"):
            st["streak"] = 0
            st["wins"] += 1
        elif record.get("status") == "ok" or record.get("outcome") == "train_error":
            st["streak"] += 1


# ---------------------------------------------------------------- роли

class RoleResearcher(LLMResearcher):
    """LLMResearcher с ролевым промптом и своей схемой ответа; журнал вызовов общий (llm_calls.jsonl)."""

    def __init__(self, role: str, llm, log, run_dir=None, task_type: str | None = None):
        super().__init__(llm, log, run_dir)
        self.role = role
        self.name = f"llm-{role}"
        self.system = (DATA_PROMPT if role == "data" else MODEL_PROMPT) + (_playbook(task_type) if role == "data" else "")
        self.request_id = None

    def _record(self, started, messages, **extra) -> None:
        super()._record(started, messages, role=self.role, request_id=self.request_id, **extra)

    def _chat(self, messages):
        started = time.time()
        with _CALL_LOCK:
            _CALL_NO[0] += 1
            self.call_no = _CALL_NO[0]  # сквозная нумерация вызовов обеих ролей
        self.round_calls.append(self.call_no)
        try:
            text = self.llm.chat(messages, schema=role_proposal_json_schema(self.role))
        except Exception as exc:
            self._record(started, messages, response="", error=f"{type(exc).__name__}: {exc}"[:500])
            raise
        self._record(started, messages, response=text)
        self.log(f"LLM ({self.role}) ответила за {time.time() - started:.0f}s (prompt ~{self.llm.last_prompt_tokens} "
                 f"токенов; потрачено {self.llm.cost:.2f} ₽ из {self.llm.max_cost:.0f})")
        return text

    def propose(self, payload: dict) -> dict:
        self.round_calls = []
        dump = lambda: json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))  # noqa: E731
        limit = (self.llm.prompt_chars() if hasattr(self.llm, "prompt_chars")
                 else int(os.getenv("AGENT_PROMPT_CHARS", 36000))) - len(self.system)

        def shrink_profile():
            prof = payload.get("data_profile") or {}
            for k, v in prof.items():
                if k.startswith("features") and isinstance(v, list):
                    prof[k] = v[:25]

        # Урезание по шагам, JSON остаётся целым: история -> уже проверенное -> профиль -> диагностика.
        def shrink_tried():
            t = payload.get("tried_on_focus_base") or {}
            t["already_tried_from_this_base"] = t.get("already_tried_from_this_base", [])[-15:]

        steps = [shrink_tried,
                 lambda: payload.update(relevant_history=payload.get("relevant_history", [])[:4]),
                 shrink_profile,
                 lambda: (payload.get("focus_diagnostics") or {}).pop("error_by_target_decile", None),
                 lambda: (payload.get("focus_diagnostics") or {}).pop("worst_segments", None)]
        content = dump()
        for step in steps:
            if len(content) <= limit:
                break
            step()
            content = dump()
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": content}]
        text = self._chat(messages)
        try:
            answer = RoleProposal.model_validate(extract_json(text))
        except (ValueError, ValidationError) as exc:
            detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
            messages += [{"role": "assistant", "content": text[:4000]},
                         {"role": "user", "content": f"Ответ не прошёл проверку ({detail}). Верни ТОЛЬКО JSON в описанном формате."}]
            answer = RoleProposal.model_validate(extract_json(self._chat(messages)))
        return {"analysis": answer.analysis[:2000], "proposals": [p.model_dump() for p in answer.proposals],
                "new_operations": [o.model_dump() for o in answer.new_operations], "stop": answer.stop}


_CALL_NO = [0]
_CALL_LOCK = threading.Lock()


@dataclass
class Request:
    request_id: str
    role: str
    focus_id: str
    leader_id: str | None
    bases: dict  # id -> spec, как их видел исследователь (снимок на момент запроса)
    sent_at: float
    future: Future
    started_at: list = field(default_factory=lambda: [None])
    abandoned: bool = False
    researcher: object = None
    reserved: int = 4  # мест в очереди под исполняемые опыты этого ответа (после разбиения)
    used: int = 0
    status: str = "sent"  # конечный статус: ok / timeout / llm_error / invalid_response / abandoned_at_stop / late_answer


# ---------------------------------------------------------------- поиск

class MultiAgentSearch:
    def __init__(self, agent, roles: dict | None = None):
        self.agent = agent
        a = agent
        budget = a.time_budget
        self.portfolio = Portfolio(a, n_alt=int(os.getenv("AGENT_ALT_BASES", 2)),
                                   patience=int(os.getenv("AGENT_BASE_PATIENCE", 4)),
                                   max_gap=float(os.getenv("AGENT_ALT_MAX_GAP", 0.15)))
        self.queue: deque[Prepared] = deque()
        self.queue_size = int(os.getenv("AGENT_QUEUE_SIZE", 8))
        # Коридор долей запусков ролей: альтернативы не меньше alt_share, лидер не меньше leader_share.
        self.alt_share = float(os.getenv("AGENT_ALT_SHARE", 0.3))
        self.leader_share = float(os.getenv("AGENT_LEADER_SHARE", 0.5))
        self.plateau = int(os.getenv("AGENT_PLATEAU", 5))  # опытов подряд без нового лидера -> смена фокуса
        self.max_props = int(os.getenv("AGENT_ROLE_PROPOSALS", 4))
        self.role_timeout = float(os.getenv("AGENT_ROLE_TIMEOUT") or min(getattr(a.llm, "timeout", 240) or 240,
                                                                          max(60.0, 0.25 * budget)))
        self.pause = float(os.getenv("AGENT_LLM_PAUSE") or min(300.0, max(30.0, 0.1 * budget)))
        self.semaphore = threading.Semaphore(max(1, int(os.getenv("AGENT_LLM_CONCURRENCY", 2))))
        self.roles = roles or {r: RoleResearcher(r, a.llm, a.log, a.run_dir, a.task.task_type) for r in ROLES}
        self.inflight: dict[str, Request] = {}
        self.abandoned: list[Request] = []
        self.failures = {r: 0 for r in self.roles}
        self.paused_until = {r: 0.0 for r in self.roles}
        self.stopped: set[tuple[str, str]] = set()  # (роль, база): направление роли на базе исчерпано
        self.focus_turn = {r: i for i, r in enumerate(self.roles)}
        self.requests = 0
        self.proposals = 0
        self.runs = 0
        self.alt_runs = 0
        self.no_improve = 0
        self.focus_switches = 0
        self.counts: dict[str, int] = {}
        self.role_stats = {r: {"requests": 0, "ok": 0, "invalid_response": 0, "timeout": 0, "llm_error": 0,
                               "proposals": 0, "executed": 0, "improved": 0} for r in self.roles}
        self.bases_used: set[str] = set()
        self.queued_keys: set[str] = set()
        self.new_operations: list[dict] = []
        self.rejections = {r: [] for r in self.roles}
        # (роль, база) -> номер запроса роли, до которого база для неё закрыта: ответ был почти из одних повторов
        self.cooldown: dict[tuple[str, str], int] = {}
        self.dup_share = float(os.getenv("AGENT_DUP_SHARE", 0.75))
        self.dispatch_turn = 0  # чья очередь первой отправлять запрос: роли чередуются
        self.family_gap = float(os.getenv("AGENT_FAMILY_GAP", 0.05))  # последние отклонения роли с причиной — уходят ей в контекст

    # ---------- журнал ----------
    def _count(self, status: str) -> None:
        self.counts[status] = self.counts.get(status, 0) + 1

    def _journal_proposal(self, req: Request, index: int, item: dict, status: str, reason: str = "",
                          spec: dict | None = None, prepared: Prepared | None = None, extra: dict | None = None) -> None:
        self._count(status)
        rec = {"kind": "proposal", "proposal_id": prepared.proposal_id if prepared else
               (extra or {}).get("proposal_part") or f"{req.request_id}.{index}",
               "role": req.role, "request_id": req.request_id, "index": index,
               "base_experiment_id": item.get("base_experiment_id") or req.focus_id,
               "leader_at_request": req.leader_id, "leader_at_receipt": (self.agent.best or {}).get("id"),
               "hypothesis": item.get("hypothesis"), "observation": item.get("observation"),
               "expected_effect": item.get("expected_effect"), "interaction": item.get("interaction"),
               "change": item.get("change"), "spec": spec, "status": status, "reason": reason,
               "elapsed": round(self.agent.elapsed, 1), **(extra or {})}
        if prepared:
            rec["aspects"] = prepared.aspects
        if status in ("invalid_spec", "duplicate", "new_operation", "rejected_rule") and req.role in self.rejections:
            self.rejections[req.role] = (self.rejections[req.role] + [
                {"base": rec["base_experiment_id"], "change": json.dumps(item.get("change"), ensure_ascii=False)[:200],
                 "status": status, "reason": reason[:200]}])[-5:]
        self.agent.journal(rec)

    # ---------- контекст ролей ----------
    def _gain(self, record: dict) -> float | None:
        """Насколько опыт лучше своей базы (знак: > 0 — лучше)."""
        sign = 1 if self.agent.task.maximize else -1
        vs = record.get("vs_base")
        if vs and vs.get("delta") is not None:
            return vs["delta"] * sign
        if record.get("delta_vs_best") is not None:
            return record["delta_vs_best"] * sign
        return None

    def _parent_spec(self, record: dict, by_id: dict) -> dict:
        parent = record.get("base_id") or (record.get("vs_base") or {}).get("id") or (record.get("best_before") or {}).get("id")
        return (by_id.get(parent) or {}).get("spec") or {}

    def _relevant(self, role: str, focus: dict, k_good: int = 4, k_bad: int = 4) -> list[dict]:
        """Несколько релевантных успехов и неудач: та же операция над теми же колонками важнее случайного опыта."""
        a = self.agent
        by_id = {h["id"]: h for h in a.history}
        fspec = focus.get("spec") or {}
        diag = a.diagnostics.get(focus["id"]) or (a.best or {}).get("diagnostics") or {}
        hot = set(list((diag.get("feature_importance_top") or {}))[:6])
        hot |= {s.get("feature") for s in diag.get("worst_segments") or []}
        focus_ops = {(op.get("op"), json.dumps(op.get("cols") or op.get("pairs") or op.get("by"), sort_keys=True))
                     for op in fspec.get("features", [])}
        scored = []
        for n, h in enumerate(a.history):
            spec = h.get("spec")
            if not spec or h["id"] == focus["id"]:
                continue
            parent = self._parent_spec(h, by_id)
            if role == "data":
                have = {_op_key(op) for op in parent.get("features", [])}
                now = {_op_key(op) for op in spec.get("features", [])}
                changed = [json.loads(x) for x in (now ^ have)]
                if not changed or spec.get("family") != parent.get("family", spec.get("family")):
                    continue
                score = 0.0
                for op in changed:
                    cols = op.get("cols") or [c for pair in op.get("pairs") or [] for c in pair] or op.get("by") or []
                    cols = cols if isinstance(cols, list) else [cols]
                    if (op.get("op"), json.dumps(op.get("cols") or op.get("pairs") or op.get("by"), sort_keys=True)) in focus_ops:
                        score += 3
                    score += 1.5 * len(hot & set(map(str, cols)))
                    score += 1 if op.get("op") in {o[0] for o in focus_ops} else 0
                change = {"ops": [("+" if _op_key(op) in now else "-") + str(op.get("op")) + str(
                    op.get("cols") or op.get("pairs") or op.get("by") or "")[:60] for op in changed]}
            else:
                diff = {k: spec.get(k) for k in ("family", "params", "target_transform", "offset", "class_weight",
                                                 "early_stopping_rounds") if spec.get(k) != parent.get(k)}
                if not diff:
                    continue
                score = (2 if spec.get("family") == fspec.get("family") else 0) + (1 if "family" in diff else 0)
                change = diff
            score += 1 if (h.get("base_id") or (h.get("vs_base") or {}).get("id")) == focus["id"] else 0
            score += n / max(len(a.history), 1) * 0.5  # свежее — чуть важнее
            item = {"id": h["id"], "base": h.get("base_id") or (h.get("best_before") or {}).get("id"), "change": change,
                    "outcome": h.get("outcome") or h.get("status"), "score": h.get("score"),
                    "gain_vs_base": None if self._gain(h) is None else round(self._gain(h), 6)}
            if h.get("vs_base", {}).get("fold_deltas"):
                item["fold_deltas"] = h["vs_base"]["fold_deltas"]
            if h.get("error"):
                item["error"] = h["error"][:160]
            if role == "model":
                item["seconds"] = h.get("seconds")
            scored.append((score, item))
        scored.sort(key=lambda t: -t[0])
        good = [it for _, it in scored if (it["gain_vs_base"] or 0) > 0][:k_good]
        bad = [it for _, it in scored if (it["gain_vs_base"] is None or it["gain_vs_base"] <= 0)][:k_bad]
        return good + bad

    def _aspect_stats(self, role: str, limit: int = 12) -> list[dict]:
        """Итог по типам изменений роли: сколько раз пробовали, сколько раз лучше базы, медианный выигрыш.
        По сравнению 28.11: модельная роль 4 раза подряд меняла линейную модель на LightGBM (−2.3 MAE каждый раз)
        и 9 раз ставила веса классов при ROC-AUC — ни разу не помогло."""
        groups: dict[str, list] = {}
        for h in self.agent.history:
            if h.get("role") != role or h.get("status") != "ok":
                continue
            for a in h.get("aspects") or []:
                key = re.sub(r"\[.*", "", a) if role == "data" else (a if a.startswith("family") else a.split(" ")[0].split("->")[0])
                groups.setdefault(key, []).append(self._gain(h) or 0.0)
        out = [{"change": k, "tried": len(v), "better_than_base": sum(g > 0 for g in v),
                "median_gain_vs_base": round(float(np.median(v)), 6)} for k, v in groups.items()]
        out.sort(key=lambda d: -d["tried"])
        return out[:limit]

    def _tried(self, role: str, limit: int = 25) -> list[str]:
        out, seen = [], set()
        for h in reversed(self.agent.history):
            spec = h.get("spec")
            if not spec:
                continue
            if role == "data":
                line = f"{spec.get('family')}|" + ",".join(op.get("op", "?") + str(op.get("cols") or op.get("pairs") or "")[:40]
                                                          for op in spec.get("features", []))
            else:
                line = (f"{spec.get('family')}|{spec.get('target_transform', spec.get('class_weight', ''))}|"
                        + ",".join(f"{k}={v}" for k, v in sorted(spec.get("params", {}).items())))
            if line not in seen:
                seen.add(line)
                out.append(f"{line} => {h.get('score') if h.get('score') is not None else h.get('outcome', 'error')}")
            if len(out) >= limit:
                break
        return out

    def _tried_on_base(self, role: str, base: dict, limit: int = 40) -> dict:
        """Что УЖЕ проверено от этой базы (любым источником: роль, плейбук, хост) — по одному изменению на строку
        с результатом. Раньше роль видела только склеенные полные наборы операций и в сравнении 28.11 повторяла
        одни и те же 5–6 идей: 481 из 657 предложений роли data — дубликаты."""
        bspec = base.get("spec") or {}
        model_keys = ("family", "params", "target_transform", "offset", "class_weight", "early_stopping_rounds")
        have = [_op_key(op) for op in bspec.get("features", [])]
        sign = 1 if self.agent.task.maximize else -1
        lines = []
        for h in self.agent.history:
            spec = h.get("spec")
            if not spec or h["id"] == base["id"]:
                continue
            same_model = all(spec.get(k) == bspec.get(k) for k in model_keys)
            same_feats = spec.get("features", []) == bspec.get("features", [])
            if role == "data" and same_model and not same_feats:
                now = [_op_key(op) for op in spec.get("features", [])]
                if now[:len(have)] != have and not set(now) < set(have):
                    continue  # не надстройка над базой и не удаление из неё
                added = [json.loads(x) for x in now if x not in have]
                removed = [json.loads(x) for x in have if x not in now]
                change = [f"+{o.get('op')}{o.get('cols') or o.get('pairs') or o.get('by') or ''}" for o in added] + \
                         [f"-{o.get('op')}{o.get('cols') or o.get('pairs') or o.get('by') or ''}" for o in removed]
            elif role == "model" and same_feats and not same_model:
                change = [f"{k}={spec.get(k)}" if k != "params" else
                          "params " + json.dumps({pk: pv for pk, pv in (spec.get("params") or {}).items()
                                                  if (bspec.get("params") or {}).get(pk) != pv}, ensure_ascii=False)
                          for k in model_keys if spec.get(k) != bspec.get(k)]
            else:
                continue
            result = h.get("outcome") or h.get("status")
            if h.get("score") is not None:
                result = f"{h['score']:.6g} ({'лучше' if sign * (h['score'] - base['score']) > 0 else 'хуже'} базы на " \
                         f"{abs(h['score'] - base['score']):.4g})"
            lines.append(f"{' & '.join(change)[:160]} => {result}")
        queued = [", ".join(p.aspects) for p in self.queue if p.base_id == base["id"] and p.role == role]
        out = {"base_id": base["id"], "already_tried_from_this_base": lines[-limit:], "queued_now": queued}
        if role == "data":
            out["ops_already_in_base"] = [f"{op.get('op')}{op.get('cols') or op.get('pairs') or op.get('by') or ''}"
                                          for op in bspec.get("features", [])]
        out["note"] = "не предлагай изменения из этих списков — повтор отсеивается без обучения и тратит запрос"
        return out

    def _base_view(self, b: dict) -> dict:
        return {"id": b["id"], "role_in_portfolio": b.get("role_in_portfolio"), "family": b["spec"].get("family"),
                "spec": b["spec"], "score": round(b["score"], 6), "fold_scores": [round(v, 6) for v in b["fold_scores"]],
                "seconds": b.get("seconds"), "best_iteration": b.get("best_iteration"),
                "stats": self.portfolio.stat(b["id"])}

    def context(self, role: str, focus: dict, bases: list[dict]) -> dict:
        a = self.agent
        diag = copy.deepcopy(a.diagnostics.get(focus["id"]) or (a.best["diagnostics"] if a.best["id"] == focus["id"] else {}))
        diag.pop("largest_errors", None)
        common = {"task": a.task.summary(), "validation": {"kind": a.split["kind"], "folds": len(a.split["folds"]),
                                                           "note": a.split["note"]},
                  "focus_base_id": focus["id"], "portfolio": [self._base_view(b) for b in bases],
                  "max_proposals": self.max_props,
                  "your_recent_rejections": self.rejections.get(role, []),
                  "aspect_stats": self._aspect_stats(role),
                  "budget": {"remaining_seconds": round(a.remaining), "typical_experiment_seconds": round(a._avg_experiment_seconds())}}
        if role == "data":
            keep = ("worst_segments", "per_class", "top_confusions", "feature_importance_top", "zero_importance_features",
                    "residuals", "error_by_target_decile", "signal_check")
            return {**common, "host_findings": a._findings()[:-1] if a.best else a._findings(),
                    "data_profile": _compact_profile(a.profile, limit=60), "train_test_shift": a._shift_for_llm(),
                    "focus_diagnostics": {k: diag[k] for k in keep if k in diag},
                    "relevant_history": self._relevant("data", focus), "tried_on_focus_base": self._tried_on_base("data", focus)}
        families: dict[str, dict] = {}
        sign = 1 if a.task.maximize else -1
        for h in a.history:
            if h.get("status") != "ok" or not h.get("spec"):
                continue
            f = h["spec"]["family"]
            st = families.setdefault(f, {"runs": 0, "best_id": None, "best_score": None, "best_fold_scores": None,
                                         "median_seconds": [], "best_params": None})
            st["runs"] += 1
            st["median_seconds"].append(h.get("seconds") or 0)
            if st["best_score"] is None or sign * h["score"] > sign * st["best_score"]:
                st.update(best_id=h["id"], best_score=h["score"], best_fold_scores=h["fold_scores"],
                          best_params=h["spec"].get("params"))
        for st in families.values():
            st["median_seconds"] = round(float(np.median(st["median_seconds"])), 1)
        keep = ("fit_vs_valid", "best_iteration", "per_class", "predicted_vs_true_class_share", "confidence",
                "residuals", "error_by_target_decile", "signal_check", "top_confusions")
        prof = a.profile
        return {**common, "results_by_family": families, "focus_diagnostics": {k: diag[k] for k in keep if k in diag},
                "data_summary": {"train_rows": prof.get("train_rows"), "n_features": prof.get("n_features"),
                                 "n_categorical": prof.get("n_categorical"), "target": prof.get("target")},
                "allowed_params": self._allowed_params(focus["spec"].get("family")),
                "relevant_history": self._relevant("model", focus), "tried_on_focus_base": self._tried_on_base("model", focus)}

    def _allowed_params(self, family):
        from agent_models import valid_params

        try:
            names = sorted(valid_params(family))
        except Exception:  # noqa: BLE001
            return {}
        if family == "lightgbm":
            import inspect

            import lightgbm as lgb

            names = sorted(set(inspect.signature(lgb.LGBMModel.__init__).parameters) - {"self", "kwargs"})
        return {family: [n for n in names if n not in {"self", "kwargs"}][:60]}

    # ---------- выбор фокуса ----------
    def _focus(self, role: str, bases: list[dict]) -> dict | None:
        open_ = [b for b in bases if (role, b["id"]) not in self.stopped and not self._cooling(role, b["id"])]
        if not open_:
            return None
        fresh = [b for b in open_ if not self.portfolio.exhausted(b["id"])] or open_
        leader = next((b for b in fresh if b.get("role_in_portfolio") == "leader"), None)
        queued_leader = sum(p.base_id == (self.agent.best or {}).get("id") for p in self.queue)
        if leader is not None and (self.runs - self.alt_runs + queued_leader) < self.leader_share * (self.runs + len(self.queue) + 1):
            return leader  # лидер недополучает запусков — спрашиваем про него
        if self.no_improve >= self.plateau and len(fresh) > 1:
            # Плато: лидер не меняется — фокус на альтернативу, где у роли меньше всего опытов.
            alts = [b for b in fresh if b.get("role_in_portfolio") != "leader"] or fresh
            choice = min(alts, key=lambda b: self.portfolio.stat(b["id"])["children"])
            self.no_improve = 0
            self.focus_switches += 1
            self.agent.log(f"Плато: {self.plateau} опытов без нового лидера — роль {role} переключена на базу {choice['id']}")
            return choice
        self.focus_turn[role] += 1
        return fresh[self.focus_turn[role] % len(fresh)]

    # ---------- запросы ----------
    def _cooling(self, role: str, base_id: str) -> bool:
        """База закрыта для роли после ответа из повторов: до N-го запроса роли ИЛИ до момента времени —
        что раньше. Раньше пауза мерилась только числом запросов и не истекала, если у роли не было других баз."""
        until = self.cooldown.get((role, base_id))
        if until is None:
            return False
        until_request, until_time = until if isinstance(until, tuple) else (until, float("inf"))
        return self.role_stats[role]["requests"] < until_request and time.time() < until_time

    def _llm_seconds(self) -> float:
        times = self.agent.llm_seconds[-10:]
        return float(np.median(times)) if times else 30.0

    def _free_slots(self) -> int:
        """Мест в очереди с учётом мест, зарезервированных под ответы в пути (после разбиения на опыты)."""
        reserved = sum(max(0, r.reserved - r.used) for r in self.inflight.values())
        return self.queue_size - len(self.queue) - reserved

    def _can_ask(self, role: str) -> bool:
        a = self.agent
        if role in self.inflight or time.time() < self.paused_until[role]:
            return False
        if a.llm is None or not a.llm.available or a._llm_ahead_of_pace():
            return False
        # Ответ должен успеть прийти и хотя бы один опыт — выполниться до финала: иначе запрос оплачен впустую.
        if a.remaining - a._refit_estimate() - 10 < self._llm_seconds() + a._avg_experiment_seconds():
            return False
        # Место хотя бы под одно исполняемое предложение; размер запроса подстраивается под свободные места.
        return self._free_slots() >= 1 and a._can_start_experiment()

    def _role_order(self) -> list[str]:
        roles = list(self.roles)
        k = self.dispatch_turn % len(roles)
        return roles[k:] + roles[:k]

    def _dispatch(self) -> None:
        bases = self.portfolio.bases()
        if not bases:
            return
        sent = False
        for role in self._role_order():  # первой спрашивает то data, то model — никто не занимает очередь постоянно
            if not self._can_ask(role):
                continue
            focus = self._focus(role, bases)
            if focus is None:
                continue
            reserved = max(1, min(self.max_props, self._free_slots()))
            payload = self.context(role, focus, bases)
            payload["max_proposals"] = reserved
            self.requests += 1
            sent = True
            req = Request(request_id=f"req_{self.requests:03d}", role=role, focus_id=focus["id"],
                          leader_id=(self.agent.best or {}).get("id"),
                          bases={b["id"]: copy.deepcopy(b["spec"]) for b in bases}, sent_at=time.time(), future=Future(),
                          reserved=reserved)
            # своя копия исследователя на запрос: брошенный по таймауту запрос не перепутает номера вызовов нового
            researcher = req.researcher = copy.copy(self.roles[role])

            def call(req=req, researcher=researcher, payload=payload):
                with self.semaphore:  # не больше AGENT_LLM_CONCURRENCY одновременных запросов
                    req.started_at[0] = time.time()
                    try:
                        researcher.request_id = req.request_id
                        req.future.set_result(researcher.propose(payload))
                    except BaseException as exc:  # noqa: BLE001
                        req.future.set_exception(exc)

            threading.Thread(target=call, daemon=True).start()
            self.inflight[role] = req
            self.role_stats[role]["requests"] += 1
            self.agent.log(f"Запрос {req.request_id} → роль {role}, база {focus['id']} (лидер {req.leader_id}), "
                           f"мест под ответ {reserved}")
        if sent:
            self.dispatch_turn += 1

    def _fail(self, role: str, kind: str, req: Request, error: str) -> None:
        self.failures[role] += 1
        self.role_stats[role][kind] += 1
        self.agent.errors.append(f"{role}: {error}"[:300])
        self.agent.journal({"kind": "role_request", "request_id": req.request_id, "role": role, "status": kind,
                            "base_experiment_id": req.focus_id, "leader_at_request": req.leader_id,
                            "error": error[:500], "seconds": round(time.time() - req.sent_at, 1)})
        self.agent.log(f"Роль {role} ({req.request_id}): {kind} — {error[:200]}; поиск продолжается")
        if self.failures[role] >= 3:
            self.paused_until[role] = time.time() + self.pause
            self.failures[role] = 0
            self.agent.log(f"Три сбоя роли {role} подряд — пауза {self.pause:.0f}s, работают другая роль и плейбук")

    def _collect(self) -> None:
        now = time.time()
        for role, req in list(self.inflight.items()):
            if not req.future.done():
                started = req.started_at[0]
                if started is not None and now - started > self.role_timeout:
                    del self.inflight[role]
                    req.abandoned = True
                    req.status = "timeout"
                    self.abandoned.append(req)
                    self._fail(role, "timeout", req, f"нет ответа за {self.role_timeout:.0f}s")
                continue
            del self.inflight[role]
            try:
                answer = req.future.result()
            except (LLMError, ValueError, ValidationError) as exc:
                kind = "llm_error" if isinstance(exc, LLMError) else "invalid_response"
                req.status = kind
                self._fail(role, kind, req, f"{type(exc).__name__}: {exc}")
                continue
            except Exception as exc:  # noqa: BLE001
                req.status = "llm_error"
                self._fail(role, "llm_error", req, f"{type(exc).__name__}: {exc}")
                continue
            req.status = "ok"
            self.failures[role] = 0
            self.role_stats[role]["ok"] += 1
            self.agent.llm_seconds.append(now - req.sent_at)
            self.handle_answer(req, answer)

    def handle_answer(self, req: Request, answer: dict) -> list[Prepared]:
        """Ответ роли -> подготовленные опыты в очереди. База — та, что видел исследователь (снимок запроса)."""
        a = self.agent
        role = req.role
        a.journal({"round": req.request_id, "researcher": f"llm-{role}", "kind": "role_request", "status": "ok",
                   "role": role, "request_id": req.request_id, "base_experiment_id": req.focus_id,
                   "leader_at_request": req.leader_id, "leader_at_receipt": (a.best or {}).get("id"),
                   "analysis": answer.get("analysis"), "stop": bool(answer.get("stop")),
                   "experiments": [{"hypothesis": p.get("hypothesis"), "expected": p.get("expected_effect"),
                                    "spec": p.get("change"), "base_experiment_id": p.get("base_experiment_id")}
                                   for p in answer.get("proposals", [])],
                   "new_operations": answer.get("new_operations"),
                   "llm_calls": list(getattr(req.researcher or self.roles[role], "round_calls", [])),
                   "seconds": round(time.time() - req.sent_at, 1)})
        if answer.get("analysis"):
            a.log(f"Анализ ({role}, {req.request_id}): {str(answer['analysis'])[:300]}")
        for op in answer.get("new_operations") or []:
            self.new_operations.append({"role": role, "request_id": req.request_id, **op})
            self._count("new_operation")
            a.journal({"kind": "new_operation", "role": role, "request_id": req.request_id, **op,
                       "status": "logged_not_executed", "reason": "новые операции предобработки отложены (MVP): "
                                                                 "исполняются только существующие декларативные операции"})
        if answer.get("stop"):
            self.stopped.add((role, req.focus_id))
            a.log(f"Роль {role} остановила своё направление на базе {req.focus_id} (поиск продолжается)")
        by_id = {h["id"]: h for h in a.history}
        out = []
        # повторы и отклонённые правилами — оба значат «роль крутится на месте»: запросы оплачены впустую
        dup_before = sum(self.counts.get(k, 0) for k in ("duplicate", "rejected_rule", "invalid_spec"))
        n_items = len(answer.get("proposals") or [])
        for i, item in enumerate(answer.get("proposals") or []):
            self.proposals += 1
            self.role_stats[role]["proposals"] += 1
            if i >= self.max_props:
                self._journal_proposal(req, i, item, "dropped", f"лимит {self.max_props} предложений на ответ")
                continue
            base_id = item.get("base_experiment_id") or req.focus_id
            if base_id in req.bases:
                base_spec = req.bases[base_id]
            elif by_id.get(base_id, {}).get("status") == "ok" and by_id[base_id].get("spec"):
                base_spec = copy.deepcopy(by_id[base_id]["spec"])  # ссылка на конкретную сохранённую конфигурацию
            else:
                self._journal_proposal(req, i, item, "invalid_spec", f"неизвестная или неуспешная база {base_id}")
                continue
            if not str(item.get("hypothesis") or "").strip() or not str(item.get("observation") or "").strip():
                self._journal_proposal(req, i, item, "invalid_spec", "нет гипотезы или ссылки на наблюдение")
                continue
            change = item.get("change") or {}
            foreign = sorted(set(change) - set(ROLE_FIELDS[role])) if isinstance(change, dict) else ["<не объект>"]
            if foreign:  # до разбиения: иначе чужие поля молча потерялись бы
                self._journal_proposal(req, i, item, "invalid_spec", f"поля {foreign} вне зоны роли {role}")
                continue
            aspects = change_aspects(role, change, base_spec) if isinstance(change, dict) else []
            parts = [(change, aspects, "")]
            # Независимые части изменения (зависимые — уже вместе: combine + лаг по его столбцу, семейство + таргет)
            groups = split_change(role, change, base_spec, a.all_X.head(200), a.task.cat_cols) if isinstance(change, dict) else []
            if len(groups) > 2 or (len(groups) == 2 and not str(item.get("interaction") or "").strip()):
                # Не отклоняем, а раскладываем на опыты по независимым частям: эффект каждой интерпретируем.
                parts = [(c, change_aspects(role, c, base_spec), f"разбито из {len(groups)} независимых частей {aspects}")
                         for c in groups]
                self._count("split")
            budget_left = req.reserved - req.used  # места, зарезервированные под этот ответ
            if len(parts) > budget_left:
                for c, asp, note in parts[budget_left:]:
                    self._journal_proposal(req, i, {**item, "change": c}, "dropped",
                                           f"резерв ответа исчерпан ({req.reserved} мест после разбиения)")
                parts = parts[:max(0, budget_left)]
            for j, (sub, sub_aspects, note) in enumerate(parts):
                pid = f"{req.request_id}.{i}" + (f".{j}" if len(parts) > 1 else "")
                p = self._prepare(req, i, item, base_id, base_spec, sub, sub_aspects, note, pid)
                if p is not None:
                    req.used += 1
                    out.append(p)
        dups = sum(self.counts.get(k, 0) for k in ("duplicate", "rejected_rule", "invalid_spec")) - dup_before
        if n_items >= 2 and dups / n_items >= self.dup_share:
            # Роль крутит одно и то же на этой базе: закрываем базу для неё на 3 запроса — не платим за повторы.
            until = (self.role_stats[role]["requests"] + 3, time.time() + max(60.0, 3 * self._llm_seconds()))
            self.cooldown[(role, req.focus_id)] = until
            self._count("dup_cooldown")
            a.log(f"Роль {role}: {dups} из {n_items} предложений — повторы или отклонены; база {req.focus_id} "
                  f"закрыта для неё на 3 запроса или {until[1] - time.time():.0f}s")
        return out

    RANKING_METRICS = {"roc_auc", "average_precision", "log_loss"}

    def _model_rules(self, change: dict, base_spec: dict, aspects: list) -> None:
        """Правила хоста для модельной роли (по сравнению 28.11: медианный проигрыш базе −0.24 MAE, 4 раза подряд
        LightGBM вместо линейной модели −2.3, 9 раз веса классов при ROC-AUC, log1p при skew 0.16)."""
        a = self.agent
        sign = 1 if a.task.maximize else -1
        fam = change.get("family")
        if fam and fam != base_spec.get("family") and a.best:
            runs = [h for h in a.history if h.get("status") == "ok" and (h.get("spec") or {}).get("family") == fam]
            if len(runs) >= 2:
                best = max(runs, key=lambda h: sign * h["score"])
                gap = sign * (a.best["score"] - best["score"]) / (abs(a.best["score"]) or 1.0)
                if gap > self.family_gap:
                    raise ProposalError("rejected_rule", f"семейство {fam}: {len(runs)} опытов, лучший {best['score']:.5g} "
                                                         f"хуже лидера на {gap:.1%} — смена семейства не обоснована")
        if change.get("class_weight") not in (None, "none") and a.task.metric in self.RANKING_METRICS:
            raise ProposalError("rejected_rule", f"веса классов почти не меняют метрику ранжирования {a.task.metric}")
        if change.get("target_transform") not in (None, "none") and a.task.metric not in ("rmsle",):
            skew = (a.profile.get("target") or {}).get("skew")
            if skew is not None and abs(skew) < 0.75:
                raise ProposalError("rejected_rule", f"таргет почти симметричен (skew {skew}) — преобразование таргета не нужно")
        for st in self._aspect_stats("model"):
            key = aspects[0] if aspects and aspects[0].startswith("family") else (aspects[0].split(" ")[0].split("->")[0] if aspects else "")
            if st["change"] == key and key != "params" and st["tried"] >= 3 and st["better_than_base"] == 0:
                raise ProposalError("rejected_rule", f"изменение «{key}» уже {st['tried']} раз было хуже базы")

    def _prepare(self, req, i, item, base_id, base_spec, change, aspects, note, pid) -> Prepared | None:
        a = self.agent
        sub_item = {**item, "change": change}
        extra = {"split_note": note, "proposal_part": pid} if note else None
        try:
            if req.role == "model":
                self._model_rules(change, base_spec, aspects)
            spec = build_spec(a, req.role, change, base_spec)
            if not aspects:
                raise ProposalError("invalid_spec", "изменение не затрагивает ни одного аспекта базы")
        except ProposalError as exc:
            self._journal_proposal(req, i, sub_item, exc.status, str(exc), extra=extra)
            if exc.status == "new_operation":
                self.new_operations.append({"role": req.role, "request_id": req.request_id, "name": "custom",
                                            "description": item.get("hypothesis")})
            return None
        key = json.dumps(spec, sort_keys=True)  # sort_keys не трогает порядок списков: порядок операций сохраняется
        if key in a.seen_specs or key in self.queued_keys:
            self._journal_proposal(req, i, sub_item, "duplicate", "такая полная конфигурация уже проверена или в очереди",
                                   spec=spec, extra=extra)
            return None
        if len(self.queue) >= self.queue_size:
            self._journal_proposal(req, i, sub_item, "dropped", f"очередь заполнена ({self.queue_size})", spec=spec, extra=extra)
            return None
        # часть разбитого предложения: своя формулировка проверяемого изменения + исходная гипотеза как контекст
        hyp = (f"Часть предложения {pid}: проверяем только {', '.join(aspects)}. Исходная гипотеза: "
               if note and aspects else "") + str(item.get("hypothesis"))[:500]
        p = Prepared(proposal_id=pid, role=req.role, request_id=req.request_id, index=i, base_id=base_id,
                     base_spec=copy.deepcopy(base_spec), spec=spec, key=key, hypothesis=hyp,
                     observation=str(item.get("observation"))[:500], expected=str(item.get("expected_effect") or "")[:300],
                     interaction=str(item.get("interaction") or "")[:300], aspects=aspects,
                     leader_at_request=req.leader_id, change=change)
        self.queue.append(p)
        self.queued_keys.add(key)
        self._journal_proposal(req, i, sub_item, "queued", spec=spec, prepared=p, extra=extra)
        return p

    # ---------- исполнение ----------
    def _expected_seconds(self, p: Prepared) -> float:
        """Ожидаемое время опыта: медиана опытов того же семейства (дорогое семейство съедает бюджет)."""
        fam = p.spec.get("family")
        times = [h["seconds"] for h in self.agent.history[-200:]
                 if h.get("status") == "ok" and (h.get("spec") or {}).get("family") == fam and h.get("seconds")]
        return float(np.median(times)) if times else self.agent._avg_experiment_seconds()

    def _pick(self) -> Prepared | None:
        if not self.queue:
            return None
        a = self.agent
        leader = (a.best or {}).get("id")
        want_alt = self.alt_runs < self.alt_share * (self.runs + 1)
        want_leader = (self.runs - self.alt_runs) < self.leader_share * (self.runs + 1)
        now = time.time()
        room = a.remaining - a._refit_estimate() - 10

        def priority(p: Prepared) -> float:
            # дешёвые и давно ждущие — раньше: при опытах в 3 с и в 60 с счёт по штукам плохо отражает бюджет
            return self._expected_seconds(p) / (1.0 + (now - p.queued_at) / 120.0)

        fits = [p for p in self.queue if self._expected_seconds(p) <= max(room, 0)] or list(self.queue)
        for wanted, match in ((want_alt, lambda p: p.base_id != leader), (want_leader, lambda p: p.base_id == leader)):
            if wanted:
                cands = [p for p in fits if match(p)]
                if cands:
                    p = min(cands, key=priority)
                    self.queue.remove(p)
                    return p
        p = min(fits, key=priority)
        self.queue.remove(p)
        return p

    def execute(self, p: Prepared) -> dict:
        a = self.agent
        self.queued_keys.discard(p.key)
        by_id = {h["id"]: h for h in a.history}
        base = by_id.get(p.base_id) or {}
        leader = (a.best or {}).get("id")
        record = a.run_experiment(
            p.hypothesis, p.spec, f"llm-{p.role}", base_spec=p.base_spec,
            proposal={"round": p.request_id, "index": p.index},
            # сравнение с базой — на полной точности (score_raw), а не на округлённых до 6 знаков числах журнала
            base={"id": p.base_id, "score": base.get("score_raw", base.get("score")),
                  "fold_scores": base.get("fold_scores_raw", base.get("fold_scores"))} if base.get("score") is not None else None,
            meta={"role": p.role, "proposal_id": p.proposal_id, "base_id": p.base_id, "request_id": p.request_id,
                  "observation": p.observation, "expected_effect": p.expected, "interaction": p.interaction,
                  "aspects": p.aspects, "leader_at_request": p.leader_at_request, "leader_at_run": leader,
                  "base_is_leader_at_run": p.base_id == leader})
        self.runs += 1
        if p.base_id != leader:
            self.alt_runs += 1
        self.bases_used.add(p.base_id)
        self.role_stats[p.role]["executed"] += 1
        self._count(f"run:{record.get('outcome')}")
        self.portfolio.record_result(p.base_id, record, a.task.maximize)
        if record.get("outcome") == "improved":
            self.role_stats[p.role]["improved"] += 1
        self._after_run(record)
        return record

    def _after_run(self, record: dict) -> None:
        if record.get("outcome") == "improved":
            self.no_improve = 0
        elif record.get("status") == "ok":
            self.no_improve += 1

    def _idle_move(self) -> bool:
        """Пока роли думают и очередь пуста — ход плейбука (процессор не простаивает)."""
        a = self.agent
        n = len(a.history)
        moved = a._playbook_move("multi-agent: очередь пуста")
        if moved and len(a.history) > n:
            self._after_run(a.history[-1])
        return moved

    def run(self) -> None:
        a = self.agent
        a.log(f"Multi-agent: роли {list(self.roles)}, до {self.portfolio.n_alt} альтернативных баз, очередь "
              f"{self.queue_size}, резерв альтернатив {self.alt_share:.0%}, таймаут роли {self.role_timeout:.0f}s")
        playbook_empty = False
        while a._can_start_experiment():
            self._collect()
            self._dispatch()
            item = self._pick()
            if item is not None:
                self.execute(item)
                continue
            if self.inflight:
                if playbook_empty or not self._idle_move():
                    playbook_empty = True
                    self._wait(min(2.0, max(0.1, a.remaining - a._refit_estimate() - 10)))
                continue
            # очередь пуста и никто не думает: роли на паузе / исчерпали направления / бюджет LLM
            if not playbook_empty and self._idle_move():
                continue
            playbook_empty = True
            waiting = [t for t in self.paused_until.values() if t > time.time()]
            llm_ok = a.llm is not None and a.llm.available
            bases = self.portfolio.bases()
            open_dirs = any((r, b["id"]) not in self.stopped for r in self.roles for b in bases)
            cooling = open_dirs and not any((r, b["id"]) not in self.stopped and not self._cooling(r, b["id"])
                                            for r in self.roles for b in bases)
            no_time = a.remaining - a._refit_estimate() - 10 < self._llm_seconds() + a._avg_experiment_seconds()
            if llm_ok and open_dirs and no_time:
                a.log("Multi-agent: до финала не успеть получить ответ роли и провести опыт — поиск завершён")
                break
            if llm_ok and open_dirs and (waiting or cooling or a._llm_ahead_of_pace()):
                time.sleep(min(2.0, max(0.1, a.remaining)))
                continue
            if llm_ok and open_dirs:
                continue  # следующий виток отправит запрос
            a.log("Multi-agent: направления ролей исчерпаны и плейбук пуст — хост завершает поиск")
            break
        # У каждого отправленного запроса — конечный статус в журнале, включая ответы после остановки поиска
        for req in list(self.inflight.values()):
            req.abandoned = True
            req.status = "late_answer_ignored" if req.future.done() else "abandoned_at_stop"
            a.journal({"kind": "role_request", "request_id": req.request_id, "role": req.role, "status": req.status,
                       "base_experiment_id": req.focus_id, "seconds": round(time.time() - req.sent_at, 1),
                       "reason": "поиск остановлен (бюджет)"})
        for req in self.abandoned:
            if req.future.done():
                a.journal({"kind": "role_request", "request_id": req.request_id, "role": req.role,
                           "status": "late_answer_ignored", "base_experiment_id": req.focus_id,
                           "reason": f"ответ пришёл после таймаута {self.role_timeout:.0f}s"})
        if self.queue:
            for p in self.queue:
                a.journal({"kind": "proposal", "proposal_id": p.proposal_id, "role": p.role, "request_id": p.request_id,
                           "base_experiment_id": p.base_id, "status": "not_run", "reason": "закончился бюджет поиска"})
                self._count("not_run")

    def _wait(self, seconds: float) -> None:
        futures = [r.future for r in self.inflight.values()]
        if not futures:
            time.sleep(seconds)
            return
        from concurrent.futures import FIRST_COMPLETED, wait

        wait(futures, timeout=seconds, return_when=FIRST_COMPLETED)

    def summary(self) -> dict:
        a = self.agent
        ok = [h for h in a.history if h.get("status") == "ok"]
        return {"roles": self.role_stats, "requests": self.requests, "proposals": self.proposals,
                "proposal_status": dict(sorted(self.counts.items())), "runs_from_roles": self.runs,
                "runs_on_alternatives": self.alt_runs, "bases_used": sorted(self.bases_used),
                "focus_switches": self.focus_switches, "unique_ok_experiments": len(ok),
                "new_operations_logged": len(self.new_operations),
                "portfolio_final": [{"id": b["id"], "role": b.get("role_in_portfolio"), "family": b["spec"].get("family"),
                                     "score": round(b["score"], 6), **self.portfolio.stat(b["id"])}
                                    for b in self.portfolio.bases()]}
