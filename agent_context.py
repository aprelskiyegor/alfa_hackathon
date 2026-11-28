"""Контекст для LLM-исследователя: память одного запуска, роли и бюджет запроса.

Что делает модуль:
1. Индекс опытов запуска (ExperimentIndex) — строится в памяти по той же истории, что пишется в
   experiments.jsonl. Для каждого опыта: что он менял (данные / модель), какие столбцы и параметры трогал,
   чем кончился (улучшение / не лучше / шум / ошибка). Записи старого формата и записи с ошибками
   читаются без падений; сами записи не меняются.
2. Роли исследователя (ROLES): «по данным» (признаки, предобработка, шум в метках) и «по моделям»
   (семейство, гиперпараметры, преобразование таргета, веса). Один и тот же журнал даёт им разный
   набор опытов: каждой роли нужны опыты своего типа и опыты по тем столбцам/семействам, на которых
   сейчас сосредоточена ошибка лучшей модели. Поэтому давний отрицательный опыт по «проблемному»
   столбцу попадает в контекст, даже если его нет среди лучших и последних.
3. Сборка запроса блоками (build_context). Обязательный минимум не сокращается: правила ответа
   (системный промпт), задача и метрика, условия валидации, сведения о выбранной базе, роль, бюджет,
   ID включённых опытов. Остальные блоки сокращаются по плану роли: сначала менее релевантные опыты
   и необязательные подробности, потом описание задачи и профиль колонок. Если обязательный минимум
   сам не влезает в лимит — ContextOverflow (это LLMError: цикл агента отдаёт раунд offline-плейбуку).
4. Бюджет считается для всего запроса (system + user) с резервом под повторный запрос после ошибки
   JSON: повтор (тот же запрос + обрезанный ответ модели + короткое замечание) тоже укладывается в лимит.
5. Диагностика вызова: профиль роли, размер запроса (символы и оценка токенов), ID включённых опытов
   и причины их выбора, сокращённые блоки. Оценка токенов калибруется по фактическому prompt_tokens,
   который возвращает провайдер.

Границы: память только одного запуска, без SQLite, векторного поиска и суммаризации истории LLM.
Отключить и вернуться к прежней сборке: AGENT_CONTEXT=legacy.
"""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field

from agent_llm import LLMError

# ======================================================================================
# Роли
# ======================================================================================

# Поля применённых изменений (record["applied"]) и спецификации, которые относятся к данным / к модели.
DATA_APPLIED = ("added_ops", "removed_ops", "columns", "dropped_constant_columns", "noise_filter", "target_clip")
MODEL_APPLIED = ("family", "params", "target_transform", "offset", "class_weight", "early_stopping_rounds")


@dataclass(frozen=True)
class RoleProfile:
    name: str
    title: str
    kind: str  # тип опытов, которые роль считает своими: "data" | "model"
    instruction: str
    cut_plan: tuple  # порядок сокращения необязательных блоков: (блок, уровень)
    max_items: int = 24  # опытов в контексте до сокращения


# Уровни блоков (индекс в cut_plan): 0 — полностью; дальше — короче; последний — блок убран/минимален.
_DATA_PLAN = (
    ("experiments", 1), ("best", 1), ("already_tried", 1), ("allowed_params", 1), ("previous_errors", 1),
    ("experiments", 2), ("task_description", 1), ("knowledge", 1), ("best", 2), ("train_test_shift", 1),
    ("experiments", 3), ("already_tried", 2), ("data_profile", 1), ("experiments", 4), ("task_description", 2),
    ("data_profile", 2), ("host_findings", 1), ("experiments", 5), ("best", 3), ("data_profile", 3),
    ("already_tried", 3), ("task_description", 3), ("previous_errors", 2), ("host_findings", 2),
    ("experiments", 6), ("data_profile", 4),
)
_MODEL_PLAN = (
    ("experiments", 1), ("best", 1), ("already_tried", 1), ("data_profile", 1), ("previous_errors", 1),
    ("experiments", 2), ("task_description", 1), ("data_profile", 2), ("best", 2), ("train_test_shift", 1),
    ("experiments", 3), ("knowledge", 1), ("already_tried", 2), ("experiments", 4), ("task_description", 2),
    ("data_profile", 3), ("host_findings", 1), ("experiments", 5), ("best", 3), ("allowed_params", 1),
    ("already_tried", 3), ("task_description", 3), ("previous_errors", 2), ("host_findings", 2),
    ("experiments", 6), ("data_profile", 4),
)

ROLES = {
    "data": RoleProfile(
        name="data", title="исследователь по данным", kind="data",
        instruction=("Твоя роль в этом раунде — исследователь по ДАННЫМ: предлагай изменения признаков и "
                     "предобработки (features, remove_features с extends_best, noise_filter, target_clip). "
                     "Семейство и гиперпараметры лучшей модели не меняй. Опыты в experiments подобраны под эту "
                     "роль: среди них есть давние неудачи по тем же столбцам — не повторяй их."),
        cut_plan=_DATA_PLAN),
    "model": RoleProfile(
        name="model", title="исследователь по моделям", kind="model",
        instruction=("Твоя роль в этом раунде — исследователь по МОДЕЛЯМ: предлагай смену семейства, "
                     "гиперпараметры (только из allowed_params), target_transform, offset, class_weight, "
                     "early_stopping_rounds; признаки лучшей модели сохраняй (extends_best). Опыты в experiments "
                     "подобраны под эту роль: среди них есть давние неудачи тех же семейств и параметров — не "
                     "повторяй их."),
        cut_plan=_MODEL_PLAN),
}


def role_order() -> list[str]:
    """Порядок ролей по раундам: AGENT_LLM_ROLES=data,model (по умолчанию) или одна роль."""
    names = [r.strip() for r in os.getenv("AGENT_LLM_ROLES", "data,model").split(",") if r.strip() in ROLES]
    return names or ["data", "model"]


# ======================================================================================
# Индекс опытов одного запуска
# ======================================================================================

_COL_KEYS = ("cols", "by")


def _spec_columns(spec) -> set[str]:
    cols: set[str] = set()
    if not isinstance(spec, dict):
        return cols
    for op in spec.get("features") or []:
        if not isinstance(op, dict):
            continue
        for key in _COL_KEYS:
            cols.update(c for c in op.get(key) or [] if isinstance(c, str))
        for pair in op.get("pairs") or []:
            if isinstance(pair, (list, tuple)):
                cols.update(c for c in pair if isinstance(c, str))
        if op.get("op") == "custom":
            cols.update(re.findall(r"df\[['\"]([^'\"]+)['\"]\]", str(op.get("code", ""))))
    return cols


def _applied_columns(applied) -> set[str]:
    """Столбцы из строк вида "target_encode['district_id']" в applied.added_ops/removed_ops."""
    cols: set[str] = set()
    if not isinstance(applied, dict):
        return cols
    for key in ("added_ops", "removed_ops"):
        for item in applied.get(key) or []:
            cols.update(re.findall(r"'([^']+)'", str(item)))
    return cols


@dataclass
class Entry:
    position: int  # номер в истории (0 — первый опыт)
    id: str
    kinds: frozenset
    columns: frozenset
    family: str | None
    params: frozenset
    outcome: str  # improved | worse | noise | error | unknown
    score: float | None
    signature: str
    hypothesis: str = ""
    reasons: list = field(default_factory=list)


def _outcome(record: dict) -> str:
    status = record.get("status")
    verdict = str(record.get("verdict") or "")
    if status not in (None, "ok"):
        return "error"
    if record.get("error") and record.get("score") is None:
        return "error"
    if verdict.startswith("улучшение"):
        return "improved"
    if "шум" in verdict:
        return "noise"
    if status == "ok" and record.get("score") is not None:
        return "worse"
    return "unknown"


def _kinds(record: dict) -> set[str]:
    applied = record.get("applied") if isinstance(record.get("applied"), dict) else None
    spec = record.get("spec") if isinstance(record.get("spec"), dict) else {}
    kinds: set[str] = set()
    if applied and "nothing" not in applied:
        if any(k in applied for k in DATA_APPLIED):
            kinds.add("data")
        if any(k in applied for k in MODEL_APPLIED):
            kinds.add("model")
    elif applied is None and spec:  # запись старого формата: applied нет — судим по спецификации
        if spec.get("features"):
            kinds.add("data")
        if spec.get("params") or spec.get("family") not in (None, "lightgbm"):
            kinds.add("model")
    if spec.get("noise_filter") or spec.get("target_clip"):
        kinds.add("data")
    if not kinds:
        text = str(record.get("hypothesis") or "").lower()
        if any(w in text for w in ("признак", "feature", "столб", "колонк", "пропуск", "кодиров")):
            kinds.add("data")
        if any(w in text for w in ("catboost", "lightgbm", "xgboost", "histgb", "линейн", "параметр", "семейств")):
            kinds.add("model")
    return kinds or {"other"}


def _signature(record: dict) -> str:
    spec = record.get("spec")
    if not isinstance(spec, dict):
        return f"nospec:{str(record.get('hypothesis') or '')[:80]}"
    return json.dumps(spec, sort_keys=True, ensure_ascii=False, default=str)


class ExperimentIndex:
    """Индекс опытов в памяти. Пересобирается по истории состояния — это сотни записей, доли секунды."""

    def __init__(self, history: list):
        self.records: list[dict] = [r for r in history or [] if isinstance(r, dict)]
        self.entries: list[Entry] = []
        for i, r in enumerate(self.records):
            spec = r.get("spec") if isinstance(r.get("spec"), dict) else {}
            score = r.get("score")
            self.entries.append(Entry(
                position=i, id=str(r.get("id") or f"rec_{i + 1:03d}"), kinds=frozenset(_kinds(r)),
                columns=frozenset(_spec_columns(spec) | _applied_columns(r.get("applied"))),
                family=spec.get("family"), params=frozenset((spec.get("params") or {}).keys()),
                outcome=_outcome(r), score=float(score) if isinstance(score, (int, float)) else None,
                signature=_signature(r), hypothesis=str(r.get("hypothesis") or "")))

    def __len__(self) -> int:
        return len(self.entries)


# ======================================================================================
# Фокус роли и релевантность
# ======================================================================================

def role_focus(role: RoleProfile, state: dict) -> dict:
    """На что сейчас смотреть роли: столбцы, где сосредоточена ошибка лучшей модели, или её модель."""
    best = state.get("best") or {}
    spec = best.get("spec") or {}
    diag = best.get("diagnostics") or {}
    if role.kind == "data":
        cols: list[str] = []
        for seg in diag.get("worst_segments") or []:
            if isinstance(seg, dict) and seg.get("feature"):
                cols.append(str(seg["feature"]))
        cols += [str(c) for c in list((diag.get("feature_importance_top") or {}).keys())[:8]]
        shift = state.get("shift") or {}
        for item in (shift.get("top_shifted_features") or [])[:5]:
            cols.append(str(item.get("feature") if isinstance(item, dict) else item))
        cols += sorted(_spec_columns(spec))
        return {"columns": list(dict.fromkeys(c for c in cols if c))[:20]}
    families = [spec.get("family")] if spec.get("family") else []
    return {"family": families, "params": sorted((spec.get("params") or {}).keys())[:12],
            "target_transform": spec.get("target_transform"), "class_weight": spec.get("class_weight")}


def _relevance(entry: Entry, role: RoleProfile, focus: dict, n: int, best_id) -> tuple[float, list[str]]:
    score, why = 0.0, []
    own = role.kind in entry.kinds
    if own:
        score += 3.0
        why.append("свой тип опыта")
    if role.kind == "data":
        hit = sorted(entry.columns & set(focus.get("columns") or []))
        if not hit:  # гипотеза могла называть столбец словами, а spec — через custom
            text = entry.hypothesis
            hit = [c for c in focus.get("columns") or [] if len(c) > 3 and c in text][:3]
        if hit:
            score += 2.0 + min(len(hit), 3)
            why.append("те же столбцы: " + ", ".join(hit[:3]))
    else:
        if entry.family and entry.family in (focus.get("family") or []):
            score += 2.0
            why.append(f"то же семейство {entry.family}")
        shared = sorted(entry.params & set(focus.get("params") or []))
        if shared:
            score += min(len(shared), 2)
            why.append("те же параметры: " + ", ".join(shared[:3]))
    if entry.outcome in ("worse", "noise") and own:
        score += 2.0
        why.append("отрицательный результат" if entry.outcome == "worse" else "в пределах шума")
    elif entry.outcome == "error" and own:
        score += 1.0
        why.append("ошибка выполнения")
    elif entry.outcome == "improved":
        score += 2.5
        why.append("шаг к лучшей модели")
    if entry.id == best_id:
        score += 5.0
        why.append("лучшая модель")
    score += 1.0 * (entry.position + 1) / max(n, 1)  # при прочих равных — свежее
    return score, why


def select_experiments(index: ExperimentIndex, role: RoleProfile, state: dict, max_items: int | None = None,
                       best_n: int = 3, recent_n: int = 4) -> list[Entry]:
    """Опыты для контекста роли в порядке важности (первые — последними уходят при сокращении).

    Якоря: лучшая модель, несколько лучших и последних опытов. Остальное — по релевантности роли,
    без повторов одной и той же спецификации."""
    max_items = max_items or role.max_items
    if not index.entries:
        return []
    best_id = (state.get("best") or {}).get("id")
    focus = role_focus(role, state)
    maximize = bool((state.get("task") or {}).get("maximize"))
    n = len(index.entries)
    scored = []
    for e in index.entries:
        value, why = _relevance(e, role, focus, n, best_id)
        scored.append((value, e, why))
    chosen: dict[str, Entry] = {}

    def take(e: Entry, reason: str, extra: list | None = None):
        if e.id in chosen:
            if reason not in chosen[e.id].reasons:
                chosen[e.id].reasons.append(reason)
            return
        item = copy.copy(e)
        item.reasons = [reason] + list(extra or [])
        chosen[e.id] = item

    for e in index.entries:
        if e.id == best_id:
            take(e, "лучшая модель")
    ok = [e for e in index.entries if e.score is not None and e.outcome != "error"]
    for e in sorted(ok, key=lambda e: e.score, reverse=maximize)[:best_n]:
        take(e, "среди лучших")
    for e in index.entries[-recent_n:]:
        take(e, "последний")
    seen_signatures = {e.signature for e in chosen.values()}
    for value, e, why in sorted(scored, key=lambda t: (-t[0], -t[1].position)):
        if len(chosen) >= max_items:
            break
        if e.id in chosen or e.signature in seen_signatures:
            continue
        seen_signatures.add(e.signature)
        take(e, "по роли", why)
    # порядок важности: якоря (лучшая > среди лучших > последний), затем по убыванию релевантности
    rank = {e.id: v for v, e, _ in scored}
    anchor = {"лучшая модель": 0, "среди лучших": 1, "последний": 2}
    return sorted(chosen.values(), key=lambda e: (min(anchor.get(r, 3) for r in e.reasons), -rank.get(e.id, 0.0)))


def _experiment_item(record: dict, entry: Entry, detail: str) -> dict:
    """Опыт для промпта (копия; запись журнала не меняется)."""
    item = {"id": entry.id, "kind": "+".join(sorted(entry.kinds)), "outcome": entry.outcome,
            "why_included": "; ".join(entry.reasons)[:160]}
    hyp = str(record.get("hypothesis") or "")
    item["hypothesis"] = hyp[:240] if detail == "full" else hyp[:120]
    for k in ("score", "delta_vs_best", "verdict"):
        if record.get(k) is not None:
            item[k] = record[k]
    applied = record.get("applied")
    if isinstance(applied, dict):
        text = json.dumps(applied, ensure_ascii=False, default=str)
        item["applied"] = json.loads(text) if len(text) <= 600 else {k: str(v)[:120] for k, v in list(applied.items())[:6]}
    if detail == "full" and isinstance(record.get("spec"), dict):
        spec = copy.deepcopy(record["spec"])
        for op in spec.get("features") or []:
            if isinstance(op, dict) and isinstance(op.get("code"), str) and len(op["code"]) > 400:
                op["code"] = op["code"][:400] + "…"
        item["spec"] = spec
    if record.get("error"):
        item["error"] = str(record["error"])[:300 if detail == "full" else 120]
    return item


# ======================================================================================
# Блоки и сборка
# ======================================================================================

class ContextOverflow(LLMError):
    """Обязательный минимум контекста больше лимита — раунд отдаётся offline-плейбуку."""


@dataclass
class Meter:
    """Оценка размера запроса в токенах, калибруемая по prompt_tokens провайдера."""
    chars_per_token: float = field(default_factory=lambda: float(os.getenv("AGENT_CHARS_PER_TOKEN", 3.0)))
    observations: int = 0

    def tokens(self, chars: int) -> int:
        return int(round(chars / max(self.chars_per_token, 0.5)))

    def observe(self, chars: int, prompt_tokens: int) -> dict | None:
        if not prompt_tokens or prompt_tokens <= 0 or chars <= 0:
            return None
        estimated = self.tokens(chars)
        actual_cpt = chars / prompt_tokens
        # скользящее среднее; не верим одному наблюдению целиком
        weight = 0.5 if self.observations else 1.0
        self.chars_per_token = (1 - weight) * self.chars_per_token + weight * actual_cpt
        self.observations += 1
        return {"estimated_tokens": estimated, "actual_prompt_tokens": int(prompt_tokens),
                "estimate_error": round((estimated - prompt_tokens) / prompt_tokens, 3),
                "chars_per_token_now": round(self.chars_per_token, 3)}


def default_prompt_chars(provider: str | None = None) -> int:
    """Лимит запроса в символах. API организаторов (окно модели десятки тысяч токенов) — 72 тыс. символов
    (~24 тыс. токенов); локальная Ollama с окном 16 тыс. токенов — 36 тыс. Явно: AGENT_PROMPT_CHARS."""
    if os.getenv("AGENT_PROMPT_CHARS"):
        return int(os.getenv("AGENT_PROMPT_CHARS"))
    return 36000 if provider == "ollama" else 72000


def limits(meter: Meter | None = None, total_chars: int | None = None) -> dict:
    """Лимит всего запроса (system + user) и резерв под повтор после ошибки JSON."""
    total = int(total_chars or os.getenv("AGENT_PROMPT_CHARS") or 36000)
    tokens = os.getenv("AGENT_PROMPT_TOKENS")
    if tokens and meter is not None:  # лимит в токенах -> символы по калиброванному коэффициенту, с запасом 5%
        total = min(total, int(float(tokens) * meter.chars_per_token * 0.95))
    echo = int(os.getenv("AGENT_RETRY_ECHO_CHARS", 1500))
    note = 600
    return {"total_chars": total, "retry_echo_chars": echo, "retry_note_chars": note,
            "first_call_chars": total - echo - note}


def retry_messages(messages: list[dict], answer_text: str, detail: str, lim: dict) -> list[dict]:
    """Повторный запрос после ошибки JSON: тот же контекст + обрезанный ответ + короткое замечание.
    Размер ограничен резервом, заложенным при первой сборке, поэтому повтор тоже в лимите."""
    note = (f"Ответ не прошёл проверку ({detail})"[:lim["retry_note_chars"] - 60]
            + ". Верни ТОЛЬКО JSON в описанном формате.")
    return messages + [{"role": "assistant", "content": str(answer_text)[:lim["retry_echo_chars"]]},
                       {"role": "user", "content": note[:lim["retry_note_chars"]]}]


def _database_info(state: dict) -> dict | None:
    db = state.get("database")
    if not isinstance(db, dict):
        return None
    joins = []
    for j in db.get("joins") or []:
        if isinstance(j, dict):
            joins.append(f"{j.get('table', '?')}:{j.get('mode', '?')}")
        elif isinstance(j, (list, tuple)) and j:
            joins.append(":".join(str(x) for x in j[:2]))
    out = {k: db.get(k) for k in ("database", "roles", "id_col", "event_time", "train_shape", "test_shape")
           if db.get(k) is not None}
    if joins:
        out["joins"] = joins[:30]
    return out


def _task_block(state: dict) -> dict:
    task = copy.deepcopy(state.get("task") or {})
    cats = task.get("categorical")
    if isinstance(cats, list) and len(cats) > 40:
        task["categorical"] = cats[:40] + [f"... ещё {len(cats) - 40}"]
    return task


def _best_levels(best) -> list:
    """Лучшая модель: полностью -> без крупнейших ошибок -> без деталей по децилям/сегментам -> ядро."""
    if not best:
        return [None]
    full = copy.deepcopy(best)
    l1 = copy.deepcopy(full)
    l1.get("diagnostics", {}).pop("largest_errors", None)
    l2 = copy.deepcopy(l1)
    for k in ("error_by_target_decile", "zero_importance_features", "top_confusions"):
        l2.get("diagnostics", {}).pop(k, None)
    core = {k: full.get(k) for k in ("id", "score", "fold_scores", "spec") if full.get(k) is not None}
    return [full, l1, l2, core]


def build_context(state: dict, role_name: str, system: str, meter: Meter | None = None,
                  max_items: int | None = None, total_chars: int | None = None) -> tuple[str, dict]:
    """(текст user-сообщения, диагностика). Не меняет state и записи истории.

    Raises ContextOverflow, если обязательный минимум вместе с system больше лимита."""
    from agent_researcher import _compact_profile, _tried_summary  # здесь, чтобы не было кругового импорта

    role = ROLES[role_name]
    meter = meter or Meter()
    lim = limits(meter, total_chars)
    history = state.get("history") or []
    index = ExperimentIndex(history)
    by_id = {e.id: index.records[e.position] for e in index.entries}
    if max_items is None and lim["total_chars"] > 50000:
        max_items = role.max_items * 2  # окно позволяет — больше опытов, лишнее срежет план сокращения
    ranked = select_experiments(index, role, state, max_items=max_items)

    def exp_level(n: int, detail: str):
        return [_experiment_item(by_id[e.id], e, detail) for e in ranked[:n]]

    k = len(ranked)
    exp_levels = [exp_level(k, "full"), exp_level(min(k, 24), "full") if k > 24 else exp_level(min(k, 16), "full"), exp_level(min(k, 12), "full"),
                  exp_level(min(k, 12), "short"), exp_level(min(k, 8), "short"), exp_level(min(k, 5), "short"),
                  exp_level(min(k, 2), "short")]
    profile = state.get("profile") or {}
    desc = str(state.get("description") or "")
    best_levels = _best_levels(state.get("best"))
    findings = list(state.get("host_findings") or [])
    errors = [str(e)[:300] for e in (state.get("errors") or [])[-3:]]

    blocks: dict[str, list] = {  # уровень 0 — полностью; дальше — короче
        "host_findings": [findings, findings[:5], findings[:2]],
        "task_description": [desc[:4000], desc[:1500], desc[:600], desc[:200]],
        "data_profile": [_compact_profile(profile, 80) if profile else {}, _compact_profile(profile, 40) if profile else {},
                         _compact_profile(profile, 25) if profile else {}, _compact_profile(profile, 10) if profile else {},
                         _compact_profile(profile, 0) if profile else {}],
        "train_test_shift": [copy.deepcopy(state.get("shift")), None],
        "allowed_params": [copy.deepcopy(state.get("allowed_params") or {}), None],
        "knowledge": [copy.deepcopy(state.get("knowledge") or {}), None],
        "best": best_levels,
        "experiments": exp_levels,
        "already_tried": [_tried_summary(index.records, 60), _tried_summary(index.records, 30),
                          _tried_summary(index.records, 15), None],
        "previous_errors": [errors, errors[-1:], None],
    }
    level = {name: 0 for name in blocks}
    # best: ядро (id, score, spec) — часть обязательного минимума; уровни ниже не опускаются
    best_floor = len(best_levels) - 1

    mandatory = {
        "role": {"name": role.name, "title": role.title, "instruction": role.instruction,
                 "focus": role_focus(role, state)},
        "task": _task_block(state),
        "validation": copy.deepcopy(state.get("validation") or {}),
        "database": _database_info(state),
        "budget": copy.deepcopy(state.get("budget") or {}),
    }
    order = ["role", "host_findings", "task", "database", "task_description", "data_profile", "validation",
             "train_test_shift", "allowed_params", "knowledge", "experiments", "already_tried", "best",
             "previous_errors", "budget"]

    def payload() -> dict:
        exps = blocks["experiments"][level["experiments"]] or []
        out = {}
        for name in order:
            if name in mandatory:
                if mandatory[name] is not None:
                    out[name] = mandatory[name]
                continue
            value = blocks[name][level[name]]
            if value is not None and value != [] and value != {}:
                out[name] = value
        out["context_note"] = {
            "included_experiment_ids": [e["id"] for e in exps],
            "history_total": len(history),
            "how_selected": (f"опыты подобраны для роли «{role.title}»: лучшие, последние и релевантные роли "
                             "(те же столбцы/семейства, отрицательные результаты); why_included — причина. "
                             "already_tried — все проверенные направления одной строкой."),
        }
        return out

    dump = lambda p: json.dumps(p, ensure_ascii=False, default=str, separators=(",", ":"))  # noqa: E731
    limit_user = lim["first_call_chars"] - len(system)
    text = dump(payload())
    trimmed: list[str] = []
    for name, lvl in role.cut_plan:
        if len(text) <= limit_user:
            break
        if name not in blocks or lvl <= level[name] or lvl >= len(blocks[name]):
            continue
        if name == "best" and lvl > best_floor:
            continue
        level[name] = lvl
        trimmed.append(f"{name}->{lvl}")
        text = dump(payload())
    # последние резервы: всё необязательное — на минимум
    if len(text) > limit_user:
        for name in blocks:
            last = best_floor if name == "best" else len(blocks[name]) - 1
            if level[name] < last:
                level[name] = last
                trimmed.append(f"{name}->{last}(min)")
        text = dump(payload())
    final = payload()
    diag = {
        "role": role.name, "role_profile": {"title": role.title, "kind": role.kind, "focus": mandatory["role"]["focus"]},
        "system_chars": len(system), "user_chars": len(text), "total_chars": len(system) + len(text),
        "limit_chars": lim["total_chars"], "first_call_limit_chars": lim["first_call_chars"],
        "retry_reserve_chars": lim["retry_echo_chars"] + lim["retry_note_chars"],
        "estimated_tokens": meter.tokens(len(system) + len(text)),
        "chars_per_token": round(meter.chars_per_token, 3),
        "included_experiments": [{"id": e["id"], "why": e.get("why_included", "")}
                                 for e in blocks["experiments"][level["experiments"]] or []],
        "history_total": len(history),
        "trimmed_blocks": trimmed,
        "levels": {k: v for k, v in level.items() if v},
    }
    if len(text) > limit_user:
        minimal = dump({k: v for k, v in mandatory.items() if v is not None})
        diag["mandatory_chars"] = len(minimal) + len(system)
        reason = (f"контекст не влезает в лимит: обязательный минимум (правила ответа, задача и метрика, валидация, "
                  f"база, роль) {diag['mandatory_chars']} симв., после всех сокращений {len(system) + len(text)} симв.; "
                  f"лимит первого запроса {lim['first_call_chars']} (всего {lim['total_chars']}, резерв на повтор "
                  f"{diag['retry_reserve_chars']})")
        diag["overflow"] = reason
        exc = ContextOverflow(reason)
        exc.diagnostics = diag  # type: ignore[attr-defined]
        raise exc
    assert final["context_note"]["included_experiment_ids"] == [e["id"] for e in diag["included_experiments"]]
    return text, diag
