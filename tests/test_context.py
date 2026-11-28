"""Сборка контекста для LLM: роли, память запуска, бюджет. python -m pytest -q tests/test_context.py"""

import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_context import ContextOverflow, ExperimentIndex, build_context, limits  # noqa: E402
from agent_llm import LLMError  # noqa: E402
from agent_researcher import SYSTEM_PROMPT, LLMResearcher, _compact_history, _playbook  # noqa: E402

SYSTEM = SYSTEM_PROMPT + _playbook("regression")
MANDATORY = ("role", "task", "validation", "database", "budget", "context_note")


def _record(i, spec, score, verdict, applied=None, hypothesis="", status="ok", error=None):
    r = {"id": f"exp_{i:03d}", "source": "llm", "hypothesis": hypothesis or f"опыт {i}", "spec": spec,
         "status": status, "score": score, "fold_scores": [score, score] if score is not None else None,
         "delta_vs_best": None if score is None else round(score - 1.9, 4), "verdict": verdict,
         "seconds": 3.0, "best_iteration": 100, "error": error, "applied": applied}
    return r


def make_state(n=300, description="Прогноз времени реагирования по районам. Метрика: MAE.", n_cols=30,
               code_chars=0):
    """Журнал из n опытов. exp_007 — давняя неудача target_encode по district_id (столбец, где сейчас
    сосредоточена ошибка лучшей модели); exp_005 — давняя неудача learning_rate у LightGBM."""
    base = {"family": "lightgbm", "params": {}, "features": [], "target_transform": "none"}
    history = [_record(1, base, 2.0, "улучшение — новая лучшая модель", {"nothing": "-"}, "бейзлайн")]
    for i in range(2, n + 1):
        if i == 5:
            spec = {**base, "params": {"learning_rate": 0.01}}
            history.append(_record(i, spec, 2.05, "не лучше текущей лучшей", {"params": {"learning_rate": 0.01}},
                                   "медленнее обучение"))
        elif i == 7:
            spec = {**base, "features": [{"op": "target_encode", "cols": ["district_id"], "smoothing": 5}]}
            history.append(_record(i, spec, 2.12, "не лучше текущей лучшей",
                                   {"added_ops": ["target_encode['district_id']"], "columns": "+1 ['te_district_id'] / -0 []"},
                                   "средний таргет района"))
        elif i == 150:
            spec = {**base, "features": [{"op": "missing_flags"}]}
            history.append(_record(i, spec, 1.80, "улучшение — новая лучшая модель", {"added_ops": ["missing_flags"]},
                                   "индикаторы пропусков"))
        elif i % 3 == 0:  # модельные опыты: другие семейства, без пересечения с фокусом
            spec = {"family": "xgboost", "params": {"max_depth": 3 + i % 7, "subsample": 0.5 + (i % 5) / 10},
                    "features": [], "target_transform": "none"}
            history.append(_record(i, spec, 1.95 + (i % 11) / 100, "не лучше текущей лучшей",
                                   {"family": "lightgbm -> xgboost", "params": spec["params"]}, f"тюнинг {i}"))
        elif i % 7 == 0:  # серия ошибок выполнения
            spec = {**base, "features": [{"op": "ratio", "pairs": [[f"x{i}", "y"]]}]}
            history.append(_record(i, spec, None, None, None, f"битый признак {i}", status="error",
                                   error="KeyError: нет столбца"))
        else:  # опыты по данным на других столбцах
            op = {"op": "group_stats", "by": [f"c{i}"], "cols": [f"v{i}"], "stats": ["mean"]}
            if code_chars:
                op = {"op": "custom", "code": "def transform(df):\n" + "    df['z'] = 1\n" * (code_chars // 16) + "    return df"}
            spec = {**base, "features": [op]}
            history.append(_record(i, spec, 1.9 + (i % 13) / 100, "не лучше текущей лучшей",
                                   {"added_ops": [f"group_stats['c{i}']"]}, f"группы по c{i}"))
    best_rec = history[149] if n >= 150 else history[0]
    profile_features = {
        f"col_{j}": {"dtype": "float64", "nunique": 100 + j, "missing_train": 0.01, "missing_test": 0.02,
                     "min": 0.0, "max": 10.0, "description": "описание столбца " * 5} for j in range(n_cols)}
    state = {
        "task": {"target": "response_time_minutes", "task_type": "regression", "metric": "mae", "maximize": False,
                 "id_col": "id", "output_mode": "value", "classes": [], "n_features": n_cols,
                 "positive_class": None, "categorical": [f"cat_{j}" for j in range(80)]},
        "description": description,
        "profile": {"train_rows": 8870, "test_rows": 1839, "features": profile_features},
        "host_findings": ["валидация по времени", "ключ сущности district_id"],
        "validation": {"kind": "time", "note": "последние периоды train", "folds": 2, "fit_rows": 7000,
                       "valid_rows": 1774, "how_to_read": "score — среднее по фолдам"},
        "shift": {"auc": 0.9, "verdict": "сильный сдвиг",
                  "top_shifted_features": [{"feature": "timestamp__month", "importance_share": 0.4}]},
        "allowed_params": {"lightgbm": ["num_leaves", "learning_rate", "min_child_samples"]},
        "knowledge": {"metric": "MAE — медиана"},
        "history": history,
        "best": {"id": best_rec["id"], "score": best_rec["score"], "fold_scores": best_rec["fold_scores"],
                 "spec": best_rec["spec"], "best_iteration": 120,
                 "diagnostics": {"feature_importance_top": {"hour": 0.3, "severity_level": 0.2},
                                 "worst_segments": [{"feature": "district_id", "value": "D11", "error_share": 0.2}],
                                 "largest_errors": [{"y": 30, "pred": 5}] * 5,
                                 "error_by_target_decile": [{"y_range": "a", "rmse": 1.0}] * 10}},
        "errors": [],
        "database": {"database": "hack_final_task2", "roles": {"train": "train", "test": "test"}, "id_col": "id",
                     "event_time": "timestamp", "joins": [{"table": "weather", "mode": "asof_backward"},
                                                          {"table": "districts", "mode": "lookup"}],
                     "train_shape": [8870, 277], "test_shape": [1839, 276]},
        "budget": {"remaining_seconds": 3000, "typical_experiment_seconds": 5, "max_experiments": 3},
    }
    return state


def _ids(text):
    return json.loads(text)["context_note"]["included_experiment_ids"]


# ---------- 1. давний релевантный отрицательный результат ----------
def test_old_negative_result_reaches_data_context():
    state = make_state(300)
    legacy_ids = [h["id"] for h in _compact_history(state["history"], maximize=False)]
    assert "exp_007" not in legacy_ids, "сценарий теста: опыта нет среди лучших и последних"
    text, diag = build_context(state, "data", SYSTEM)
    assert "exp_007" in _ids(text)
    why = next(e["why"] for e in diag["included_experiments"] if e["id"] == "exp_007")
    assert "district_id" in why and "отрицательный" in why


# ---------- 2. разные роли — разные контексты из одного журнала ----------
def test_roles_get_different_contexts_with_mandatory_fields():
    state = make_state(300)
    data_text, data_diag = build_context(state, "data", SYSTEM)
    model_text, model_diag = build_context(state, "model", SYSTEM)
    assert _ids(data_text) != _ids(model_text)
    assert "exp_005" in _ids(model_text) and "exp_005" not in _ids(data_text)
    for text, diag in ((data_text, data_diag), (model_text, model_diag)):
        payload = json.loads(text)
        for key in MANDATORY:
            assert key in payload, key
        assert payload["task"]["metric"] == "mae"
        assert payload["database"]["database"] == "hack_final_task2"
        assert payload["context_note"]["included_experiment_ids"] == [e["id"] for e in diag["included_experiments"]]
    assert json.loads(data_text)["role"]["name"] == "data" and json.loads(model_text)["role"]["name"] == "model"


# ---------- 3. предельные размеры и повтор после ошибки схемы ----------
def test_limits_with_huge_inputs_keep_mandatory():
    state = make_state(900, description="очень длинное описание задачи. " * 8000, n_cols=3000, code_chars=5000)
    for role in ("data", "model"):
        text, diag = build_context(state, role, SYSTEM)
        lim = limits()
        assert len(SYSTEM) + len(text) <= lim["first_call_chars"]
        payload = json.loads(text)
        for key in MANDATORY:
            assert key in payload
        assert payload["validation"]["kind"] == "time" and payload["task"]["metric"] == "mae"
        assert diag["trimmed_blocks"], "при переполнении должны быть сокращённые блоки"
        assert payload["context_note"]["included_experiment_ids"]


class StubLLM:
    def __init__(self, answers, prompt_tokens=0):
        self.answers = list(answers)
        self.sent = []
        self.cost, self.max_cost = 0.0, 25.0
        self.last_prompt_tokens, self.last_reasoning, self.last_finish, self.last_note = 0, "", "stop", ""
        self.prompt_tokens = prompt_tokens

    def chat(self, messages, schema=None):
        self.sent.append(copy.deepcopy(messages))
        self.last_prompt_tokens = self.prompt_tokens or 0
        return self.answers.pop(0)


VALID = json.dumps({"analysis": "ok", "experiments": [], "stop": False})


def test_retry_after_schema_error_fits_budget():
    state = make_state(900, description="длинно. " * 20000, n_cols=3000, code_chars=5000)
    with tempfile.TemporaryDirectory() as tmp:
        llm = StubLLM(["это не JSON " * 20000, VALID], prompt_tokens=11000)
        researcher = LLMResearcher(llm, lambda m: None, Path(tmp))
        researcher.propose(state)
        total = limits(total_chars=researcher.prompt_chars)["total_chars"]
        assert len(llm.sent) == 2
        for messages in llm.sent:
            assert sum(len(m["content"]) for m in messages) <= total
        calls = [json.loads(line) for line in (Path(tmp) / "llm_calls.jsonl").read_text().splitlines()]
        assert calls[1]["context"]["retry"] is True
        assert calls[0]["context"]["included_experiments"]
        assert "actual_prompt_tokens" in calls[0]["prompt_size_check"]


def test_overflow_goes_to_fallback():
    state = make_state(50)
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"AGENT_PROMPT_CHARS": str(len(SYSTEM) + 2500)}):
        llm = StubLLM([VALID])
        researcher = LLMResearcher(llm, lambda m: None, Path(tmp))
        with pytest.raises(LLMError) as err:  # цикл агента ловит LLMError и отдаёт раунд offline-плейбуку
            researcher.propose(state)
        assert isinstance(err.value, ContextOverflow)
        assert not llm.sent, "запрос не отправляется"
        record = json.loads((Path(tmp) / "llm_calls.jsonl").read_text().splitlines()[-1])
        assert record["skipped"] and "обязательный минимум" in record["error"]


# ---------- 4. пустая история, старый формат, ошибки, неизменность записей ----------
def test_empty_history_and_no_best():
    state = make_state(1)
    state["history"], state["best"] = [], None
    for role in ("data", "model"):
        text, diag = build_context(state, role, SYSTEM)
        assert _ids(text) == [] and diag["included_experiments"] == []


def test_old_format_and_error_series_do_not_break():
    state = make_state(40)
    state["history"] += [
        {"id": "exp_old1", "hypothesis": "старая запись без status/applied", "spec": {"family": "catboost", "params": {"depth": 6}}},
        {"id": "exp_old2", "spec": None, "score": "n/a"},
        {"hypothesis": "без id и spec"},
        "не словарь",
    ] + [_record(100 + i, None, None, None, None, "ошибка", status="error", error="ValueError: x") for i in range(30)]
    before = copy.deepcopy(state)
    for role in ("data", "model"):
        text, _ = build_context(state, role, SYSTEM)
        json.loads(text)
    assert state == before, "сборка контекста не меняет записи и состояние"
    assert len(ExperimentIndex(state["history"])) == len(state["history"]) - 1


def test_roles_alternate_in_researcher():
    state = make_state(60)
    with tempfile.TemporaryDirectory() as tmp:
        llm = StubLLM([VALID, VALID])
        researcher = LLMResearcher(llm, lambda m: None, Path(tmp))
        researcher.propose(state)
        first = researcher.last_role
        researcher.propose(state)
        assert {first, researcher.last_role} == {"data", "model"}
        assert (Path(tmp) / "llm_state_last.json").is_file()
