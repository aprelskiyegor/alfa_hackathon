import pytest

from scripts.compare_spec_modes import (
    MODES,
    TASK_DIRS,
    _benchmark_guard,
    build_summary,
    fold_fingerprint_mismatches,
    lock_outer_holdout,
)


def test_holdout_is_deterministic_stratified_and_keeps_all_rows():
    labels = ["a"] * 40 + ["b"] * 20 + ["c"] * 10
    first = lock_outer_holdout(labels, task_type="classification", seed=42, fraction=0.15)
    second = lock_outer_holdout(labels, task_type="classification", seed=42, fraction=0.15)
    assert first == second
    train, holdout = first
    assert len(train) + len(holdout) == len(labels)
    assert set(train).isdisjoint(holdout)
    assert len(holdout) in {round(len(labels) * 0.15), round(len(labels) * 0.15) + 1}
    assert {labels[i] for i in holdout} == set(labels)


def test_summary_handles_sparse_failed_and_duplicate_runs():
    runs = [
        {
            "task": "t1", "mode": "minimal", "report": {"fold_fingerprint": "abc"},
            "records": [
                {"proposal_index": 0, "outcome": "ok", "improved": True, "elapsed_seconds": 10,
                 "execution_base_id": "base-0", "spec": {"family": "lightgbm", "features": []},
                 "edit_families": ["family"], "source": "llm", "sent_hint_ids": ["family lightgbm"]},
                {"proposal_index": 1, "outcome": "duplicate", "elapsed_seconds": 14, "request_id": "req1",
                 "source": "llm", "execution_base_id": "base-0"},
                {"proposal_index": 2, "outcome": "spec_error", "elapsed_seconds": 15},
                {"proposal_index": 3, "outcome": "ok", "improved": True, "elapsed_seconds": 20,
                 "execution_base_id": "base-2", "spec": {"family": "catboost", "features": []},
                 "edit_families": ["params"], "source": "llm", "request_id": "req2", "sent_hint_ids": []},
            ],
            "llm_calls": [{"outcome": "schema_error", "sent_attempts": 1}, {"outcome": "ok", "sent_attempts": 1}],
        },
        {"task": "t2", "mode": "minimal", "report": {}, "records": []},
    ]
    summary = build_summary(runs)
    first, sparse = summary["runs"]
    assert first["first_improvement_seconds"] == 10
    assert first["unique_executed"] == 2
    assert first["duplicate_share"] == 1 / 3
    assert first["invalid_share"] == 0.5
    assert first["llm_confirmed_improvements"] == 2
    assert first["edit_families"] == {"family": 1, "params": 1}
    assert first["outside_sent_topics_fraction"] == 1.0
    assert sparse["status"] == "sparse"
    assert fold_fingerprint_mismatches(runs) == []


def test_fold_fingerprint_mismatch_is_reported_by_task():
    runs = [
        {"task": "t", "mode": "minimal", "report": {"fold_fingerprint": "a"}, "records": []},
        {"task": "t", "mode": "signal", "report": {"fold_fingerprint": "b"}, "records": []},
    ]
    assert fold_fingerprint_mismatches(runs) == [{"task": "t", "fingerprints": {"minimal": "a", "signal": "b"}}]


def _complete_matrix():
    settings = {"seed": 42, "n_jobs": 1, "n_folds": 3, "time_budget": 1800,
                "max_total_tokens": 100000, "provider": "ollama", "model": "qwen3.5:9b",
                "prompt_chars": 36000, "num_ctx": 16384}
    return [{"task": "regression" if task == "Регрессия" else "multiclass", "mode": mode,
             "report": {"settings": dict(settings), "fold_fingerprint": "same", "final_refits": [{"id": "exp_001"}]}}
            for task in TASK_DIRS for mode in MODES]


def test_evaluation_guard_requires_six_matched_runs():
    runs = _complete_matrix()
    selected, _ = _benchmark_guard(runs)
    assert len(selected) == 6
    with pytest.raises(RuntimeError, match="requires all six"):
        _benchmark_guard(runs[:-1])


def test_evaluation_guard_rejects_budget_or_token_mismatch():
    runs = _complete_matrix()
    runs[-1]["report"]["settings"]["max_total_tokens"] = 90000
    with pytest.raises(RuntimeError, match="settings mismatch"):
        _benchmark_guard(runs)
