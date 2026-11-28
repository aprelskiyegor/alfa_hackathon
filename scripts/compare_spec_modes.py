#!/usr/bin/env python3
"""Prepare and run a sealed outer-holdout comparison of spec-prompt modes.

Each invocation can run one task/mode cell. Use --resume to skip completed cells;
unfinished cells are restarted in a fresh attempt directory. Outer labels are
stored separately and are never copied into an agent-visible task directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


MODES = ("minimal", "signal", "mixed")
TASK_DIRS = ("Регрессия", "Многоклассовая классификация")
TASK_TARGETS = {"Регрессия": "site_eui", "Многоклассовая классификация": "attack_cat"}
DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def lock_outer_holdout(labels: Iterable[Any], task_type: str, seed: int = 42,
                       fraction: float = 0.15, time_values: Iterable[Any] | None = None) -> tuple[list[int], list[int]]:
    """Return deterministic, disjoint row indices for the locked outer split.

    When a temporal column is supplied, hold out its latest rows. Otherwise use
    a stratified split for classification and a seeded random split for regression.
    """
    y = pd.Series(list(labels)).reset_index(drop=True)
    n = len(y)
    if n < 10 or not 0.05 <= fraction <= 0.4:
        raise ValueError("outer split needs at least 10 rows and fraction in [0.05, 0.4]")
    indices = np.arange(n)
    if time_values is not None:
        values = pd.Series(list(time_values)).reset_index(drop=True)
        if len(values) != n or values.isna().any():
            raise ValueError("time values must be complete and match labels")
        # Preserve complete periods so the outer validation resembles a future year.
        latest = values.max()
        holdout = np.flatnonzero(values.to_numpy() == latest)
        if not 0.05 <= len(holdout) / n <= 0.5:
            raise ValueError(f"latest period contains {len(holdout) / n:.1%} of rows; choose a different holdout")
        train = np.setdiff1d(indices, holdout, assume_unique=True)
    else:
        stratify = y if task_type == "classification" and y.value_counts().min() >= 2 else None
        train, holdout = train_test_split(indices, test_size=fraction, random_state=seed, stratify=stratify)
        train, holdout = np.sort(train), np.sort(holdout)
    return train.tolist(), holdout.tolist()


def _jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue  # tolerate a process killed mid-write
        if isinstance(item, dict):
            records.append(item)
    return records


def _record_outcome(record: dict) -> str:
    outcome = record.get("outcome")
    if outcome:
        return str(outcome)
    if record.get("status") == "ok":
        return "ok"
    error = str(record.get("error", "")).lower()
    if "already" in error or "duplicate" in error:
        return "duplicate"
    return "training_error" if record.get("status") == "error" else "unknown"


def _edit_families(record: dict, specs: dict[str, dict] | None = None) -> list[str]:
    raw = record.get("edit_families") or record.get("families") or []
    if isinstance(raw, str):
        raw = [raw]
    if raw:
        return sorted({str(item) for item in raw})
    spec = record.get("spec") or {}
    base_id = str(record.get("execution_base_id") or record.get("base_id") or "")
    base = (specs or {}).get(base_id)
    if base is None:
        return []
    found = []
    if spec.get("family") != base.get("family"):
        found.append("family")
    if spec.get("params", {}) != base.get("params", {}):
        found.append("params")
    for field in ("target_transform", "class_weight", "offset", "early_stopping_rounds"):
        if spec.get(field) != base.get(field):
            found.append(field)
    old_features = {json.dumps(op, sort_keys=True, ensure_ascii=False) for op in base.get("features", [])}
    new_features = {json.dumps(op, sort_keys=True, ensure_ascii=False) for op in spec.get("features", [])}
    if old_features != new_features:
        found.append("features")
        found.extend(str(json.loads(op).get("op", "features")) for op in sorted(old_features ^ new_features))
    return sorted(set(found))


def _outside_topics_for_record(record: dict, specs: dict[str, dict]) -> bool | None:
    """Does the executed change include an edit outside the delivered recipe families?"""
    spec = record.get("spec", {})
    base = specs.get(str(record.get("execution_base_id")), {})
    sent = set(record.get("sent_hint_ids", []))
    changed = {key for key in set(base) | set(spec) if base.get(key) != spec.get(key)}
    if not changed:
        return None
    if "class_weight" in changed and "rare_class_weights" in sent:
        changed.remove("class_weight")
    if "target_transform" in changed and "gamma_tail" in sent and "gamma" in (
            spec.get("target_transform"), base.get("target_transform")):
        changed.remove("target_transform")
    if "features" in changed:
        old = {json.dumps(op, sort_keys=True) for op in base.get("features", [])}
        new = {json.dumps(op, sort_keys=True) for op in spec.get("features", [])}
        kinds = {"target_lag": "entity_lag", "drop": "feature_shift"}
        if old != new and all(kinds.get(json.loads(op)["op"]) in sent for op in old ^ new):
            changed.remove("features")
    return bool(changed)


def _run_summary(run: dict) -> dict:
    records = [r for r in run.get("records", []) if r.get("id") or "proposal_index" in r]
    records = [r for r in records if r.get("outcome") != "budget_skipped"]
    outcomes = [_record_outcome(r) for r in records]
    attempted = len(records)
    executed = [r for r, outcome in zip(records, outcomes) if outcome == "ok"]
    unique_specs = {json.dumps(r.get("spec"), sort_keys=True, ensure_ascii=False) for r in executed if r.get("spec") is not None}
    llm_proposals = [r for r in records if not r.get("transfer") and r.get("source") == "llm"]
    duplicates = sum(_record_outcome(r) == "duplicate" for r in llm_proposals)
    llm_calls = run.get("llm_calls") or []
    sent_attempts = sum(c.get("outcome") in {"ok", "schema_error", "transport_error"} for c in llm_calls)
    invalid = sum(c.get("outcome") == "schema_error" for c in llm_calls)
    improvements = [r for r in executed if r.get("improved") is True]
    first_improvement = min((r.get("elapsed_seconds", r.get("seconds")) for r in improvements
                             if isinstance(r.get("elapsed_seconds", r.get("seconds")), (int, float))), default=None)
    specs = {str(r.get("id")): r.get("spec", {}) for r in records if r.get("id") and r.get("spec")}
    llm_ok = [r for r in llm_proposals if _record_outcome(r) == "ok"]
    family_counts: Counter[str] = Counter()
    for record in llm_ok:
        family_counts.update(_edit_families(record, specs))
    outside = [_outside_topics_for_record(r, specs) for r in llm_ok]
    outside = [v for v in outside if v is not None]
    fold_scores = (run.get("report") or {}).get("finalist_fold_scores")
    if fold_scores is None:
        best = (run.get("report") or {}).get("best") or {}
        fold_scores = best.get("fold_scores")
    status = "failed" if run.get("complete") is False and attempted >= 3 else ("sparse" if attempted < 3 else ("failed" if not executed else "ok"))
    return {
        "task": run.get("task"), "mode": run.get("mode"),
        "status": status,
        "proposal_count": attempted, "executed_count": len(executed), "unique_executed": len(unique_specs),
        "duplicate_count": duplicates, "duplicate_share": duplicates / len(llm_proposals) if llm_proposals else None,
        "invalid_spec_share": (sum(r.get("outcome") == "spec_error" for r in llm_proposals) / len(llm_proposals)
                               if llm_proposals else None),
        "invalid_count": invalid, "invalid_share": invalid / sent_attempts if sent_attempts else None,
        "llm_proposal_count": len(llm_proposals), "llm_sent_attempt_count": sent_attempts,
        "improvement_count": len(improvements), "first_improvement_seconds": first_improvement,
        "llm_confirmed_improvements": sum(1 for r in improvements if str(r.get("source", "")).lower() in {"llm", "researcher"}
                                           or r.get("request_id") is not None),
        "edit_families": dict(sorted(family_counts.items())),
        "outside_sent_topics_fraction": (sum(outside) / len(outside)) if outside else None,
        "fold_scores": fold_scores,
        "fold_fingerprint": (run.get("report") or {}).get("fold_fingerprint"),
        "outcomes": dict(sorted(Counter(outcomes).items())),
        "elapsed_seconds": (run.get("report") or {}).get("elapsed_seconds"),
    }


def fold_fingerprint_mismatches(runs: list[dict]) -> list[dict]:
    by_task: dict[str, dict[str, str]] = {}
    for run in runs:
        fingerprint = (run.get("report") or {}).get("fold_fingerprint")
        if fingerprint:
            by_task.setdefault(str(run.get("task")), {})[str(run.get("mode"))] = str(fingerprint)
    return [{"task": task, "fingerprints": values} for task, values in sorted(by_task.items())
            if len(set(values.values())) > 1]


def build_summary(runs: list[dict]) -> dict:
    return {"runs": [_run_summary(run) for run in runs], "fold_fingerprint_mismatches": fold_fingerprint_mismatches(runs)}


def _slug(value: str) -> str:
    return {"Регрессия": "regression", "Многоклассовая классификация": "multiclass"}.get(value, value.lower().replace(" ", "_"))


def _task_source(data_root: Path, task_name: str) -> Path:
    path = data_root / task_name
    if not (path / "train.csv").exists():
        raise FileNotFoundError(f"expected public task train.csv: {path}")
    return path


def prepare_task(data_root: Path, output_root: Path, task_name: str, seed: int, fraction: float) -> dict:
    source = _task_source(data_root, task_name)
    target = TASK_TARGETS[task_name]
    train = pd.read_csv(source / "train.csv")
    if target not in train:
        raise ValueError(f"target {target!r} is missing from {source / 'train.csv'}")
    time_col = "Year_Factor" if task_name == "Регрессия" and "Year_Factor" in train.columns else None
    train_idx, hold_idx = lock_outer_holdout(train[target], "classification" if task_name == TASK_DIRS[1] else "regression",
                                             seed, fraction, train[time_col] if time_col else None)
    slug = _slug(task_name)
    holdouts = output_root / "holdouts"
    holdouts.mkdir(parents=True, exist_ok=True)
    hold_path = holdouts / f"{slug}_outer_holdout.csv"
    meta_path = holdouts / f"{slug}_outer_holdout.json"
    if hold_path.exists() or meta_path.exists():
        raise FileExistsError(f"sealed outer holdout already exists: {hold_path}; use the existing lock")
    train.iloc[hold_idx].to_csv(hold_path, index=False)
    # Only reduced labeled train and the original unlabeled deployment test are agent-visible.
    isolated_root = output_root / "tasks" / slug
    for mode in MODES:
        task_dir = isolated_root / mode
        task_dir.mkdir(parents=True, exist_ok=True)
        train.iloc[train_idx].to_csv(task_dir / "train.csv", index=False)
        for name in ("test.csv", "sample_submission.csv", "data_dictionary.csv", "task.md"):
            if (source / name).exists():
                shutil.copy2(source / name, task_dir / name)
    fingerprint = hashlib.sha256(
        ("\n".join(map(str, hold_idx)) + f"|seed={seed}|fraction={fraction}|time_col={time_col}").encode()
    ).hexdigest()
    meta = {"task": task_name, "slug": slug, "target": target, "source": str(source),
            "train_rows": len(train_idx), "outer_holdout_rows": len(hold_idx), "holdout_path": str(hold_path),
            "time_column": time_col, "seed": seed, "fraction": fraction, "holdout_index_fingerprint": fingerprint,
            "agent_visible_files": ["reduced train.csv", "original test.csv", "sample_submission.csv", "data_dictionary.csv", "task.md"]}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def run_cell(repo_root: Path, output_root: Path, task_name: str, mode: str, budget: float, seed: int, n_jobs: int,
             folds: int, resume: bool, max_tokens: int) -> int:
    slug = _slug(task_name)
    task_md = output_root / "tasks" / slug / mode / "task.md"
    if not task_md.exists():
        raise FileNotFoundError(f"prepared task missing; run --prepare first: {task_md}")
    cell_dir = output_root / "runs" / slug / mode
    cell_dir.mkdir(parents=True, exist_ok=True)
    reports = sorted(cell_dir.glob("attempt-*/report.json"))
    if resume and reports:
        print(f"SKIP complete: {task_name} / {mode} ({reports[-1]})")
        return 0
    attempt = len(list(cell_dir.glob("attempt-*"))) + 1
    run_dir = cell_dir / f"attempt-{attempt:02d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    settings = {"seed": seed, "n_jobs": n_jobs, "n_folds": folds, "time_budget": budget,
                "max_total_tokens": max_tokens, "provider": os.getenv("AUTOML_PROVIDER", "ollama"),
                "model": os.getenv("OPENAI_MODEL"), "prompt_chars": int(os.getenv("AGENT_PROMPT_CHARS", "36000")),
                "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "16384")), "mode": mode}
    (run_dir / "manifest.json").write_text(json.dumps({"task": task_name, "mode": mode, "settings": settings},
                                                       ensure_ascii=False, indent=2), encoding="utf-8")
    command = [sys.executable, str(repo_root / "solution.py"), str(task_md), "--spec-mode", mode,
               "--time-budget", str(budget), "--seed", str(seed), "--n-jobs", str(n_jobs), "--folds", str(folds),
               "--run-dir", str(run_dir)]
    print("RUN " + " ".join(command), flush=True)
    env = os.environ.copy()
    env["AGENT_MAX_TOKENS"] = str(max_tokens)
    return subprocess.run(command, cwd=task_md.parent, env=env, check=False).returncode


def collect_runs(output_root: Path) -> list[dict]:
    runs = []
    root = output_root / "runs"
    if not root.exists():
        return runs
    attempt_dirs = list(root.glob("*/*/attempt-*"))
    attempt_dirs.sort(key=lambda p: (p.parent.parent.name, p.parent.name,
                                     int(p.name.partition("-")[2]) if p.name.partition("-")[2].isdigit() else -1))
    for attempt_dir in attempt_dirs:
        report_path = attempt_dir / "report.json"
        cell_dir = attempt_dir.parent
        task_slug, mode = cell_dir.parent.name, cell_dir.name
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        manifest = attempt_dir / "manifest.json"
        if report and manifest.exists() and report.get("settings"):
            report["settings"]["time_budget"] = json.loads(manifest.read_text())["settings"]["time_budget"]
        records = _jsonl(attempt_dir / "experiments.jsonl")
        runs.append({"task": task_slug, "mode": mode, "report": report, "records": records, "complete": report_path.exists(),
                     "llm_calls": _jsonl(attempt_dir / "llm_calls.jsonl")})
    return runs


def _benchmark_guard(runs: list[dict], require_all: bool = True) -> tuple[dict[str, dict], dict[str, dict]]:
    expected = {(slug, mode) for slug in (_slug(t) for t in TASK_DIRS) for mode in MODES}
    found = {(str(r.get("task")), str(r.get("mode"))): r for r in runs}
    missing = sorted(expected - set(found))
    if require_all and missing:
        raise RuntimeError(f"outer evaluation requires all six completed runs; missing: {missing}")
    selected = {key: found[key] for key in expected if key in found}
    for key, run in selected.items():
        if not run.get("report") or run["report"].get("settings") is None:
            raise RuntimeError(f"run {key} has no complete report/settings")
        if not run["report"].get("final_refits"):
            raise RuntimeError(f"run {key} has no recorded final_refits; cannot evaluate frozen submission")
    settings_keys = ("seed", "n_jobs", "n_folds", "time_budget", "max_total_tokens", "provider", "model", "prompt_chars", "num_ctx")
    settings = {key: {field: run["report"]["settings"].get(field) for field in settings_keys}
                for key, run in selected.items()}
    distinct = {json.dumps(value, sort_keys=True, default=str) for value in settings.values()}
    if len(distinct) > 1:
        raise RuntimeError(f"benchmark settings mismatch; refusing outer scoring: {settings}")
    by_task: dict[str, dict] = {}
    for (slug, mode), run in selected.items():
        by_task.setdefault(slug, {})[mode] = run
    for slug, task_runs in by_task.items():
        if set(task_runs) != set(MODES):
            continue
        fingerprints = {mode: task_runs[mode]["report"].get("fold_fingerprint") for mode in MODES}
        if None in fingerprints.values() or len(set(fingerprints.values())) != 1:
            raise RuntimeError(f"fold fingerprint mismatch for {slug}: {fingerprints}")
    return selected, settings


def evaluate_outer_holdout(repo_root: Path, output_root: Path, data_root: Path) -> dict:
    """Only after six matched runs, refit each frozen finalist ensemble and score the sealed labels."""
    runs = collect_runs(output_root)
    selected, settings = _benchmark_guard(runs)
    # Import the exact model implementation used for the benchmark checkout.
    sys.path.insert(0, str(repo_root))
    from agent_metrics import score
    from agent_models import Model
    from agent_runner import Agent

    results = {}
    for task_name in TASK_DIRS:
        slug = _slug(task_name)
        source = _task_source(data_root, task_name)
        hold_path = output_root / "holdouts" / f"{slug}_outer_holdout.csv"
        holdout = pd.read_csv(hold_path)
        task_results = {}
        for mode in MODES:
            run = selected[(slug, mode)]
            report = run["report"]
            # Agent.setup sees only reduced train and the original deployment test. The
            # locked holdout enters the pipeline only as prediction rows after setup.
            evaluation_dir = output_root / "evaluation" / slug / mode
            agent = Agent(output_root / "tasks" / slug / mode / "task.md", time_budget=1, seed=int(settings[(slug, mode)]["seed"]),
                          n_jobs=int(settings[(slug, mode)]["n_jobs"]), n_folds=int(settings[(slug, mode)]["n_folds"]),
                          run_dir=evaluation_dir, offline=True, submission_paths=[evaluation_dir / "prior.csv"])
            agent.setup()
            train_x = agent.train[agent.task.feature_cols].reset_index(drop=True)
            outer_x = holdout[agent.task.feature_cols].reset_index(drop=True)
            agent.all_X = pd.concat([train_x, outer_x], ignore_index=True)
            agent.n_train = len(train_x)
            agent.y = agent.train[agent.task.target].reset_index(drop=True)
            col = agent.split.get("column")
            agent.time_values = pd.to_numeric(agent.all_X[col], errors="coerce").to_numpy() if col else None
            id_to_spec = {str(record.get("id")): record.get("spec") for record in run["records"] if record.get("id") and record.get("spec")}
            refits = report["final_refits"]
            predictions, weights = [], []
            for refit in refits:
                exp_id = str(refit.get("id", ""))
                spec = id_to_spec.get(exp_id)
                if not spec:
                    raise RuntimeError(f"{slug}/{mode}: final refit references missing spec id {exp_id!r}")
                features, cats, target_ops = agent._plain_features(spec)
                fit_x, outer_features = agent._with_target_ops(features, target_ops, np.arange(agent.n_train))
                model = Model(spec, agent.task, seed=int(refit.get("seed", settings[(slug, mode)]["seed"])),
                              n_jobs=int(settings[(slug, mode)]["n_jobs"]))
                model.fit(fit_x, agent.y, cats, seconds=1800, n_estimators=refit.get("n_estimators"))
                predictions.append(np.asarray(model.predict(outer_features), dtype=float))
                weights.append(float(refit.get("weight", 1.0)))
            if not predictions:
                raise RuntimeError(f"{slug}/{mode}: no finalist predictions")
            pred = np.average(np.stack(predictions), axis=0, weights=np.asarray(weights, dtype=float))
            y_outer = holdout[agent.task.target].reset_index(drop=True)
            if agent.task.task_type == "regression":
                pred = np.clip(pred, float(agent.y.min()), float(agent.y.max()))
            value = float(score(agent.task, y_outer, pred))
            task_results[mode] = {"metric": agent.task.metric, "score": value,
                                  "fold_scores": report.get("finalist_fold_scores"),
                                  "final_refits": refits, "holdout_rows": len(holdout),
                                  "fold_fingerprint": report.get("fold_fingerprint")}
        results[slug] = task_results
    output = {"status": "scored", "outer_holdout_is_sealed_until_all_runs_complete": True,
              "settings": next(iter(settings.values())) if settings else {}, "tasks": results}
    path = output_root / "outer_evaluation.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT, help="main checkout containing the public task dirs")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_ROOT, help="checkout whose solution.py should run")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT / "spec_mode_benchmark")
    parser.add_argument("--task", choices=TASK_DIRS + ("all",), default="all")
    parser.add_argument("--mode", choices=MODES + ("all",), default="all")
    parser.add_argument("--prepare", action="store_true", help="lock holdouts and create agent-visible task copies")
    parser.add_argument("--run", action="store_true", help="run selected task/mode cells sequentially")
    parser.add_argument("--resume", action="store_true", help="skip completed cells; restart incomplete cells in a new attempt")
    parser.add_argument("--summary", action="store_true", help="write summary.json from available completed runs")
    parser.add_argument("--evaluate", action="store_true", help="after all six runs, refit frozen finalists and score the sealed outer holdout")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=float, default=0.15)
    parser.add_argument("--budget", type=float, default=1800)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=100_000)
    args = parser.parse_args(argv)
    args.data_root = args.data_root.resolve()
    args.repo_root = args.repo_root.resolve()
    args.output_root = args.output_root.resolve()
    args.repo_root = args.repo_root.resolve()
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    tasks = TASK_DIRS if args.task == "all" else (args.task,)
    modes = MODES if args.mode == "all" else (args.mode,)
    if args.prepare:
        for task_name in tasks:
            print(json.dumps(prepare_task(args.data_root, args.output_root, task_name, args.seed, args.fraction), ensure_ascii=False))
    if args.run:
        failed = False
        for task_name in tasks:
            for mode in modes:
                code = run_cell(args.repo_root, args.output_root, task_name, mode, args.budget, args.seed,
                                args.n_jobs, args.folds, args.resume, args.max_tokens)
                if code:
                    failed = True
                    print(f"FAILED exit={code}: {task_name} / {mode}", file=sys.stderr)
    if args.summary or args.run:
        summary = build_summary(collect_runs(args.output_root))
        args.output_root.mkdir(parents=True, exist_ok=True)
        path = args.output_root / "summary.json"
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {path}")
    if args.evaluate:
        output = evaluate_outer_holdout(args.repo_root, args.output_root, args.data_root)
        print(json.dumps(output, ensure_ascii=False, indent=2))
    if not (args.prepare or args.run or args.summary or args.evaluate):
        parser.error("choose at least one of --prepare, --run, --summary, or --evaluate")
    return 1 if args.run and failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
