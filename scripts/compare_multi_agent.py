"""Сравнение контрольного режима и --multi-agent на одной задаче с независимой отложенной выборкой.

python scripts/compare_multi_agent.py TASK_DIR OUT_DIR [--budget 600] [--seed 42] [--holdout 0.2] [--modes control,multi]

- из train.csv задачи отрезается holdout (доля --holdout, фиксированный seed): агент его не видит, по нему
  потом считается метрика финального submission — независимая проверка выбранного финалиста;
- оба режима запускаются на одной и той же копии данных, с одним seed, бюджетом времени и лимитами LLM
  (переменные окружения LLM, AGENT_MAX_TOKENS, AGENT_MAX_COST берутся из окружения как есть);
  фолды одинаковые: схему валидации хост выбирает детерминированно по данным и seed;
- итог: OUT_DIR/summary.json и таблица в stdout — метрика по фолдам лучшей модели, holdout, число уникальных
  выполненных опытов, число баз, LLM-вызовы/токены/рубли.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent_metrics import METRICS  # noqa: E402


def prepare(task_dir: Path, work: Path, frac: float, seed: int, by: str | None = None) -> tuple[Path, pd.DataFrame]:
    """by — столбец времени: holdout = последний период train (как test «в будущем»); иначе случайная доля frac."""
    work.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(task_dir / "train.csv")
    if by:
        mask = (train[by] == train[by].max()).to_numpy()
    else:
        rng = np.random.default_rng(seed)
        mask = rng.random(len(train)) < frac
    train[~mask].to_csv(work / "train.csv", index=False)
    for name in ("test.csv", "sample_submission.csv", "task.md", "data_dictionary.csv"):
        if (task_dir / name).exists():
            shutil.copy(task_dir / name, work / name)
    holdout = train[mask].reset_index(drop=True)
    # holdout как дополнительный «test»: агент делает прогноз и на него, но меток не видит
    return work, holdout


def run_mode(mode: str, work: Path, out: Path, budget: float, seed: int, env: dict) -> dict:
    run_dir = out / f"run_{mode}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cmd = [sys.executable, str(ROOT / "solution.py"), str(work / "task.md"), "--time-budget", str(budget),
           "--seed", str(seed), "--run-dir", str(run_dir)]
    if mode == "multi":
        cmd.append("--multi-agent")
    if mode == "offline":
        cmd.append("--offline")
    started = time.time()
    with open(out / f"{mode}.stderr", "w") as err, open(out / f"{mode}.stdout", "w") as so:
        code = subprocess.call(cmd, cwd=work, env=env, stdout=so, stderr=err)
    sub = work / "submission.csv"
    keep = out / f"submission_{mode}.csv"
    if sub.exists():
        shutil.copy(sub, keep)
    return {"mode": mode, "exit": code, "wall_seconds": round(time.time() - started, 1), "run_dir": str(run_dir),
            "submission": str(keep)}


def holdout_metric(run_dir: Path, work: Path, holdout: pd.DataFrame, seed: int) -> dict:
    """Независимая проверка: финальные члены (их спецификации из журнала) дообучаются на всём train агента и
    предсказывают holdout. Код обучения — тот же Agent._refit, метки holdout в поиск не попадали."""
    from agent_runner import Agent

    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    members = report.get("final_members") or []
    counts = report.get("final_counts") or {}
    journal = [json.loads(line) for line in (run_dir / "experiments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {r["id"]: r for r in journal if "id" in r}
    tmp = work.parent / (work.name + f"_check_{run_dir.name}")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(work, tmp, ignore=shutil.ignore_patterns("agent_runs", "submission.csv"))
    task_md = tmp / "task.md"
    # подменяем test на holdout (без таргета): тот же препроцессинг, что у агента (all_X = train + «test»)
    test_cols = list(pd.read_csv(tmp / "test.csv", nrows=0).columns)
    holdout[[c for c in test_cols if c in holdout.columns]].to_csv(tmp / "test.csv", index=False)
    agent = Agent(task_md, time_budget=3600, seed=seed, offline=True, run_dir=str(tmp / "check_run"))
    agent.setup()
    target = agent.task.target
    preds, weights = [], []
    n_seeds = max(1, int(os.getenv("AGENT_FINAL_SEEDS", 3)))
    for m in members:
        rec = by_id[m]
        per = [agent._refit(rec, seconds=600, seed=seed + s)[0] for s in range(n_seeds)]
        preds.append(np.mean(per, axis=0))
        weights.append(counts.get(m, 1))
    if not preds:
        return {}
    blend = np.average(np.stack(preds), axis=0, weights=np.asarray(weights, float))
    task = agent.task
    y = holdout[target]
    metric = METRICS[task.metric]
    if task.task_type == "regression":
        value = metric.fn(y.to_numpy(float), blend)
    else:
        value = metric.fn(y.astype(str).to_numpy(), blend, [str(c) for c in task.classes])
    shutil.rmtree(tmp, ignore_errors=True)
    return {"holdout_metric": round(float(value), 6), "holdout_rows": len(holdout), "members": members}


def collect(run_dir: Path) -> dict:
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    journal = [json.loads(line) for line in (run_dir / "experiments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    recs = [r for r in journal if "id" in r]
    ok = [r for r in recs if r.get("status") == "ok"]
    best = report.get("best") or {}
    bases = sorted({r.get("base_id") or (r.get("vs_base") or {}).get("id") or (r.get("best_before") or {}).get("id")
                    for r in ok} - {None})
    by_source: dict[str, list] = {}
    for r in recs:
        by_source.setdefault(r.get("source"), []).append(r)
    outcomes: dict[str, int] = {}
    for r in recs:
        outcomes[r.get("outcome", r.get("status"))] = outcomes.get(r.get("outcome", r.get("status")), 0) + 1
    return {"best_id": best.get("id"), "best_score": best.get("score"), "best_fold_scores": best.get("fold_scores"),
            "best_source": next((r.get("source") for r in recs if r["id"] == best.get("id")), None),
            "experiments": len(recs), "unique_ok_experiments": len(ok),
            "parent_bases_of_ok_experiments": len(bases),
            "role_bases_used": len((report.get("multi_agent") or {}).get("bases_used") or []),
            "outcomes": outcomes,
            "by_source": {k: {"runs": len(v), "ok": sum(x.get("status") == "ok" for x in v),
                              "improved": sum(x.get("outcome") == "improved" for x in v)} for k, v in by_source.items()},
            "final_members": report.get("final_members"), "llm": report.get("llm"),
            "elapsed": report.get("elapsed_seconds"), "multi_agent": report.get("multi_agent")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--budget", type=float, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--modes", default="control,multi")
    ap.add_argument("--holdout-by", default=None, help="столбец времени: holdout = его последний период в train")
    args = ap.parse_args()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work, holdout = prepare(Path(args.task_dir).resolve(), out / "data", args.holdout, args.seed, args.holdout_by)
    env = dict(os.environ)
    results = []
    for mode in args.modes.split(","):
        info = run_mode(mode, work, out, args.budget, args.seed, env)
        run_dir = Path(info["run_dir"])
        if (run_dir / "report.json").exists():
            info.update(collect(run_dir))
            try:
                info.update(holdout_metric(run_dir, work, holdout, args.seed))
            except Exception as exc:  # noqa: BLE001
                info["holdout_error"] = f"{type(exc).__name__}: {exc}"
        results.append(info)
        (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for r in results:
        llm = r.get("llm") or {}
        print(f"{r['mode']:8s} exit={r['exit']} best={r.get('best_id')} cv={r.get('best_score')} folds={r.get('best_fold_scores')} "
              f"holdout={r.get('holdout_metric')} ok_exps={r.get('unique_ok_experiments')} bases={r.get('parent_bases_of_ok_experiments')} "
              f"llm_calls={llm.get('calls')} tokens={llm.get('tokens')} cost={llm.get('cost_rub')}")


if __name__ == "__main__":
    main()
