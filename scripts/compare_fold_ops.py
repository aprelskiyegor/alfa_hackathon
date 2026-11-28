"""Paired feature ablations on the Energy and Concrete task.md snapshots exported by PostgreSQL."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_features import fold_features
from agent_metrics import score
from agent_models import Model
from agent_runner import Agent
from agent_schemas import ExperimentSpec

SEED = 42


def compare(name, task_path, column, group, legacy):
    with tempfile.TemporaryDirectory() as tmp:
        agent = Agent(task_path, time_budget=60, seed=SEED, n_jobs=1, offline=True,
                      run_dir=tmp, submission_paths=[Path(tmp) / "submission.csv"])
        agent.setup()
        mix = [{"op": "bin", "cols": [column], "q": 10},
               {"op": "freq_encode", "cols": [group]},
               {"op": "group_stats", "by": [group], "cols": [column], "stats": ["mean", "rank_pct"]}]
        recipes = {"base": [], "bin": [mix[0]], "normal": [{"op": "quantile_transform", "cols": [column],
                   "distribution": "normal", "n_quantiles": 100}], "clip": [{"op": "quantile_clip",
                   "cols": [column], "lower": .05, "upper": .95}]}
        configs = [("linear", "mixed-old", mix), ("linear", "mixed-fold", mix)]
        configs += [(family, label, ops) for family in ["linear", "lightgbm"] for label, ops in recipes.items()]
        rows = []
        for fold, (fit, valid) in enumerate(agent.split["folds"], 1):
            raw, cats = agent._base_for_rows(fit)
            nonconstant = sum(raw.iloc[fit].nunique(dropna=False) > 1)
            lower, upper = raw.iloc[fit][column].quantile([.05, .95])
            tail = ((raw.iloc[valid][column] < lower) | (raw.iloc[valid][column] > upper)).to_numpy()
            for family, label, ops in configs:
                start = time.perf_counter()
                if label == "mixed-old":
                    frame, categorical = legacy.apply_ops(raw, cats, ops)
                    frame = frame.loc[:, frame.iloc[fit].nunique(dropna=False) > 1]
                else:
                    frame, categorical, _, _ = fold_features(raw, cats, ops, fit, y=agent.y.to_numpy(),
                                                            classes=agent.task.classes, seed=SEED)
                spec = ExperimentSpec(family=family).model_dump()
                model = Model(spec, agent.task, SEED, n_jobs=1)
                model.fit(frame.iloc[fit], agent.y.iloc[fit], categorical, seconds=30, n_estimators=120)
                pred = model.predict(frame.iloc[valid])
                elapsed = time.perf_counter() - start
                value = score(agent.task, agent.y.iloc[valid], pred)
                tail_metric = score(agent.task, agent.y.iloc[valid[tail]], pred[tail]) if tail.any() else None
                rows.append(dict(case=name, model=family, recipe=label, fold=fold, metric=agent.task.metric,
                                 split=agent.split["kind"], seed=SEED,
                                 split_hash=hashlib.sha256(fit.tobytes()+b"|"+valid.tobytes()).hexdigest()[:12],
                                 fit=len(fit), valid=len(valid), tail_n=int(tail.sum()), tail_lo=lower, tail_hi=upper,
                                 added=frame.shape[1]-nonconstant, seconds=elapsed, score=value, tail_score=tail_metric))
        return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("energy", type=Path)
    ap.add_argument("concrete", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    os.environ["AGENT_SMALL_DATA_CV"] = "0"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "legacy.py"
        path.write_bytes(subprocess.check_output(["git", "show", "e4a5568:agent_features.py"], cwd=ROOT))
        spec = importlib.util.spec_from_file_location("legacy", path)
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        rows = []
        for name, task, c, group in [("energy", args.energy, "Appliances", "date__hour"),
                                     ("concrete", args.concrete, "feature_0", "feature_7")]:
            db = task.with_name("db_report.json")
            event = json.loads(db.read_text()).get("event_time") if db.exists() else None
            if event:
                os.environ["AGENT_TIME_COLUMN"] = event + "__ts_days"
            else:
                os.environ.pop("AGENT_TIME_COLUMN", None)
            rows.extend(compare(name, task, c, group, legacy))
        pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
