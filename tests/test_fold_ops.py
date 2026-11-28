import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from pydantic import ValidationError

from agent_features import fold_features
from agent_fold_ops import FittedOp
from agent_runner import Agent
from agent_schemas import ExperimentSpec, proposal_json_schema
from agent_task import add_entity_history, prepare_base


def operation(kind, **kwargs):
    return ExperimentSpec(features=[dict(op=kind, **kwargs)]).features[0].model_dump()


class Operators(unittest.TestCase):
    def test_isolation_and_order(self):
        fit = [4, 1, 3, 0, 2]
        data = pd.DataFrame({"x": [1., 1, 2, 3, 5, 7, 9], "k": ["a", "a", "a", "b", None, "a", "z"]},
                            index=[90, 4, 43, 32, 8, 7, 12])
        ops = [operation("bin", cols=["x"], q=4), operation("freq_encode", cols=["k"]),
               operation("group_stats", by="k", cols=["x"], stats=["mean", "std", "rank_pct", "count"]),
               operation("quantile_transform", cols=["x"], distribution="normal", n_quantiles=4),
               operation("quantile_clip", cols=["x"], lower=.25, upper=.75)]
        altered = data.copy()
        altered.iloc[-2:] = [[-1e16, "b"], [1e16, None]]
        for op in ops:
            ref = FittedOp.fit(op, data.iloc[fit], 42)
            alternative = FittedOp.fit(op, altered.iloc[fit], 42)
            pd.testing.assert_frame_equal(ref.transform(data), alternative.transform(data))
            self.assertTrue(ref.transform(altered).index.equals(data.index))
        def compute(frame):
            return fold_features(frame, ["k"], ops, fit, y=np.arange(6), classes=None, seed=4)[0]
        pd.testing.assert_frame_equal(compute(data).iloc[fit], compute(altered).iloc[fit])
        got = compute(data)
        self.assertAlmostEqual(got.iloc[5]["k__freq"], .6)
        self.assertAlmostEqual(got.iloc[6]["k__freq"], 0)
        self.assertAlmostEqual(got.iloc[0]["x__rank_in_k"], .5)
        self.assertEqual(got.iloc[5]["x__rank_in_k"], 1)
        self.assertTrue(got.iloc[[3, 4, 6]]["x__rank_in_k"].isna().all())
        self.assertAlmostEqual(got.iloc[5]["x__mean_by_k"], 4/3)
        self.assertTrue(np.isnan(got.iloc[6]["x__mean_by_k"]))
        self.assertEqual(got.iloc[6]["x__count_by_k"], 0)
        self.assertEqual(got.iloc[5]["x__clip"], 3)

    def test_edges(self):
        data = pd.DataFrame({"x": [1., 1, 1, 2, np.nan, -1e6, 1e6], "c": [2.] * 6 + [np.nan],
                             "e": [np.nan] * 6 + [3.]})
        for kind, kw in [("bin", {"q": 4}), ("quantile_clip", {"lower": .25, "upper": .75}),
                         ("quantile_transform", {"distribution": "uniform", "n_quantiles": 90})]:
            op = operation(kind, cols=["x", "c", "e"], **kw)
            state = FittedOp.fit(op, data.iloc[:5], 42)
            out = state.transform(data)
            self.assertIn("e", state.notes)
            self.assertTrue(out.iloc[:, 2].isna().all())
            self.assertTrue(np.isnan(out.iloc[4, 0]) and np.isnan(out.iloc[-1, 1]))
            if kind == "bin":
                self.assertEqual(out.iloc[[0, 3, 5, 6], 0].tolist(), [0., 1., 0., 1.])
            if kind == "quantile_transform":
                self.assertEqual(out.iloc[[5, 6], 0].tolist(), [0., 1.])
                self.assertEqual(out.iloc[0, 1], .5)
        for bad in [dict(op="quantile_clip", cols=["x"], lower=.9, upper=.1),
                    dict(op="quantile_transform", cols=[], distribution="uniform"),
                    dict(op="quantile_transform", cols=["x"], distribution="normal", n_quantiles=1001)]:
            with self.assertRaises(ValidationError):
                ExperimentSpec(features=[bad])
        op = operation("quantile_transform", cols=["x"], distribution="normal")
        with self.assertRaisesRegex(ValueError, "numeric"):
            FittedOp.fit(op, data.astype(str), 42)
        with self.assertRaisesRegex(ValueError, "already exists"):
            FittedOp.fit(op, data, 42).transform(data.assign(x__qt_normal=1))
        self.assertIn("QuantileClip", proposal_json_schema()["$defs"])

    def test_chain_including_target_and_deferred_drop(self):
        x = pd.DataFrame({"x": np.arange(18.), "k": ["a", "b"] * 9})
        ops = [{"op": "drop", "cols": ["k", "x__bin"]}, {"op": "bin", "cols": ["x"], "q": 3},
               {"op": "target_encode", "cols": ["x__bin"]},
               {"op": "target_lag", "cols": ["k"]},
               {"op": "diff", "pairs": [["te_x__bin", "lag_k"]]}]
        def compute(y):
            return fold_features(x, ["k"], ops, np.arange(12), y=y, seed=42, classes=None,
                                 time_values=x.x)[0]
        y = np.arange(15.)
        got = compute(y)
        y[12:] *= -100
        pd.testing.assert_frame_equal(got, compute(y))
        self.assertNotIn("x__bin", got)
        self.assertAlmostEqual(got.lag_k.iloc[12], 10.)
        np.testing.assert_allclose(got["te_x__bin__minus__lag_k"], got.te_x__bin - got.lag_k)
        with self.assertRaisesRegex(ValueError, "fold-isolated"):
            fold_features(x, [], [{"op": "custom"}], [0, 1], y=y, seed=42, classes=None)

    def test_history_uses_only_fit_and_strict_past(self):
        fit = pd.DataFrame({"device_id": list(range(12)) * 4,
                            "date": pd.date_range("2020", periods=48, freq="h")})
        query = pd.DataFrame({"device_id": [0, 0, 500], "date": [fit.date[36]] * 3})
        add_entity_history(fit, query, "date")
        self.assertEqual(query.hist__device_id__total.tolist(), [4, 4, 0])
        self.assertEqual(query.hist__device_id__events_1d.tolist(), [2, 2, 0])
        self.assertEqual(query.hist__device_id__hours_since_prev.iloc[0], 12)

    def test_text_and_sentinel(self):
        fit = pd.DataFrame({"x": [-999.] * 3 + list(range(57)),
                            "t": [f"unique{i} type{i%3} group{i%2}" for i in range(60)]})
        query = fit.iloc[:10].copy()
        query.index += 100
        a, _, _, _ = prepare_base(fit.copy(), query.copy(), {})
        b, other, _, _ = prepare_base(fit.copy(), query.assign(x=-1e19, t="unseen word only"), {})
        pd.testing.assert_frame_equal(a, b)
        self.assertTrue(a.x.iloc[:3].isna().all())
        self.assertTrue(any("__svd" in c for c in a))
        self.assertEqual(list(other.columns), list(a.columns))


class Submission(unittest.TestCase):
    def test_all_paths(self):
        for temporal in [False, True]:
            with self.subTest(temporal=temporal), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                rng = np.random.default_rng(23)
                x = rng.lognormal(size=210)
                d = pd.DataFrame({"id": [f"{i:04}" for i in range(210)], "x": x,
                                  "event_time": np.arange(210) if temporal else rng.normal(size=210)})
                d[:170].assign(y=np.sqrt(x[:170])).to_csv(path/"train.csv", index=False)
                d[170:].to_csv(path/"test.csv", index=False)
                template = d.iloc[:169:-1][["id"]].assign(y=0)
                template.to_csv(path/"sample_submission.csv", index=False)
                (path/"task.md").write_text("Regression. RMSE. Predict y.")
                with patch.dict(os.environ, AGENT_SMALL_DATA_CV="0", AGENT_FINAL_SEEDS="1"):
                    agent = Agent(path/"task.md", offline=True, time_budget=60, n_jobs=1)
                    agent.setup()
                    def read():
                        csv = pd.read_csv(path/"submission.csv", dtype={"id": str})
                        self.assertEqual(csv.id.tolist(), template.id.tolist())
                        self.assertTrue(np.isfinite(csv.y).all())
                        return csv.y
                    self.assertEqual(read().nunique(), 1)
                    fit_sizes = []
                    original = FittedOp.fit
                    def spy(op, frame, seed):
                        fit_sizes.append(len(frame))
                        return original(op, frame, seed)
                    op = operation("quantile_transform", cols=["x"], distribution="normal")
                    with patch.object(FittedOp, "fit", side_effect=spy):
                        rec = agent.run_experiment("test", {"family":"linear", "features":[op]}, "unit")
                        self.assertEqual(rec["status"], "ok", rec.get("error"))
                        self.assertEqual(fit_sizes, [len(i) for i, _ in agent.split["folds"]])
                        self.assertEqual(agent.split["kind"] == "time", temporal)
                        safety = read()
                        self.assertGreater(safety.nunique(), 1)
                        with patch.object(agent, "_refit", side_effect=ValueError("injected")):
                            agent.finalize()
                        pd.testing.assert_series_equal(read(), safety)
                        agent.finalize()
                        self.assertEqual(fit_sizes[-1], 170)
                        self.assertGreater(read().nunique(), 1)
                        self.assertFalse(np.allclose(read(), safety))
