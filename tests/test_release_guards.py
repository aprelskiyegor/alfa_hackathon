import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from agent_cleaning import clean_features
from agent_features import apply_ops, apply_target_ops
from agent_metrics import score
from agent_models import Model
from agent_runner import Agent
from agent_schemas import proposal_json_schema
from agent_task import _expand_text
from agent_validation import choose_split, stopping_split
from agent_researcher import OfflineResearcher, normalize_spec


class ReleaseGuards(unittest.TestCase):
    def test_train_defined_parsing_and_preserved_identifiers(self):
        train = pd.DataFrame({"id": ["001", "002", "003"], "region_code": ["01", "02", "03"],
                              "rate": ["1,5%", "2,5%", "?"], "place": [" East ", "east", "West"]})
        test = pd.DataFrame({"id": ["009", "008"], "region_code": ["09", "01"],
                             "rate": ["5,5%", "bad"], "place": ["EAST", "New"]})
        audit = clean_features(train, test, {"id"}, {})
        self.assertEqual(test.id.tolist(), ["009", "008"])
        self.assertEqual(test.region_code.tolist(), ["09", "01"])
        self.assertEqual(test.place.iloc[0], train.place.iloc[0])
        self.assertEqual(test.place.iloc[1], "New")
        np.testing.assert_allclose(test.rate, [.055, np.nan])
        self.assertEqual(audit["rate"]["unparsed_test"], 1)

    def test_invalid_llm_proposals_do_not_train(self):
        task = SimpleNamespace(task_type="regression", target="y")
        for spec in ({"family": "histgb", "params": {"loss": "mse"}},
                     {"family": "linear", "params": {"degree": 2}},
                     {"features": [{"op": "group_stats", "cols": ["y"], "by": ["group"]}]}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                normalize_spec(spec, task, None)
        model = Model({"family": "histgb", "params": {"loss": "poisson"}, "offset": "lag"}, task)
        with patch.object(model, "_fit_histgb") as fit, self.assertRaisesRegex(ValueError, "poisson"):
            model.fit(pd.DataFrame({"lag_key": [4., 1.]}), [1., 3.], [])
        fit.assert_not_called()

    def test_target_encoding_ignores_same_time_and_future(self):
        features = pd.DataFrame({"group": ["x"] * 5})
        def encoded(labels):
            return apply_target_ops(features, [{"op": "target_encode", "cols": ["group"]}],
                                    np.array(labels), 4, np.arange(4), None,
                                    time_values=[1, 2, 2, 3, 4])["te_group"].to_numpy()
        np.testing.assert_allclose(encoded([2, 7, 9, 100])[:3], [np.nan, 2, 2])
        np.testing.assert_allclose(encoded([2, 70, 90, 1000])[:3], [np.nan, 2, 2])

    def test_new_entities_use_group_folds_even_if_ids_increase(self):
        train = pd.DataFrame({"entity_id": np.repeat(np.arange(20), 6), "y": [0, 1] * 60})
        test = pd.DataFrame({"entity_id": np.repeat(np.arange(20, 25), 4)})
        task = SimpleNamespace(feature_cols=["entity_id"], target="y", task_type="classification")
        split = choose_split(task, train, test, n_folds=3)
        self.assertEqual(split["kind"], "group_holdout")
        self.assertEqual(len(split["folds"]), 3)
        for fit, valid in split["folds"]:
            self.assertTrue(set(train.entity_id.iloc[fit]).isdisjoint(train.entity_id.iloc[valid]))

    def test_timestamp_wins_over_calendar_month(self):
        train = pd.DataFrame({"when__month": np.repeat([1, 2, 3, 4], 30),
                              "when__ts_days": np.arange(120), "y": np.arange(120, dtype=float)})
        test = pd.DataFrame({"when__month": [5] * 12, "when__ts_days": np.arange(120, 132)})
        task = SimpleNamespace(feature_cols=["when__month", "when__ts_days"],
                               target="y", task_type="regression")
        self.assertEqual(choose_split(task, train, test)["column"], "when__ts_days")

    def test_early_stopping_respects_time_ties_and_groups(self):
        y = np.tile([0, 1], 30)
        times = np.repeat(np.arange(20), 3)
        fit, stop = stopping_split(y, times=times, classification=True)
        self.assertLess(times[fit].max(), times[stop].min())
        groups = np.repeat(np.arange(10), 6)
        fit, stop = stopping_split(y, groups=groups, classification=True)
        self.assertTrue(set(groups[fit]).isdisjoint(groups[stop]))
        _, stop = stopping_split(y, times=np.zeros(len(y)))
        self.assertIsNone(stop)

    def test_text_fit_is_independent_of_validation_documents(self):
        train = pd.DataFrame({"text": [f"common marker{i % 4} record{i}" for i in range(48)]})
        test = pd.DataFrame({"text": ["common marker2 example"]})
        fit = np.arange(36)
        left, pred = _expand_text(train, test, set(), fit_rows=fit)
        train.loc[36:, "text"] = "foreign foreign vocabulary only"
        right, second_pred = _expand_text(train, test, set(), fit_rows=fit)
        self.assertTrue(any("__svd_" in col for col in left))
        pd.testing.assert_frame_equal(left.iloc[fit], right.iloc[fit])
        pd.testing.assert_frame_equal(pred, second_pred)

    def test_clipping_uses_only_fit_quantiles(self):
        source = pd.DataFrame({"v": np.r_[np.arange(100), -1e9, 1e9]})
        out, _ = apply_ops(source, [], [{"op": "clip_quantiles", "cols": ["v"]}], fit_rows=np.arange(100))
        np.testing.assert_allclose(out.v.iloc[-2:].to_numpy(), [.99, 98.01])

    def test_log_loss_preserves_non_alphabetic_class_order(self):
        task = SimpleNamespace(metric="log_loss", task_type="classification", classes=["b", "a"])
        value = score(task, ["a", "b"], np.array([[.01, .99], [.99, .01]]))
        self.assertAlmostEqual(value, -np.log(.99))

    def test_gateway_schema_keeps_feature_arguments(self):
        defs = proposal_json_schema()["$defs"]
        operations = {v["properties"]["op"]["enum"][0]: v for v in defs["FeatureOp"]["anyOf"]}
        self.assertEqual(operations["cyclic"]["required"], ["op", "cols", "period"])
        self.assertIn("pairs", operations["product"]["required"])
        self.assertNotIn("custom", operations)
        self.assertIn("features", defs["ExperimentSpec"]["required"])

    def test_plateau_counts_finished_fits_and_resets_after_feature_gain(self):
        agent = Agent.__new__(Agent)
        agent.best = {"score": .8}
        tuned = {"status": "ok", "hypothesis": "тюнинг lightgbm", "verdict": "не лучше"}
        agent.history = [{**tuned, "status": "error"}] * 40
        self.assertFalse(agent._offline_tuning_on_plateau())
        agent.history = [tuned] * 40
        self.assertTrue(agent._offline_tuning_on_plateau())
        agent.history.append({"status": "ok", "hypothesis": "новые признаки", "verdict": "улучшение — принято"})
        self.assertFalse(agent._offline_tuning_on_plateau())

    def test_tuning_keeps_each_family_leaders_feature_recipe(self):
        task = SimpleNamespace(maximize=False)
        researcher = OfflineResearcher(task, {})
        leader = {"family": "catboost", "params": {"loss_function": "MAE"},
                  "features": [{"op": "log1p", "cols": ["x"]}]}
        state = {"best": {"spec": {"family": "lightgbm"}, "score": 1.0},
                 "history": [{"status": "ok", "spec": leader, "score": 1.1, "seconds": 1}]}
        moves = researcher._tuning_moves(state, n=100)
        catboost = [spec for _, spec, _ in moves if spec["family"] == "catboost"]
        self.assertTrue(catboost)
        self.assertTrue(all(spec["features"] == leader["features"] and
                            spec["params"]["loss_function"] == "MAE" for spec in catboost))

    def test_ensemble_pool_ranks_on_selection_fold_and_keeps_families(self):
        agent = Agent.__new__(Agent)
        agent.task = SimpleNamespace(maximize=True, metric="macro_f1")
        agent.history = [
            {"id": "a", "status": "ok", "spec": {"family": "lightgbm"}, "score": .80, "fold_scores": [.62, .98]},
            {"id": "b", "status": "ok", "spec": {"family": "lightgbm"}, "score": .75, "fold_scores": [.90, .60]},
            {"id": "c", "status": "ok", "spec": {"family": "catboost"}, "score": .72, "fold_scores": [.72, .72]},
        ]
        agent.fold_preds = dict.fromkeys(("a", "b", "c"))
        agent.split = {"folds": [None, None]}
        agent.best = agent.history[0]
        with (patch.object(agent, "_greedy", side_effect=lambda pool, *_: [pool[0]]) as greedy,
              patch.object(agent, "_blend_scores", return_value=[.5]), patch.object(agent, "log")):
            agent.select_ensemble(max_candidates=1)
        pools = [(call.args[1], call.args[0]) for call in greedy.call_args_list]
        self.assertIn(([0], ["b", "c"]), pools)
        self.assertIn(([1], ["a", "c"]), pools)


if __name__ == "__main__":
    unittest.main()
