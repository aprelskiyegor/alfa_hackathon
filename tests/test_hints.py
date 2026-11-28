import unittest

from agent_knowledge import _candidate_status, _rank, select_hints


def _state(task_type="regression", metric="rmse"):
    return {
        "task": {"task_type": task_type, "maximize": task_type == "classification", "metric": metric},
        "validation": {"kind": "time", "folds": 2, "fold_fingerprint": "fold-current"},
        "profile": {
            "target": {"min": 1, "skew": 2, "class_counts": {}, "imbalance_ratio": 1},
            "entity_keys": [],
            "features": {"region": {"dtype": "object"}, "customer": {"dtype": "object"}},
        },
        "shift": {"auc": 0.9, "top_shifted_features": [{"feature": "region", "importance_share": 0.3}]},
        "history": [],
        "best": {"id": "base", "spec": {"family": "lightgbm", "params": {}, "features": [],
                                                "target_transform": "none", "class_weight": "none"},
                 "diagnostics": {}},
    }


def _run(id_, spec, scores=(2.0, 2.0), *, fingerprint="fold-current", status="ok"):
    return {"id": id_, "status": status, "spec": spec, "fold_scores": list(scores),
            "fold_fingerprint": fingerprint}


def _ids(state):
    return [hint["id"] for hint in select_hints(state, "llm")]


class SelectHintsTests(unittest.TestCase):
    def test_fresh_candidates_rank_above_completed_pairs_and_outcomes_differ(self):
        fresh = _rank("fresh", None)[0]
        self.assertGreater(fresh, _rank("confirmed_positive", 0.1)[0])
        self.assertGreater(fresh, _rank("mixed", 0)[0])
        self.assertGreater(fresh, _rank("confirmed_negative", -0.1)[0])
        self.assertGreater(_rank("failed", None)[0], _rank("confirmed_positive", 0.1)[0])
        self.assertGreater(_rank("confirmed_positive", 0.1)[0], _rank("mixed", 0)[0])

    def test_role_shape_limit_and_stable_tie_order(self):
        state = _state()
        state["profile"]["entity_keys"] = [{"cols": ["customer"], "test_rows_with_known_key": 0.7,
                                             "train_rows_repeated": 0.5}]
        state["best"]["diagnostics"]["error_by_target_decile"] = [
            {"mean_y": 3, "mean_residual(y-pred)": 1}, {"mean_y": 8, "mean_residual(y-pred)": 2}]
        self.assertEqual(select_hints(state, "host"), [])
        hints = select_hints(state, "llm")
        self.assertEqual([h["id"] for h in hints], ["entity_lag", "gamma_tail"])
        self.assertLessEqual(len(hints), 2)
        self.assertTrue(all(set(h) == {"id", "facts", "text"} for h in hints))

    def test_entity_lag_requires_time_repeated_train_key_and_coverage(self):
        state = _state()
        state["profile"]["entity_keys"] = [{"cols": ["customer"], "test_rows_with_known_key": 0.7,
                                             "train_rows_repeated": 0.4}]
        hint = next(h for h in select_hints(state, "llm") if h["id"] == "entity_lag")
        self.assertIn("прошлое значение таргета доступно в момент предсказания", hint["text"])
        state["validation"]["kind"] = "random_holdout"
        self.assertNotIn("entity_lag", _ids(state))
        state["validation"]["kind"] = "time"
        state["profile"]["entity_keys"][0]["train_rows_repeated"] = 0
        self.assertNotIn("entity_lag", _ids(state))
        state["profile"]["entity_keys"][0]["train_rows_repeated"] = 0.4
        state["profile"]["entity_keys"][0]["test_rows_with_known_key"] = 0
        self.assertNotIn("entity_lag", _ids(state))

    def test_entity_prefers_fresh_alternate_key_after_failed_trial(self):
        state = _state()
        state["profile"]["entity_keys"] = [
            {"cols": ["customer"], "test_rows_with_known_key": 0.9, "train_rows_repeated": 0.8},
            {"cols": ["region"], "test_rows_with_known_key": 0.6, "train_rows_repeated": 0.4},
        ]
        failed = {**state["best"]["spec"], "features": [{"op": "target_lag", "cols": ["customer"]}]}
        state["history"] = [_run("bad", failed, status="error")]
        hint = next(h for h in select_hints(state, "llm") if h["id"] == "entity_lag")
        self.assertIn("region", hint["facts"][0])

    def test_gamma_requires_rmse_positive_skew_and_two_underpredicted_numeric_bins(self):
        state = _state(metric="mae")
        state["best"]["diagnostics"]["error_by_target_decile"] = [
            {"mean_y": 3, "mean_residual(y-pred)": 1.2},
            {"mean_y": 8, "mean_residual(y-pred)": 2.3}]
        self.assertNotIn("gamma_tail", _ids(state))
        state["task"]["metric"] = "rmse"
        hints = select_hints(state, "llm")
        gamma = next(h for h in hints if h["id"] == "gamma_tail")
        self.assertIn("mean_y=3, mean(y−pred)=1.2", gamma["facts"][1])
        self.assertIn("mean_y=8, mean(y−pred)=2.3", gamma["facts"][1])
        self.assertIn("LightGBM Gamma", gamma["text"])
        self.assertIn("исходным LightGBM", gamma["text"])
        self.assertIn("RMSE верхнего хвоста", gamma["text"])
        self.assertIn("overall RMSE", gamma["text"])
        state["profile"]["target"]["min"] = 0
        self.assertNotIn("gamma_tail", _ids(state))
        state["profile"]["target"]["min"] = 1
        state["profile"]["target"]["skew"] = 1
        self.assertNotIn("gamma_tail", _ids(state))
        state["profile"]["target"]["skew"] = 2
        state["best"]["diagnostics"]["error_by_target_decile"][-1]["mean_residual(y-pred)"] = -0.1
        self.assertNotIn("gamma_tail", _ids(state))

    def test_rare_class_facts_and_same_fold_weight_comparison_instruction(self):
        state = _state("classification", metric="macro_f1")
        state["profile"]["target"].update(class_counts={"common": 100, "rare": 10}, imbalance_ratio=10)
        state["best"]["diagnostics"]["per_class"] = [
            {"class": "rare", "support": 3, "f1": 0.1}, {"class": "common", "support": 27, "f1": 0.8}]
        hint = next(h for h in select_hints(state, "llm") if h["id"] == "rare_class_weights")
        self.assertIn("класс rare", hint["facts"][0])
        self.assertIn("support=3", hint["facts"][1])
        self.assertIn("F1=0.100", hint["facts"][1])
        self.assertIn("средний F1", hint["facts"][1])
        self.assertIn("на тех же фолдах", hint["text"])
        self.assertIn("по каждому классу", hint["text"])
        self.assertIn("balanced и sqrt_balanced", hint["text"])

    def test_weight_pair_compares_alternatives_against_weighted_current_base(self):
        state = _state("classification", metric="macro_f1")
        state["profile"]["target"].update(class_counts={"common": 100, "rare": 10}, imbalance_ratio=10)
        state["best"]["spec"]["class_weight"] = "sqrt_balanced"
        state["best"]["diagnostics"]["per_class"] = [
            {"class": "rare", "support": 3, "f1": 0.1}, {"class": "common", "support": 27, "f1": 0.8}]
        current = state["best"]["spec"]
        balanced = {**current, "class_weight": "balanced"}
        state["history"] = [_run("current", current, scores=(0.5, 0.5)),
                            _run("balanced", balanced, scores=(0.6, 0.6))]
        hint = next(h for h in select_hints(state, "llm") if h["id"] == "rare_class_weights")
        self.assertTrue(any("class_weight=balanced" in fact and "all" not in fact and "улучшили" in fact
                            for fact in hint["facts"]))

    def test_shift_only_original_columns_and_states_direction_unknown(self):
        state = _state()
        state["shift"]["top_shifted_features"] = [
            {"feature": "generated_x", "importance_share": 1.0},
            {"feature": "region", "importance_share": 0.1}]
        hint = next(h for h in select_hints(state, "llm") if h["id"] == "feature_shift")
        self.assertIn("region", hint["facts"][0])
        self.assertNotIn("generated_x", " ".join(hint["facts"]))
        self.assertIn("направление", hint["facts"][1])
        self.assertIn("неизвестно", hint["facts"][1])
        state["shift"]["top_shifted_features"] = [{"feature": "generated_x", "importance_share": 1.0}]
        self.assertNotIn("feature_shift", _ids(state))
        state["shift"]["top_shifted_features"] = [{"feature": "region", "importance_share": 1.0}]
        state["shift"]["auc"] = 0.8
        self.assertNotIn("feature_shift", _ids(state))

    def test_shift_prefers_fresh_alternate_feature(self):
        state = _state()
        state["shift"]["top_shifted_features"] = [
            {"feature": "region", "importance_share": 0.9},
            {"feature": "customer", "importance_share": 0.1}]
        tested = {**state["best"]["spec"], "features": [{"op": "drop", "cols": ["region"]}]}
        state["history"] = [_run("base", state["best"]["spec"]),
                            _run("tested", tested, scores=(3.0, 3.0))]
        hint = next(h for h in select_hints(state, "llm") if h["id"] == "feature_shift")
        self.assertIn("customer", hint["facts"][0])

    def test_pairs_use_exact_current_base_and_fingerprint(self):
        state = _state()
        gamma = {**state["best"]["spec"], "target_transform": "gamma"}
        base = state["best"]["spec"]
        self.assertEqual(_candidate_status(state, gamma)[0], "fresh")
        state["history"] = [_run("old-control", base, fingerprint="old-folds"),
                             _run("old-treatment", gamma, scores=(1.0, 1.0), fingerprint="old-folds")]
        self.assertEqual(_candidate_status(state, gamma)[0], "fresh")
        state["history"] = [_run("changed-control", {**base, "params": {"num_leaves": 17}}),
                             _run("treatment", gamma, scores=(1.0, 1.0))]
        self.assertEqual(_candidate_status(state, gamma)[0], "fresh")

    def test_completed_pair_direction_and_failures_change_priority_without_hiding(self):
        state = _state()
        base = state["best"]["spec"]
        gamma = {**base, "target_transform": "gamma"}
        state["best"]["diagnostics"]["error_by_target_decile"] = [
            {"mean_y": 3, "mean_residual(y-pred)": 1}, {"mean_y": 8, "mean_residual(y-pred)": 2}]
        state["history"] = [_run("base", base), _run("gamma", gamma, scores=(1.0, 1.0))]
        status, _ = _candidate_status(state, gamma)
        self.assertEqual(status, "confirmed_positive")
        hint = next(h for h in select_hints(state, "llm") if h["id"] == "gamma_tail")
        self.assertTrue(any("все" in f and "фолды" in f for f in hint["facts"]))
        self.assertIn("gamma_tail", _ids(state))
        state["history"][1]["fold_scores"] = [3.0, 3.0]
        self.assertEqual(_candidate_status(state, gamma)[0], "confirmed_negative")
        self.assertIn("gamma_tail", _ids(state))
        state["history"][1]["fold_scores"] = [1.0, 3.0]
        self.assertEqual(_candidate_status(state, gamma)[0], "mixed")
        state["history"][1]["status"] = "error"
        self.assertEqual(_candidate_status(state, gamma)[0], "failed")
        self.assertIn("gamma_tail", _ids(state))
        hint = next(h for h in select_hints(state, "llm") if h["id"] == "gamma_tail")
        self.assertTrue(any("завершился ошибкой" in fact for fact in hint["facts"]))


if __name__ == "__main__":
    unittest.main()
