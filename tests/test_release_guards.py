import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from agent_cleaning import clean_features
from agent_features import apply_target_ops
from agent_models import Model
from agent_researcher import normalize_spec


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


if __name__ == "__main__":
    unittest.main()
