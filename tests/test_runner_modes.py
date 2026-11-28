import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import solution
from agent_runner import Agent


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.agent = Agent(Path(temp.name) / "task.md", run_dir=temp.name)
        self.agent.split = {"note": "test позже train", "kind": "time", "column": "year",
                            "folds": [(np.array([0]), np.array([1]))]}
        self.agent.entity_keys = [{"cols": ["site"], "target_purity_within_key": .9,
                                   "test_rows_with_known_key": .75, "train_rows_repeated": .8}]
        self.agent.te_candidates = []
        self.agent.shift = {}
        self.agent.task = SimpleNamespace(task_type="regression", metric="rmse")
        self.agent.fold_fingerprint = "fold-a"

    def test_findings_preserve_measurement(self):
        self.assertIn("самый большой выигрыш", str(self.agent._findings()))
        self.agent.spec_mode = "minimal"
        facts = str(self.agent._findings())
        self.assertIn("75%", facts)
        self.assertIn("site", facts)
        self.assertNotIn("самый большой выигрыш", facts)

    def test_journal_keeps_execution_and_prompt_bases(self):
        self.agent.best = {"id": "exp_002", "score": 1.0, "spec": {"family": "lightgbm", "features": []}}
        meta = {"request_id": "llm-1", "base_id": "exp_001", "proposal_index": 0}
        with patch.object(self.agent, "_plain_features", side_effect=RuntimeError("fit error")):
            record = self.agent.run_experiment("h", {"extends_best": True}, "llm", proposal=meta)
        self.assertEqual(record["outcome"], "training_error")
        self.assertEqual(record["execution_base_id"], "exp_002")
        self.assertEqual(record["base_id"], "exp_001")
        duplicate = self.agent.run_experiment("h", {"extends_best": True}, "llm", proposal=meta)
        self.assertEqual(duplicate["outcome"], "duplicate")
        invalid = self.agent.run_experiment("h", {"family": "absent"}, "llm", proposal=meta)
        self.assertEqual(invalid["outcome"], "spec_error")


class CliModesTests(unittest.TestCase):
    def test_platform_command_defaults_to_mixed_and_explicit_flags_override_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_path = Path(tmp) / "task.md"
            for args, expected in (([], "mixed"), (["--spec-mode", "legacy"], None),
                                   (["--spec-mode", "minimal"], "minimal"),
                                   (["--spec-mode", "signal"], "signal"),
                                   (["--spec-mode", "mixed"], "mixed")):
                with self.subTest(args=args), patch.object(solution, "_hard_deadline"), \
                        patch.object(solution, "_has_csv", return_value=True), \
                        patch.object(solution, "_submission_paths", return_value=[]), \
                        patch.object(solution, "Agent") as agent:
                    agent.return_value.run.return_value = {}
                    self.assertEqual(solution.main([str(task_path), *args]), 0)
                    self.assertEqual(agent.call_args.kwargs["spec_mode"], expected)
