"""Run with SPEC_SMOKE_DIR=/new/directory to keep wire captures and submissions."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

import numpy as np
import pandas as pd
from fake_llm_server import make_server


ROOT = Path(__file__).resolve().parents[1]
MODES = ("legacy", "minimal", "signal", "mixed")


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@unittest.skipUnless(os.getenv("SPEC_RUN_E2E"), "opt-in model training and fake HTTP smoke")
class EndToEndTests(unittest.TestCase):
    def setUp(self):
        if os.getenv("SPEC_SMOKE_DIR"):
            self.root = Path(os.environ["SPEC_SMOKE_DIR"])
        else:
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            self.root = Path(temp.name)

    def run_mode(self, mode, offline=False):
        work = self.root / (("offline-" if offline else "http-") + mode)
        work.mkdir(parents=True, exist_ok=False)
        rng = np.random.default_rng(42)
        n = 640
        x = rng.normal(size=n)
        frame = pd.DataFrame({"client_id": np.arange(n), "x": x, "meter": rng.normal(size=n)})
        frame.loc[480:, "meter"] += 4
        train = frame.iloc[:480].copy()
        train["churn"] = (x[:480] + rng.normal(size=480) > 0).astype(int)
        train.to_csv(work / "train.csv", index=False)
        test = frame.iloc[480:]
        test.to_csv(work / "test.csv", index=False)
        sample = pd.DataFrame({"client_id": test.client_id, "churn": .5})
        sample.to_csv(work / "sample_submission.csv", index=False)
        (work / "task.md").write_text("Бинарная классификация churn. Метрика ROC-AUC. Ответ — вероятность.")
        run = work / "run"
        capture = work / "wire.jsonl"
        with make_server(capture=capture, mode_test=True) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            env = {**os.environ, "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                   "OPENAI_MODEL": "test", "AUTOML_PROVIDER": "openai", "OPENAI_API_KEY": "",
                   "AGENT_FINAL_SEEDS": "1", "AGENT_MAX_TOKENS": "100000", "AGENT_STRUCTURED": "1"}
            cmd = [sys.executable, str(ROOT / "solution.py"), str(work / "task.md"),
                   "--run-dir", str(run), "--time-budget", "3" if offline else "39", "--folds", "1",
                   "--n-jobs", "1", "--seed", "42"]
            if mode != "legacy":
                cmd.extend(["--spec-mode", mode])
            if offline:
                cmd.append("--offline")
            try:
                result = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=100)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        out = pd.read_csv(work / "submission.csv")
        self.assertEqual(out.columns.tolist(), sample.columns.tolist())
        self.assertEqual(out.client_id.tolist(), sample.client_id.tolist())
        self.assertTrue(out.churn.between(0, 1).all())
        self.assertEqual(json.loads(result.stdout)["mode"], mode)
        if offline:
            self.assertFalse(capture.exists())
            return
        calls = jsonl(run / "llm_calls.jsonl")
        wire = jsonl(capture)
        self.assertEqual([row["messages"] for row in calls], [row["messages"] for row in wire])
        self.assertTrue(all(row["response_format"] == wire[0]["response_format"] for row in wire))
        self.assertEqual(calls[0]["request_id"], calls[1]["request_id"])
        self.assertEqual(calls[0]["outcome"], "schema_error")
        for row in calls:
            if mode == "legacy":
                continue
            ids = row["sent_hint_ids"]
            body = row["messages"][1]["content"]
            for hint in ("feature_shift", "rare_class_weights", "gamma_tail", "entity_lag"):
                self.assertEqual(hint in body, hint in ids)
        if mode in ("signal", "mixed"):
            self.assertTrue(any("feature_shift" in row["sent_hint_ids"] for row in calls))
        if mode == "mixed":
            self.assertTrue(any(not row["sent_hint_ids"] for row in calls))
        trials = jsonl(run / "experiments.jsonl")
        linked = [r for r in trials if r.get("source") == "llm"]
        self.assertTrue({"ok", "duplicate", "spec_error"} <= {r["outcome"] for r in linked})
        self.assertTrue(all(r["request_id"] in {c["request_id"] for c in calls} for r in linked))
        self.assertTrue(any(r.get("source") == "offline" for r in trials))

    def test_offline(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                self.run_mode(mode, offline=True)

    def test_http(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                self.run_mode(mode)
