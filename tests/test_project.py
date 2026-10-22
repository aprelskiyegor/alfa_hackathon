"""Behavioral tests: data contracts, leakage boundaries, API loop, ZIP and deadlines."""
import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd
import joblib

from ruzik_agent.data import load_task, make_split, write_submission
from ruzik_agent.llm import parse_reply
from ruzik_agent.models import PreparedModel, check_feature_code
from ruzik_agent.runtime import run_worker
from ruzik_agent.evaluation import evaluate
from scripts.package_solution import package

ROOT = Path(__file__).resolve().parent.parent


def fixture(root, classification=True):
    root = Path(root)
    rng = np.random.default_rng(7)
    n = 180
    x = rng.normal(size=n)
    frame = pd.DataFrame({"row_key": [f"r{i:04d}" for i in range(n)], "signal": x,
                          "kind": np.where(x > 0, "a", "b"),
                          "answer": np.where(x > 0, "positive", "negative") if classification else x*4 + rng.normal(size=n)*.1})
    test = pd.DataFrame({"row_key": ["t0001", "t0002", "t0003"], "signal": [None, 2., -2.], "kind": ["unseen", "a", None]})
    frame.to_csv(root / "train.csv", index=False)
    test.to_csv(root / "test.csv", index=False)
    pd.DataFrame({"row_key": test.row_key, "answer": ["positive"]*3 if classification else [0.]*3}).to_csv(root / "sample_submission.csv", index=False)
    pd.DataFrame({"feature": frame.columns, "role": ["id", "feature", "feature", "target"],
                  "dtype": ["string", "numeric", "category", "category" if classification else "numeric"]}).to_csv(root / "data_dictionary.csv", index=False)
    (root / "task.md").write_text("# Новая задача\n## Что предсказать\nОсновная метрика: " + ("Macro F1" if classification else "RMSE") + "\nДанные: `stale/participants/train.csv`\n", encoding="utf-8")
    return root / "task.md"


@contextlib.contextmanager
def fake_api(responses):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            content = responses[min(len(calls)-1, len(responses)-1)]
            if content is None:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"test provider failure"}}')
                return
            result = {"id": "test", "object": "chat.completion", "created": 1, "model": "organizer-test",
                      "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(content)}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200}}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class Contracts(unittest.TestCase):
    def test_paths_target_and_output_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            task, train, test, _ = load_task(path)
            self.assertEqual(task.target, "answer")
            self.assertEqual(task.metric, "macro_f1")
            self.assertNotIn("row_key", task.features)
            output = Path(tmp) / "result.csv"
            write_submission(task, test, ["positive", "positive", "negative"], output)
            before = output.read_bytes()
            with self.assertRaises(ValueError):
                write_submission(task, test, ["bad"]*3, output)
            self.assertEqual(output.read_bytes(), before)
            sample = pd.read_csv(Path(tmp) / "sample_submission.csv").iloc[::-1]
            sample.to_csv(Path(tmp) / "sample_submission.csv", index=False)
            with self.assertRaises(ValueError):
                load_task(path)

    def test_regression_and_unknown_categories_all_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            for classification in [True, False]:
                task, train, test, _ = load_task(fixture(tmp, classification))
                for family in ["catboost", "lightgbm", "extra_trees", "linear"]:
                    params = {"iterations": 20} if family == "catboost" else {"n_estimators": 20} if family != "linear" else {}
                    model = PreparedModel({"family": family, "params": params}, task.context(), 42, 1)
                    model.fit(train[task.features], train[task.target])
                    pred = model.predict(test[task.features])
                    self.assertEqual(len(pred), 3)
                    np.testing.assert_array_equal(pred, model.predict(test[task.features]))
                    if not classification:
                        self.assertTrue(np.isfinite(pred).all())

    def test_duplicate_rows_do_not_cross_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            task, train, _, _ = load_task(fixture(tmp))
            copies = train.copy()
            copies.row_key = copies.row_key + "copy"
            train = pd.concat([train, copies], ignore_index=True)
            a, b, manifest = make_split(task, train)
            self.assertEqual(manifest["strategy"], "group_identical_features")
            hashes = pd.util.hash_pandas_object(train[task.features], index=False)
            self.assertFalse(set(hashes.iloc[a]) & set(hashes.iloc[b]))
            a2, b2, m2 = make_split(task, train)
            np.testing.assert_array_equal(b, b2)
            self.assertEqual(manifest["fingerprint"], m2["fingerprint"])

    def test_feature_code_restrictions_and_json(self):
        for code in ["import os\ndef transform(X): return X", "def transform(X):\n X.to_csv('x')\n return X"]:
            with self.assertRaises(ValueError):
                check_feature_code(code)
        reply = parse_reply('<think>analysis</think>```json\n{"action":"finish","reason":"done"}\n```')
        self.assertEqual(reply["action"], "finish")

    def test_macro_calibration_uses_inner_training_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            task, train, test, _ = load_task(fixture(tmp))
            a, b, _ = make_split(task, train)
            candidate = {"family": "catboost", "params": {"iterations": 20}, "decision": "macro_calibrated"}
            model = PreparedModel(candidate, task.context(), 42, 1)
            model.fit(train[task.features].iloc[a], train[task.target].iloc[a])
            self.assertEqual(model.calibration_["rows"], int(np.ceil(.2*len(a))))
            self.assertLess(model.calibration_["rows"], len(a))
            self.assertEqual(len(model.predict(test[task.features])), len(test))

    def test_importance_preserves_names_after_column_reordering(self):
        rng = np.random.default_rng(4)
        frame = pd.DataFrame({"category_noise": rng.choice(["a", "b"], 200), "useful_number": rng.normal(size=200)})
        target = frame.useful_number*5
        model = PreparedModel({"family": "extra_trees", "params": {"n_estimators": 20}},
                              {"categories": ["category_noise"], "task_type": "regression"}, 42, 1)
        model.fit(frame, target)
        importance = model.importance()
        self.assertGreater(importance["useful_number"], importance["category_noise"])

    def test_binary_probabilities_and_positive_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            path.write_text("# Binary\n## Метрика\nROC AUC", encoding="utf-8")
            task, train, test, _ = load_task(path)
            self.assertEqual(task.context()["positive_class"], "positive")
            probability = np.where(train.answer.eq("positive"), .9, .1)
            metrics, _ = evaluate(task.context(), train.answer, probability)
            self.assertEqual(metrics["roc_auc"], 1.)
            output = Path(tmp) / "probability.csv"
            write_submission(task, test, [.5, .9, .1], output)
            self.assertTrue(pd.read_csv(output).answer.between(0, 1).all())
            with self.assertRaises(ValueError):
                write_submission(task, test, [-.1, .5, .8], output)


class EndToEnd(unittest.TestCase):
    def cli(self, task, root, extra=(), env=None, entry=None):
        command = [sys.executable, str(entry or ROOT / "solution.py"), str(task), "--run-dir", str(root),
                   "--time-budget", "80", "--threads", "1", "--initial-trials", "1", *extra]
        return subprocess.run(command, cwd="/tmp", env=env, capture_output=True, text=True, timeout=100)

    def test_llm_generated_code_failure_recovery_and_refit(self):
        invalid = {"action": "experiment", "family": "catboost", "params": {"iterations": 20},
                   "features": "generated", "feature_code": "def transform(X):\n return X.assign(bad=X['absent'])",
                   "hypothesis": "Проверяем обработку ошибки"}
        valid = {**invalid, "hypothesis": "Квадрат сигнала улучшит нелинейное разделение",
                 "feature_code": "def transform(X):\n return X.assign(signal_squared=X['signal']**2)"}
        with tempfile.TemporaryDirectory() as tmp, fake_api([invalid, valid]) as (url, calls):
            path = fixture(tmp)
            run = Path(tmp) / "run"
            env = {**os.environ, "OPENAI_API_KEY": "fake-local-only", "OPENAI_BASE_URL": url, "OPENAI_MODEL": "organizer-test"}
            result = self.cli(path, run, ["--max-trials", "7"], env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((run / "report.json").read_text())
            self.assertEqual(report["status"], "completed")
            llm_trials = [r for r in report["experiments"] if r["source"] == "llm"]
            self.assertEqual([r["status"] for r in llm_trials][:2], ["error", "ok"])
            self.assertEqual(report["final_fit"]["status"], "ok", report["final_fit"])
            self.assertGreaterEqual(len(calls), 2)
            self.assertIn("absent", calls[1]["messages"][1]["content"])
            self.assertTrue((run / "report.html").exists())
            self.assertEqual(len(pd.read_csv(Path(tmp) / "submission.csv")), 3)

    def test_api_failure_preserves_valid_submission(self):
        with tempfile.TemporaryDirectory() as tmp, fake_api([None]) as (url, calls):
            path = fixture(tmp, classification=False)
            run = Path(tmp) / "run"
            env = {**os.environ, "OPENAI_API_KEY": "fake", "OPENAI_BASE_URL": url, "OPENAI_MODEL": "organizer-test"}
            result = self.cli(path, run, ["--max-trials", "2"], env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((run / "report.json").read_text())
            self.assertEqual(report["status"], "degraded")
            self.assertEqual(len(calls), 1)
            submission = pd.read_csv(Path(tmp) / "submission.csv")
            self.assertTrue(np.isfinite(submission.answer).all())
            model = joblib.load(run / "final" / "model.joblib")
            test = pd.read_csv(Path(tmp) / "test.csv")
            np.testing.assert_allclose(model.predict(test[model.context["features"]]), submission.answer)

    def test_malformed_llm_reply_gets_format_feedback(self):
        valid = {"action": "experiment", "family": "extra_trees", "params": {"n_estimators": 20},
                 "hypothesis": "Проверка исправленного ответа"}
        with tempfile.TemporaryDirectory() as tmp, fake_api(["invalid protocol", valid]) as (url, calls):
            path = fixture(tmp)
            run = Path(tmp) / "run"
            env = {**os.environ, "OPENAI_API_KEY": "fake", "OPENAI_BASE_URL": url, "OPENAI_MODEL": "organizer-test"}
            result = self.cli(path, run, ["--max-trials", "7"], env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((run / "report.json").read_text())
            self.assertEqual(report["status"], "completed")
            self.assertGreaterEqual(len(calls), 2)
            self.assertIn("Исправь формат", calls[1]["messages"][1]["content"])

    def test_worker_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = {"bundle": str(root / "absent.joblib"), "threads": 1}
            # A tiny deadline must stop and reap the worker even before it imports ML.
            with self.assertRaises(RuntimeError):
                run_worker(root, request, .001, 24000)
            process = json.loads((root / "process.json").read_text())
            self.assertIn("времени", process["stop_reason"])

    def test_binary_probability_submission_and_saved_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            for metric in ["ROC AUC", "LogLoss"]:
                path.write_text("# Binary\n## Метрика\n" + metric, encoding="utf-8")
                run = Path(tmp) / metric.replace(" ", "")
                result = self.cli(path, run, ["--offline", "--max-trials", "1"])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                report = json.loads((run / "report.json").read_text())
                self.assertEqual(report["final_fit"]["status"], "ok")
                submission = pd.read_csv(Path(tmp) / "submission.csv")
                self.assertTrue(submission.answer.between(0, 1).all())
                model = joblib.load(run / "final" / "model.joblib")
                test = pd.read_csv(Path(tmp) / "test.csv")
                expected = model.predict_proba(test[model.context["features"]])[:, list(model.classes_).index(model.context["positive_class"])]
                np.testing.assert_allclose(submission.answer, expected)

    def test_zip_is_reproducible_and_runs_from_other_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = package(root / "a.zip"), package(root / "b.zip")
            self.assertEqual(hashlib.sha256(first.read_bytes()).digest(), hashlib.sha256(second.read_bytes()).digest())
            extracted = root / "extracted"
            with ZipFile(first) as archive:
                self.assertIn("solution.py", archive.namelist())
                self.assertIn("requirements.txt", archive.namelist())
                self.assertTrue(all('/' not in n for n in archive.namelist()))
                self.assertFalse(any(n.endswith((".csv", ".env", ".joblib")) for n in archive.namelist()))
                extracted.mkdir()
                # Reproduce the platform's selective root-file copy exactly.
                for name in archive.namelist():
                    if '/' not in name and (name.endswith('.py') or name == 'requirements.txt'):
                        (extracted / name).write_bytes(archive.read(name))
            task_root = root / "task"
            task_root.mkdir()
            path = fixture(task_root)
            nested = task_root / 'input' / 'participants'
            nested.mkdir(parents=True)
            for file in task_root.glob('*.csv'):
                file.rename(nested / file.name)
            path.write_text('# Новая задача\n## Метрика\nMacro F1\n' + '\n'.join(f'`input/participants/{name}.csv`' for name in ['train', 'test', 'sample_submission', 'data_dictionary']))
            result = self.cli(path, root / "run", ["--offline", "--max-trials", "1"], entry=extracted / "solution.py")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(len(pd.read_csv(task_root / "submission.csv")), 3)


if __name__ == "__main__":
    unittest.main()
