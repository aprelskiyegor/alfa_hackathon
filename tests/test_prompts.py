import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from agent_llm import LLM, LLMError
from agent_researcher import LLMResearcher, SPEC_SYSTEM_PROMPT, SYSTEM_PROMPT, _playbook


def state():
    return {
        "host_findings": [{"id": "fact-1", "text": "validated split"}],
        "task": {"maximize": False, "task_type": "regression", "metric": "rmse"},
        "description": "test task",
        "profile": {"features": {"x": {"dtype": "float", "nunique": 4}}, "target": {"skew": 0}},
        "validation": {"kind": "random", "note": "two folds"},
        "shift": {"auc": 0.5}, "history": [],
        "best": {"id": "best-7", "spec": {}, "diagnostics": {"summary": "diag"}},
        "budget": {"max_experiments": 1}, "errors": [],
    }


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.last_prompt_tokens = 12
        self.last_transport_attempts = 1
        self.last_transport_error = None
        self.messages = []
        self.seeds = []

    def chat(self, messages, schema=None, seed=None):
        self.messages.append(messages)
        self.seeds.append(seed)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.valid = '{"analysis":"ok","experiments":[],"stop":true}'

    def install_hints(self, items):
        module = types.ModuleType("agent_knowledge")
        roles = []
        module.select_hints = lambda current, role: (roles.append(role), items)[1]
        prior = sys.modules.get("agent_knowledge")
        sys.modules["agent_knowledge"] = module
        self.addCleanup(lambda: sys.modules.pop("agent_knowledge", None) if prior is None else sys.modules.__setitem__("agent_knowledge", prior))
        return roles

    def test_only_documented_modes_are_accepted(self):
        for mode in ("clean", "other"):
            with self.assertRaises(ValueError):
                LLMResearcher(FakeLLM([]), lambda _: None, spec_mode=mode)

    def test_explicit_system_has_contract_but_no_strategy_advice(self):
        self.assertIn('"target_encode"', SPEC_SYSTEM_PROMPT)
        self.assertIn("histgb", SPEC_SYSTEM_PROMPT)
        self.assertIn("можешь развивать собственные гипотезы", SPEC_SYSTEM_PROMPT)
        self.assertIn("Число деревьев, потоки и seed задаёт хост", SPEC_SYSTEM_PROMPT)
        self.assertIn("max_experiments", SPEC_SYSTEM_PROMPT)
        self.assertIn("Не используй идентификаторы", SPEC_SYSTEM_PROMPT)
        self.assertIn("gamma разрешён только для LightGBM-регрессии с положительным таргетом", SPEC_SYSTEM_PROMPT)
        self.assertNotIn("Как думать", SPEC_SYSTEM_PROMPT)
        self.assertNotIn("Сильнейший признак", SPEC_SYSTEM_PROMPT)
        self.assertNotIn("Gamma чувствителен", SPEC_SYSTEM_PROMPT)
        self.assertNotIn("тяжёлых хвостов", SPEC_SYSTEM_PROMPT)
        self.assertIn("Как думать", SYSTEM_PROMPT)

    def test_signal_uses_llm_role_and_entire_hint_record_is_sent(self):
        roles = self.install_hints([{"id": "h1", "facts": ["host fact"], "text": "try recipe"}])
        with tempfile.TemporaryDirectory() as tmp:
            llm = FakeLLM([self.valid])
            result = LLMResearcher(llm, lambda _: None, Path(tmp), spec_mode="signal", seed=13).propose(state())
            self.assertEqual(roles, ["llm"])
            self.assertEqual(result["sent_hint_ids"], ["h1"])
            self.assertEqual(llm.seeds, [13])
            content = llm.messages[0][1]["content"]
            self.assertIn("host fact", content)
            self.assertIn("try recipe", content)
            record = json.loads((Path(tmp) / "llm_calls.jsonl").read_text().strip())
            self.assertEqual(record["role"], "llm")
            self.assertEqual(record["variant"], "signal")
            self.assertEqual(record["base_id"], "best-7")
            self.assertEqual(record["selected_hint_ids"], ["h1"])
            self.assertEqual(record["sent_hint_ids"], ["h1"])
            self.assertEqual(record["request"], record["messages"][-1]["content"])

    def test_minimal_does_not_select_hints_and_shared_base_has_facts_and_history(self):
        roles = self.install_hints([{"id": "unused", "facts": ["not sent"], "text": "unused"}])
        s = state()
        s["history"] = [{"id": "old-1", "status": "ok", "score": 12, "spec": {"family": "linear"}}]
        llm = FakeLLM([self.valid])
        result = LLMResearcher(llm, lambda _: None, spec_mode="minimal").propose(s)
        self.assertEqual(roles, [])
        self.assertEqual(result["sent_hint_ids"], [])
        sent = llm.messages[0][1]["content"]
        self.assertIn("validated split", sent)
        self.assertIn("old-1", sent)

    def test_hints_are_dropped_before_base_and_no_partial_hint_is_sent(self):
        roles = self.install_hints([
            {"id": "huge", "facts": ["fact"], "text": "x" * 10000},
            {"id": "small", "facts": ["small fact"], "text": "short"},
        ])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"AGENT_PROMPT_CHARS": "7000"}):
            llm = FakeLLM([self.valid])
            result = LLMResearcher(llm, lambda _: None, Path(tmp), spec_mode="signal").propose(state())
            self.assertEqual(roles, ["llm"])
            record = json.loads((Path(tmp) / "llm_calls.jsonl").read_text().strip())
            self.assertEqual(record["selected_hint_ids"], ["huge", "small"])
            self.assertEqual(record["sent_hint_ids"], ["small"])
            self.assertEqual(result["sent_hint_ids"], ["small"])
            self.assertLessEqual(record["prompt_chars"], 7000)
            self.assertIn("host_findings", record["messages"][1]["content"])
            self.assertNotIn('"id":"huge"', record["messages"][1]["content"])

    def test_overflow_logs_and_raises_without_truncating_system_or_base_json(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"AGENT_PROMPT_CHARS": "1000"}):
            llm = FakeLLM([self.valid])
            with self.assertRaisesRegex(ValueError, "context overflow"):
                LLMResearcher(llm, lambda _: None, Path(tmp), spec_mode="minimal").propose(state())
            self.assertEqual(llm.messages, [])
            record = json.loads((Path(tmp) / "llm_calls.jsonl").read_text().strip())
            self.assertEqual(record["outcome"], "context_overflow")
            self.assertEqual(record["messages"], [])
            self.assertEqual(record["prompt_chars"], 0)
            self.assertEqual(record["prompt_tokens"], 0)
            self.assertEqual(record["transport"]["attempts"], 0)

    def test_repair_refits_same_selected_hints_and_returns_actual_final_sent_ids(self):
        self.install_hints([{"id": "h1", "facts": ["f1"], "text": "hint text"}])
        with tempfile.TemporaryDirectory() as tmp:
            llm = FakeLLM(["bad json", self.valid])
            result = LLMResearcher(llm, lambda _: None, Path(tmp), spec_mode="signal").propose(state())
            records = [json.loads(line) for line in (Path(tmp) / "llm_calls.jsonl").read_text().splitlines()]
            self.assertEqual([r["outcome"] for r in records], ["schema_error", "ok"])
            self.assertEqual(records[0]["request_id"], records[1]["request_id"])
            self.assertEqual(records[0]["selected_hint_ids"], ["h1"])
            self.assertEqual(records[1]["selected_hint_ids"], ["h1"])
            self.assertEqual(records[1]["sent_hint_ids"], ["h1"])
            self.assertIn("bad json", records[1]["messages"][2]["content"])
            self.assertEqual(result["sent_hint_ids"], records[1]["sent_hint_ids"])
            self.assertEqual(result["attempt"], 2)

    def test_mixed_alternates_deterministically_and_calls_hints_only_on_signal(self):
        roles = self.install_hints([{"id": "h", "facts": ["f"], "text": "hint"}])
        llm = FakeLLM([self.valid] * 3)
        researcher = LLMResearcher(llm, lambda _: None, spec_mode="mixed", seed=42)
        variants = [researcher.propose(state())["sent_hint_ids"] for _ in range(3)]
        initial = "signal" if __import__("hashlib").sha256(b"42:llm").digest()[0] % 2 == 0 else "minimal"
        self.assertEqual(["signal" if ids else "minimal" for ids in variants],
                         [initial, "minimal" if initial == "signal" else "signal", initial])
        self.assertEqual(roles, ["llm"] * sum(v == "signal" for v in
                         [initial, "minimal" if initial == "signal" else "signal", initial]))

    def test_legacy_preserves_prompt_and_request_log_with_metadata(self):
        llm = FakeLLM([self.valid])
        with tempfile.TemporaryDirectory() as tmp:
            result = LLMResearcher(llm, lambda _: None, Path(tmp)).propose(state())
            record = json.loads((Path(tmp) / "llm_calls.jsonl").read_text().strip())
        self.assertEqual(set(result), {"analysis", "experiments", "stop", "request_id", "attempt", "sent_hint_ids"})
        self.assertEqual(llm.messages[0][0]["content"], SYSTEM_PROMPT + _playbook("regression"))
        self.assertEqual(record["request"], llm.messages[0][-1]["content"])
        self.assertEqual(record["mode"], "legacy")
        self.assertEqual(record["variant"], "legacy")
        self.assertEqual(record["base_id"], "best-7")
        self.assertEqual(record["sent_hint_ids"], [])

    def test_explicit_ollama_enforces_full_context_budget(self):
        llm = LLM()
        llm.provider, llm.num_ctx = "ollama", 100
        llm.used_tokens, llm.max_total_tokens = 10, 99
        llm.model, llm.base_url, llm.last_transport_attempts = "m", "http://localhost:11434", 0
        with self.assertRaisesRegex(LLMError, "token budget exhausted"):
            llm.chat([{"role": "user", "content": "x"}], seed=5)

    def test_local_budget_decline_logs_no_transmitted_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            llm = FakeLLM([LLMError("LLM token budget exhausted: 99 remaining < Ollama context 100")])
            with self.assertRaisesRegex(LLMError, "token budget exhausted"):
                LLMResearcher(llm, lambda _: None, Path(tmp), spec_mode="minimal").propose(state())
            record = json.loads((Path(tmp) / "llm_calls.jsonl").read_text().strip())
        self.assertEqual(record["outcome"], "budget_exhausted")
        self.assertEqual(record["messages"], [])
        self.assertEqual(record["sent_hint_ids"], [])
        self.assertEqual(record["prompt_chars"], 0)
        self.assertEqual(record["prompt_tokens"], 0)
        self.assertEqual(record["transport"]["attempts"], 0)


if __name__ == "__main__":
    unittest.main()
