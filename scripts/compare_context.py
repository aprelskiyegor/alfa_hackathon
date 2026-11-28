"""Сравнение прежней и новой сборки контекста LLM на одном сохранённом состоянии.

    python scripts/compare_context.py <agent_runs/.../llm_state_last.json>

Состояние сохраняет LLMResearcher перед каждым вызовом (agent_runs/<время>/llm_state_last.json).
Печатает для прежней сборки (AGENT_CONTEXT=legacy) и для ролей data/model: размер запроса (system + user),
оценку токенов, ID включённых опытов, сокращённые блоки и опыты, которых не было в прежней сборке, с причиной.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_context import build_context  # noqa: E402
from agent_researcher import SYSTEM_PROMPT, LLMResearcher, _playbook  # noqa: E402


def main(path: str) -> None:
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    system = SYSTEM_PROMPT + _playbook(state["task"].get("task_type"))
    legacy_text = LLMResearcher(None, lambda m: None)._legacy_content(state)
    legacy_ids = [h.get("id") for h in json.loads(legacy_text).get("history", [])]
    print(f"опытов в журнале: {len(state.get('history') or [])}")
    print(f"legacy: {len(system) + len(legacy_text)} симв.; опыты {legacy_ids}")
    for role in ("data", "model"):
        text, diag = build_context(state, role, system)
        ids = [e["id"] for e in diag["included_experiments"]]
        print(f"{role}: {diag['total_chars']} симв. (~{diag['estimated_tokens']} токенов, лимит {diag['limit_chars']}); "
              f"опыты {ids}; сокращено {diag['trimmed_blocks'] or 'ничего'}")
        for e in diag["included_experiments"]:
            if e["id"] not in legacy_ids:
                print(f"    + {e['id']}: {e['why']}")


if __name__ == "__main__":
    main(sys.argv[1])
