"""Точка входа платформы: python solution.py path/to/task.md

LLM настраивается как в baseline.py: OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL.
Бюджет финала: 7200 секунд. --time-budget позволяет задать меньший лимит.
"""

from __future__ import annotations

import time

_ENTRY_STARTED = time.monotonic()

import argparse
import json
import os
import math
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FINAL_BUDGET = 7200


def main(argv=None, *, started_at=None) -> int:
    started_at = time.monotonic() if started_at is None else started_at
    parser = argparse.ArgumentParser(description="AutoResearch-агент для табличных задач")
    parser.add_argument("task_path", nargs="?", default="task.md")
    parser.add_argument("--env-file", type=Path, help="Локальный файл переменных окружения")
    parser.add_argument("--time-budget", type=float)
    parser.add_argument("--offline", action="store_true", help="без LLM, только эвристический плейбук")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--folds", type=int, default=int(os.getenv("AGENT_FOLDS", 2)),
                        help="число валидационных фолдов (временных периодов или повторов holdout)")
    args = parser.parse_args(argv)
    if args.env_file is not None:
        from dotenv import load_dotenv

        if not args.env_file.is_file():
            parser.error("Указанный файл окружения не найден")
        load_dotenv(args.env_file, override=False)
    if args.time_budget is None:
        args.time_budget = float(os.getenv("AGENT_TIME_BUDGET", FINAL_BUDGET))
    if not math.isfinite(args.time_budget) or args.time_budget <= 0:
        parser.error("--time-budget должен быть положительным конечным числом")
    budget = min(args.time_budget, FINAL_BUDGET)
    remaining = budget - (time.monotonic() - started_at)
    if remaining <= 0:
        parser.error("Бюджет времени исчерпан до запуска агента")

    # Linux evaluator: SIGALRM завершает процесс даже внутри долгого fit.
    # Последний submission опубликован через os.replace и переживает остановку.
    hard_deadline = __name__ == "__main__" and hasattr(signal, "setitimer")
    if hard_deadline:
        signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        from agent_runner import Agent

        agent = Agent(args.task_path, time_budget=budget, seed=args.seed, n_jobs=args.n_jobs,
                      offline=args.offline, run_dir=args.run_dir, n_folds=args.folds, started_at=started_at)
        report = agent.run()
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 0
    finally:
        if hard_deadline:
            signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    raise SystemExit(main(started_at=_ENTRY_STARTED))
