import argparse
import os
from pathlib import Path

from .data import METRICS


def parser():
    p = argparse.ArgumentParser(description="Ruzik Research: автономный агент для табличных ML-задач")
    p.add_argument("task", nargs="?", default="task.md")
    p.add_argument("--offline", action="store_true", help="Локальная проверка без LLM; не является AutoResearch")
    p.add_argument("--run-dir")
    p.add_argument("--output", help="По умолчанию submission.csv рядом с task.md")
    p.add_argument("--time-budget", type=int, default=10800)
    p.add_argument("--trial-timeout", type=int, default=600)
    p.add_argument("--max-trials", type=int, default=1000)
    p.add_argument("--initial-trials", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--memory-mb", type=int, default=24000)
    p.add_argument("--budget-mode", choices=["development", "platform"], default="platform")
    p.add_argument("--max-tokens", type=int, default=None, help="0 = без токенового лимита; development по умолчанию 100000")
    p.add_argument("--folds", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--ensemble", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--artifact-mb", type=int, default=4096)
    p.add_argument("--prune-margin", type=float, default=.2, help="Ранний отсев HPO: допустимое относительное ухудшение первого фолда; 0 выключает")
    p.add_argument("--llm-timeout", type=int, default=90)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target")
    p.add_argument("--metric", choices=sorted(METRICS))
    p.add_argument("--positive-class", help="Метка положительного класса для binary F1/ROC AUC/LogLoss")
    p.add_argument("--selection-score", choices=['fold_mean', 'pooled', 'primary'], default='fold_mean')
    p.add_argument("--task-type", choices=["classification", "regression"])
    p.add_argument("--split", choices=["auto", "random"], default="auto")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--group-column")
    group.add_argument("--time-column")
    return p


def main(started=None):
    p = parser()
    c = p.parse_args()
    c.process_started = started
    if c.max_tokens is None:
        c.max_tokens = 100000 if c.budget_mode == "development" else 0
    if not 10 <= c.time_budget <= 10800:
        p.error("--time-budget должен быть 10..10800 секунд")
    if not 1 <= c.threads <= 8 or not 256 <= c.memory_mb <= 28000:
        p.error("Допустимо 1..8 потоков и 256..28000 MB на worker")
    if min(c.trial_timeout, c.max_trials, c.llm_timeout, c.artifact_mb) <= 0 or c.max_tokens < 0:
        p.error("Лимиты должны быть положительными")
    if not 0 <= c.prune_margin <= 1:
        p.error("--prune-margin должен быть 0..1")
    from dotenv import load_dotenv
    # Only project-local .env, with already exported values taking precedence.
    if c.budget_mode == "development":
        load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[name] = str(c.threads)
    from .runtime import run
    try:
        run(c)
    except (ValueError, FileNotFoundError) as error:
        p.exit(2, f"Ошибка задания/конфигурации: {error}\n")
