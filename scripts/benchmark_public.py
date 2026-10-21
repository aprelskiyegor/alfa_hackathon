"""Run both local public tasks without spending LLM budget."""
import argparse
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-budget", type=int, default=900)
    parser.add_argument("--max-trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tasks = sorted(root.glob("*/*/task.md"))
    if len(tasks) != 2:
        raise SystemExit("Ожидалось две публичных задачи в каталогах проекта")
    for i, task in enumerate(tasks):
        run = root / "runs" / f"public-{stamp}" / str(i+1)
        subprocess.run([sys.executable, str(root / "solution.py"), str(task), "--offline",
                        "--run-dir", str(run), "--output", str(run / "submission.csv"),
                        "--time-budget", str(args.time_budget), "--max-trials", str(args.max_trials),
                        "--seed", str(args.seed)], check=True)


if __name__ == "__main__":
    main()
