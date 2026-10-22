"""Platform entry point: python solution.py /path/to/task.md."""
from time import monotonic

STARTED = monotonic()
from ruzik_agent.cli import main

if __name__ == "__main__":
    main(started=STARTED)
