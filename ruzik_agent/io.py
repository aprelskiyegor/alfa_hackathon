"""Atomic artifacts and readable, structured research events."""
import json
import os
import time
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                              allow_nan=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


class Journal:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def event(self, kind, message, **details):
        event = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "kind": kind, "message": message, **details}
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        line = f"[{event['time']}] {kind}: {message}"
        print(line, flush=True)
        with (self.root / "agent.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
