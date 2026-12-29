"""Append-only JSONL metrics logger."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class JSONLLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        entry = {"timestamp": time.time(), **record}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
