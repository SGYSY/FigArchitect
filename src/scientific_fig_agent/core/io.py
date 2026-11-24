from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def utc_run_id() -> str:
    # Microseconds keep concurrent suite workers from claiming the same run directory.
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
