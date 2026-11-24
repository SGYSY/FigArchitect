from __future__ import annotations

import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


class CapabilityMemory:
    """Concurrency-safe promotion ledger for learned visual operators.

    A controller proposal is not reusable evidence. It becomes provisional
    after successful local composition and verified only when that exact
    revision passes the independent final acceptance gate.
    """

    def __init__(self, registry_path: Path, use_path: Path) -> None:
        self.registry_path = registry_path
        self.use_path = use_path

    @staticmethod
    def _read_list(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    @staticmethod
    def _atomic_write(path: Path, values: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _mutate(self, fn: Callable[[list[dict[str, Any]]], Any]) -> Any:
        lock_path = self.registry_path.with_suffix(self.registry_path.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            registry = self._read_list(self.registry_path)
            result = fn(registry)
            self._atomic_write(self.registry_path, registry)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            return result

    def ensure_candidate(self, record: dict[str, Any]) -> dict[str, Any]:
        capability_id = str(record["id"])

        def ensure(registry: list[dict[str, Any]]) -> dict[str, Any]:
            item = next((value for value in registry if str(value.get("id")) == capability_id), None)
            if item is None:
                item = dict(record)
                registry.append(item)
            item.setdefault("memory_status", "candidate")
            item.setdefault("validated_uses", 0)
            return dict(item)

        return self._mutate(ensure)

    def mark_provisional(
        self,
        capability_id: str,
        *,
        run_dir: Path,
        revision: int,
        operators: list[str],
    ) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()

        def mutate(registry: list[dict[str, Any]]) -> None:
            for item in registry:
                if str(item.get("id")) != capability_id:
                    continue
                item["memory_status"] = "provisional"
                item["operators"] = sorted(set(item.get("operators") or []) | set(operators))
                item["pending_validation"] = {"run_dir": str(run_dir), "revision": revision}
                item["last_used_at"] = timestamp

        self._mutate(mutate)
        uses = self._read_list(self.use_path)
        uses.append({
            "capability_id": capability_id,
            "revision": revision,
            "status": "provisional",
            "time": timestamp,
        })
        self._atomic_write(self.use_path, uses)

    def promote_accepted(self, *, run_dir: Path, revision: int) -> list[str]:
        uses = self._read_list(self.use_path)
        accepted_ids = {
            str(item.get("capability_id"))
            for item in uses
            if item.get("status") == "provisional" and int(item.get("revision") or -1) == revision
        }
        if not accepted_ids:
            return []
        timestamp = datetime.now(timezone.utc).isoformat()
        promoted: list[str] = []

        def mutate(registry: list[dict[str, Any]]) -> None:
            for item in registry:
                capability_id = str(item.get("id"))
                pending = item.get("pending_validation") or {}
                if (
                    capability_id not in accepted_ids
                    or pending.get("run_dir") != str(run_dir)
                    or int(pending.get("revision") or -1) != revision
                ):
                    continue
                item["memory_status"] = "verified"
                # V5's successful local compose already increments this legacy
                # counter. Track final-gate evidence separately to avoid a
                # double count when V6 promotes the capability.
                item["validated_uses"] = max(1, int(item.get("validated_uses") or 0))
                item["accepted_uses"] = int(item.get("accepted_uses") or 0) + 1
                item["last_validated_at"] = timestamp
                item["last_validated_run"] = str(run_dir)
                item.pop("pending_validation", None)
                promoted.append(capability_id)

        self._mutate(mutate)
        promoted_set = set(promoted)
        for item in uses:
            if str(item.get("capability_id")) in promoted_set and int(item.get("revision") or -1) == revision:
                item["status"] = "verified"
                item["accepted_at"] = timestamp
        self._atomic_write(self.use_path, uses)
        return sorted(promoted)
