"""Observe a configured gateway ledger without guessing physical call counts."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path


class PhysicalCallObservationError(ValueError):
    """An explicitly configured physical-call ledger cannot be trusted."""


def physical_call_observation(
    run_dir: Path, environ: Mapping | None = None,
) -> dict | None:
    """Count unique physical sends, including failed and in-flight requests.

    An unconfigured legacy run has no observation. A configured but unavailable
    or invalid ledger is an error, never evidence of zero physical requests.
    """
    environment = os.environ if environ is None else environ
    path_key = "SCIFIG_PHYSICAL_LEDGER_PATH"
    job_key = "SCIFIG_PHYSICAL_LEDGER_JOB_ID"
    if path_key not in environment and job_key not in environment:
        return None
    if path_key not in environment or job_key not in environment:
        raise PhysicalCallObservationError("Physical ledger configuration is incomplete")

    raw_path, job_id = environment[path_key], environment[job_key]
    if (not isinstance(raw_path, str) or not raw_path
            or not isinstance(job_id, str) or not job_id
            or job_id != Path(run_dir).name):
        raise PhysicalCallObservationError("Physical ledger configuration binding is invalid")
    path = Path(raw_path)
    if not path.is_absolute() or path.name != job_id + ".json":
        raise PhysicalCallObservationError("Physical ledger path binding is invalid")
    try:
        ledger = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError, RecursionError):
        raise PhysicalCallObservationError("Physical ledger is unavailable or unreadable") from None
    if (not isinstance(ledger, dict)
            or ledger.get("schema") != "scientific_figure_model_usage/v1"
            or ledger.get("job_id") != job_id
            or not isinstance(ledger.get("calls"), list)):
        raise PhysicalCallObservationError("Physical ledger structure or job binding is invalid")

    request_ids = set()
    for row in ledger["calls"]:
        if not isinstance(row, dict):
            raise PhysicalCallObservationError("Physical ledger call record is invalid")
        request_id = row.get("request_id")
        status = row.get("status")
        if (row.get("job_id") != job_id
                or not isinstance(request_id, str) or not request_id.strip()
                or not isinstance(status, str)
                or status not in {"started", "completed", "failed", "rejected"}):
            raise PhysicalCallObservationError("Physical ledger call binding or state is invalid")
        request_ids.add(request_id)
    return {"count": len(request_ids), "basis": "gateway_physical_requests", "job_id": job_id}
