"""Explicit completion-paced output capacity; no model or thinking changes.

The model context size is not a per-request answer allowance. This opt-in
profile replaces our smaller application caps only for the documented model.
Third-party gateway compatibility remains a separate, unverified boundary.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path


PROFILE = "completion_wait_v1"
MODEL = "qwen3.8-flash"
MAX_OUTPUT_TOKENS = 131072
DOCUMENT = "https://help.aliyun.com/zh/model-studio/qwen3-8-flash"


def apply_completion_capacity(request: dict, *, phase: str | None = None) -> dict | None:
    """Mutate wire output capacity only in the explicitly selected new profile.

    An advertised maximum permits a longer complete answer; it does not ask
    the model to fill the allowance, change its reasoning, recover a severed
    connection, or make a length-terminated answer safe to execute.
    """
    if os.environ.get("SCIFIG_WAIT_POLICY", "strict") != PROFILE or request.get("model") != MODEL:
        return None
    previous = {key: request[key] for key in ("max_tokens", "max_completion_tokens") if key in request}
    if len(previous) > 1:
        raise ValueError("Conflicting output-token fields before paid dispatch")
    for value in previous.values():
        if not isinstance(value, int) or isinstance(value, bool) or not 0 < value <= MAX_OUTPUT_TOKENS:
            raise ValueError("Requested output capacity exceeds the documented Qwen model limit")
    if previous == {"max_tokens": MAX_OUTPUT_TOKENS}:
        # Several observers share a request object. Capacity intent is not a
        # physical call, and must not masquerade as a second applied change.
        return None
    record = {"schema": "scifig-completion-capacity/v1", "wait_policy": PROFILE,
              "model": MODEL, "phase": phase, "previous_output_fields": previous,
              "applied_output_field": "max_tokens", "applied_output_tokens": MAX_OUTPUT_TOKENS,
              "official_context_tokens": 1000000, "official_thinking_max_tokens": 262144,
              "reasoning_settings_changed": False, "document": DOCUMENT,
              "document_checked_date": "2026-10-18",
              "gateway_support_live_verified": False, "dispatch_attempted": False}
    # Persist intent before changing/dispatching the request; this is not usage.
    run = os.environ.get("SCIFIG_HARNESS_RUN_DIR")
    if run:
        path = Path(run) / "model_capacity_audit.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            handle.write(json.dumps({**record, "recorded_at": time.time()}, ensure_ascii=False) + "\n")
            handle.flush()
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    request.pop("max_completion_tokens", None)
    request["max_tokens"] = MAX_OUTPUT_TOKENS
    return record
