"""Complete native-tool response validation, evidence and bounded correction.

This module never dispatches a model request or executes a tool. A complete
response can be corrected on the next ordinary controller turn; a partial
stream is never eligible for this path.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any


MAX_CONSECUTIVE_PROTOCOL_ERRORS = 3


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-JSON numeric constant: {value}")


def _finite_json(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("tool arguments contain a non-finite number")
    if isinstance(value, dict):
        for item in value.values():
            _finite_json(item)
    elif isinstance(value, list):
        for item in value:
            _finite_json(item)


def inspect_complete_tool_calls(calls: dict[int, dict[str, str]], tools: list[dict]) -> tuple[dict[int, str], list[dict]]:
    """Return safe argument normalization and errors, without inventing values.

    Empty arguments mean ``{}`` only for a declared parameterless tool. JSON
    schemas and scientific/domain constraints remain enforced by real tools.
    The whole response batch is withheld if any call has a protocol error.
    """
    definitions = {item["function"]["name"]: item["function"] for item in tools}
    normalized: dict[int, str] = {}
    errors = []
    seen_ids: set[str] = set()
    for index, call in sorted(calls.items()):
        name, arguments = call.get("name", ""), call.get("arguments", "")
        ident = call.get("id", "")
        issue = None
        if ident and ident in seen_ids:
            issue = ("duplicate_tool_call_id", "Each tool call must have a distinct id.")
        if ident:
            seen_ids.add(ident)
        if not issue and name not in definitions:
            issue = ("tool_unavailable", "Choose exactly one of the advertised tool names for the current phase.")
        schema = definitions.get(name, {}).get("parameters") or {}
        effective = arguments
        if not issue and not arguments.strip():
            if not schema.get("properties") and not schema.get("required"):
                effective = "{}"
            else:
                issue = ("empty_tool_arguments", "This tool has parameters; supply one complete JSON object with its required fields.")
        if not issue:
            try:
                value = json.loads(effective, parse_constant=_reject_constant)
                if not isinstance(value, dict):
                    raise ValueError("tool arguments must be a JSON object")
                _finite_json(value)
            except (ValueError, TypeError) as exc:
                issue = ("invalid_tool_json", str(exc))
        normalized[index] = effective
        if issue:
            errors.append({"index": index, "code": issue[0], "detail": issue[1]})
    return normalized, errors


def redact(value: Any) -> Any:
    """Keep response evidence, except credentials or local gateway nonces."""
    secrets = [text for key, text in os.environ.items()
               if text and len(text) >= 6 and any(part in key.upper() for part in
                   ("API_KEY", "AUTH_TOKEN", "ACCESS_TOKEN", "SECRET", "NONCE", "PASSWORD"))]
    sensitive_key = re.compile(r"(?i)(api.?key|authorization|access.?token|auth.?token|secret|nonce|password)")

    def clean(item):
        if isinstance(item, dict):
            return {str(k): "[redacted]" if sensitive_key.search(str(k)) else clean(v) for k, v in item.items()}
        if isinstance(item, list):
            return [clean(v) for v in item]
        if isinstance(item, str):
            for secret in sorted(secrets, key=len, reverse=True):
                item = item.replace(secret, "[redacted]")
            item = re.sub(r"(?i)Bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [redacted]", item)
            item = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[redacted]", item)
            # Raw arguments/content are strings, so redact quoted secret fields
            # as well as their dictionary representation.
            item = re.sub(r'(?i)("(?:api.?key|authorization|access.?token|auth.?token|secret|nonce|password)"\s*:\s*")[^"\n]*(")', r'\1[redacted]\2', item)
        return item

    return clean(value)


def _write_json(path: Path, value: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8", "surrogatepass")
    descriptor, temporary = tempfile.mkstemp(prefix=".tool-response-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(encoded).hexdigest(), "bytes": len(encoded)}


def persist_complete_response(run_dir: Path, *, request_id: str | None, request_sha256: str | None,
                              phase: str, content: str, calls: dict[int, dict[str, str]],
                              allowed_names: list[str], finish_reason: str | None, usage: dict,
                              protocol_errors: list[dict], refusal: bool = False) -> dict:
    document = redact({"schema": "scifig-controller-complete-response/v1", "request_id": request_id,
        "request_sha256": request_sha256, "phase": phase, "content": content,
        "tool_calls": [{"index": index, **call} for index, call in sorted(calls.items())],
        "allowed_tool_names": sorted(allowed_names), "finish_reason": finish_reason,
        "usage": usage, "protocol_errors": protocol_errors, "refusal_observed": refusal,
        "stream_ended": True, "tools_executed": False,
        "scope": "SDK-visible content and raw native-tool name/arguments, with credentials redacted; no private reasoning"})
    identity = request_id or hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
    filename = hashlib.sha256(identity.encode()).hexdigest() + ".json"
    return _write_json(run_dir / "controller_responses" / filename, document)


def correction_feedback(run_dir: Path, *, phase: str, errors: list[dict],
                        allowed_names: list[str], evidence: dict | None) -> dict:
    """Durably bound correction to three consecutive rejected batches per phase."""
    path = run_dir / "controller_tool_protocol_state.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    if not errors:
        if state.get("consecutive_errors"):
            _write_json(path, {"schema": "scifig-controller-tool-protocol-state/v1", "phase": phase,
                               "consecutive_errors": 0, "max_consecutive_errors": MAX_CONSECUTIVE_PROTOCOL_ERRORS})
        return {"rejected": False}
    count = (int(state.get("consecutive_errors", 0)) if state.get("phase") == phase else 0) + 1
    result = {"schema": "scifig-controller-tool-protocol-feedback/v1", "ok": False,
        "rejected": True, "phase": phase, "error": "complete_tool_response_rejected",
        "errors": redact(errors), "allowed_tool_names": sorted(allowed_names),
        "consecutive_errors": count, "max_consecutive_errors": MAX_CONSECUTIVE_PROTOCOL_ERRORS,
        "exhausted": count >= MAX_CONSECUTIVE_PROTOCOL_ERRORS, "tools_executed": False,
        "instruction": "No tool in the rejected batch was executed. Correct the named protocol errors and call an advertised tool using one complete JSON object. Do not restart the task or repeat an unchanged rejected call.",
        "response_evidence": evidence}
    _write_json(path, {"schema": "scifig-controller-tool-protocol-state/v1", "phase": phase,
        "consecutive_errors": count, "max_consecutive_errors": MAX_CONSECUTIVE_PROTOCOL_ERRORS,
        "last_feedback": result})
    return result
