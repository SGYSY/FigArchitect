"""Durable, deliberately non-billing image-attempt receipts for policy runs.

An outer image attempt can contain multiple provider/protocol calls. These
receipts preserve observed metadata, not a guessed request count or dollar bill.
No prompt, provider URL, raw error message, image bytes or credentials are saved.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from datetime import datetime, timezone
import uuid


class ImageReceiptPersistenceError(OSError):
    """Never treat a receipt-write failure as permission to regenerate an image."""


_COUNTS = {
    "input_tokens", "output_tokens", "total_tokens", "prompt_tokens", "completion_tokens",
    "reasoning_tokens", "cached_tokens", "image_tokens", "text_tokens", "audio_tokens",
    "video_tokens", "token_count", "tokenCount", "promptTokenCount",
    "candidatesTokenCount", "totalTokenCount", "cachedContentTokenCount", "thoughtsTokenCount",
    "prompt_token_count", "candidates_token_count", "total_token_count",
    "cached_content_token_count", "thoughts_token_count", "cost", "total_cost",
}
_DETAILS = {
    "input_tokens_details", "output_tokens_details", "prompt_tokens_details", "completion_tokens_details",
    "promptTokensDetails", "candidatesTokensDetails", "cacheTokensDetails",
    "prompt_tokens_details", "candidates_tokens_details", "cache_tokens_details",
}


def _usage(value, depth=0):
    if not isinstance(value, dict) or depth > 4:
        return {}
    output = {}
    for key, item in value.items():
        if key in _COUNTS and isinstance(item, (int, float)) and not isinstance(item, bool):
            if math.isfinite(item) and item >= 0:
                output[key] = item
        elif key == "modality" and item in ("TEXT", "IMAGE", "AUDIO", "VIDEO"):
            output[key] = item
        elif key in _DETAILS:
            if isinstance(item, dict):
                cleaned = _usage(item, depth + 1)
            elif isinstance(item, list):
                cleaned = [entry for child in item[:32] if (entry := _usage(child, depth + 1))]
            else:
                cleaned = None
            if cleaned:
                output[key] = cleaned
    return output


def _label(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}", value):
        return None
    if value.lower().startswith(("sk-", "sk_", "hf_", "bearer")):
        return None
    for name in ("SCIFIG_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        secret = os.environ.get(name)
        if secret and secret in value:
            return None
    return value


def _response(value):
    value = value if isinstance(value, dict) else {}
    usage = _usage(value.get("usage"))
    input_fields = ("input_tokens", "prompt_tokens", "promptTokenCount", "prompt_token_count")
    output_fields = ("output_tokens", "completion_tokens", "candidatesTokenCount", "candidates_token_count")
    known = any(key in usage for key in input_fields) and any(key in usage for key in output_fields)
    return {"usage": usage or None, "usage_reported": bool(usage), "usage_known": known,
            "provider_request_id": _label(value.get("provider_request_id")),
            "provider_response_id": _label(value.get("provider_response_id"))}


def _atomic(path, value):
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".receipt-", suffix=".tmp",
                                         encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except (OSError, TypeError, ValueError) as exc:
        raise ImageReceiptPersistenceError("Could not durably save an image-attempt receipt") from exc
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _now():
    return datetime.now(timezone.utc).isoformat()


class ImageAttemptReceipt:
    def __init__(self, directory: Path, *, model, destination: Path, size, attempt, retry_limit):
        self.identifier = uuid.uuid4().hex
        self.path = directory / ("attempt-" + self.identifier + ".json")
        self.finished = False
        self.record = {
            "schema": "scifig-image-attempt-receipt/v1", "attempt_id": self.identifier,
            "status": "started", "started_at": _now(), "finished_at": None,
            "model": _label(model), "size": _label(size), "outer_attempt": attempt,
            "retry_limit": retry_limit, "usage": None, "usage_reported": False, "usage_known": False,
            "provider_request_id": None, "provider_response_id": None, "response_receipts": [],
            "destination_sha256": hashlib.sha256(str(destination.resolve()).encode()).hexdigest(),
            "artifact_sha256": None, "artifact_bytes": None, "billing_complete": False,
            "provider_dispatch_count": None,
            "accounting_note": "One outer generation attempt may contain protocol fallbacks; request count and unreported charges are unknown.",
        }
        if self.path.exists():
            raise ImageReceiptPersistenceError("Image receipt identity already exists")
        _atomic(self.path, self.record)

    def finish(self, status, *, metadata, artifact=None, error=None):
        try:
            self._finish(status, metadata=metadata, artifact=artifact, error=error)
        except ImageReceiptPersistenceError:
            raise
        except Exception as exc:
            # Optional provider metadata must never turn bookkeeping failure
            # into a billed image retry in the caller's generic error handler.
            raise ImageReceiptPersistenceError("Cannot finalize image-attempt receipt") from exc

    def _finish(self, status, *, metadata, artifact=None, error=None):
        if self.finished or status not in {"completed", "failed"}:
            raise ImageReceiptPersistenceError("Cannot overwrite a terminal image receipt")
        metadata = metadata if isinstance(metadata, dict) else {}
        final = {**self.record, **_response(metadata), "status": status, "finished_at": _now(),
                 "method": _label(metadata.get("method"))}
        responses = metadata.get("response_receipts")
        if isinstance(responses, list):
            final["response_receipts"] = [_response(value) for value in responses[:64]]
            final["response_receipts_truncated"] = len(responses) > 64
        if error is not None:
            final["error_type"] = _label(type(error).__name__)
            code = getattr(error, "status_code", None)
            final["http_status"] = code if isinstance(code, int) and not isinstance(code, bool) else None
        if artifact is not None:
            path = Path(artifact)
            try:
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                final["artifact_sha256"] = digest.hexdigest()
                final["artifact_bytes"] = path.stat().st_size
            except OSError as exc:
                raise ImageReceiptPersistenceError("Cannot verify completed image receipt artifact") from exc
        _atomic(self.path, final)
        self.record = final
        self.finished = True


def start_image_attempt(destination, *, model, size, attempt, retry_limit):
    from scientific_fig_agent.automation.evolution_runtime import active_policy
    if not active_policy():
        return None
    destination = Path(destination)
    root = os.environ.get("SCIFIG_HARNESS_RUN_DIR")
    directory = (Path(root).resolve() if root else destination.parent.resolve()) / "image_receipts"
    return ImageAttemptReceipt(directory, model=model, destination=destination, size=size,
                               attempt=attempt, retry_limit=retry_limit)
