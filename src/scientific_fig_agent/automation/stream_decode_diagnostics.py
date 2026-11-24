"""Pure, bounded diagnostics for JSON failures at a streaming receive boundary.

No request is made or replayed, and no prompt, response text, tool argument,
image payload, exception message, frame local, or source-code line is retained.
The JSON document is represented by lengths, a hash and a syntax-only mask.
Call only from the stream-iteration exception boundary, not tool execution.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
from typing import Any


_MAX_FRAMES = 16
_MAX_TRACE_SCAN = 256
_HEAD_CHARS = 256
_WINDOW_BEFORE = 128
_WINDOW_AFTER = 256
_SYNTAX = frozenset('{}[]:,"\\ \t\r\n')
_MESSAGES = {
    "Unterminated string starting at", "Expecting value", "Extra data",
    "Expecting property name enclosed in double quotes", "Expecting ':' delimiter",
    "Expecting ',' delimiter", "Invalid \\escape", "Invalid control character at",
    "Invalid \\uXXXX escape",
}


def _sha_text(text: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    # Bound temporary encoding allocations even for a very large malformed event.
    for offset in range(0, len(text), 4096):
        data = text[offset:offset + 4096].encode("utf-8", "surrogatepass")
        digest.update(data)
        size += len(data)
    return digest.hexdigest(), size


def _nonnegative(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _shape(text: str) -> str:
    # Every letter, digit and non-JSON symbol is masked, including JSON keys.
    # This remains safe for malformed/unclosed strings and escaped/base64 content.
    return "".join(char if char in _SYNTAX else "~" for char in text)


def _traceback(exc: json.JSONDecodeError) -> dict[str, Any]:
    frames: deque[dict[str, Any]] = deque(maxlen=_MAX_FRAMES)
    current, count, sdk_frame = exc.__traceback__, 0, False
    while current is not None and count < _MAX_TRACE_SCAN:
        frame, line = current.tb_frame, current.tb_lineno
        code = frame.f_code
        module = frame.f_globals.get("__name__")
        filename = code.co_filename.replace("\\", "/")
        if module == "openai._streaming" and filename.endswith("openai/_streaming.py"):
            label = "openai/_streaming.py"
            sdk_frame = sdk_frame or code.co_name == "json"
        elif module == "json.decoder" and filename.endswith("json/decoder.py"):
            label = "json/decoder.py"
        elif module == "json" and filename.endswith("json/__init__.py"):
            label = "json/__init__.py"
        elif filename.endswith("automation/sol_figure_agent_v3.py"):
            label = "automation/sol_figure_agent_v3.py"
        elif filename.endswith("automation/stream_decode_diagnostics.py"):
            label = "automation/stream_decode_diagnostics.py"
        else:
            label = "<other>"
        # Unknown file/function names can be dynamically supplied; hash them.
        known_function = code.co_name in {
            "json", "loads", "decode", "raw_decode", "__stream__", "__iter__",
            "__next__", "_request", "stream_decode_error_evidence",
        }
        frames.append({
            "file": label, "line": line,
            "function": code.co_name if label != "<other>" and known_function else "<other>",
            "filename_sha256": _sha_text(code.co_filename)[0],
            "function_sha256": _sha_text(code.co_name)[0],
        })
        count += 1
        current = current.tb_next
    return {"frames": list(frames), "frames_observed": count,
            "truncated": count > _MAX_FRAMES or current is not None,
            "sdk_sse_json_frame_observed": sdk_frame,
            "locals_and_source_omitted": True}


def _response_metadata(response: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"status_code": None, "content_type": None,
                              "request_id_hashes": {}, "raw_headers_omitted": True}
    if response is None:
        return result
    try:
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599:
            result["status_code"] = status
        headers = getattr(response, "headers", {})
        value = headers.get("content-type")
        if isinstance(value, str):
            mime = value.split(";", 1)[0].strip().lower()
            result["content_type"] = mime if mime in {
                "text/event-stream", "application/json", "text/plain", "text/html",
            } else "<other>"
        # Arbitrary header values may echo sensitive material. Correlate by hash.
        for name in ("x-request-id", "request-id"):
            value = headers.get(name)
            if isinstance(value, str):
                digest, size = _sha_text(value)
                result["request_id_hashes"][name] = {
                    "characters": len(value), "utf8_bytes": size, "sha256": digest}
    except Exception:
        # Diagnostic inspection must not replace the original decode failure.
        result["metadata_unavailable"] = True
    return result


def stream_decode_error_evidence(
    exc: Exception, *, operation: str, stream_created: bool, chunks: int,
    received_content_characters: int, received_tool_argument_characters: int,
    stream_ended: bool = False, response: Any = None,
) -> dict[str, Any] | None:
    """Classify only a JSON decode error raised while receiving a created stream.

    The caller supplies the actual receive-boundary state. A known SDK parser
    frame confirms SDK SSE decoding; otherwise the exact parser stays unknown.
    Neither error text nor document shape can attribute fault to a provider.
    Returned data is safe to persist as local diagnostics, never model history.
    """
    if not isinstance(exc, json.JSONDecodeError) or operation != "iterate" or stream_created is not True:
        return None
    doc = exc.doc
    digest, size = _sha_text(doc)
    position = _nonnegative(exc.pos)
    anchor = min(position if position is not None else 0, len(doc))
    left, right = max(0, anchor - _WINDOW_BEFORE), min(len(doc), anchor + _WINDOW_AFTER)
    trace = _traceback(exc)
    return {
        "schema": "scifig-stream-decode-diagnostics/v1",
        "module": "json.decoder", "type": "JSONDecodeError",
        "cause_chain": [{"module": "json.decoder", "type": "JSONDecodeError"}],
        "kind": "stream_decode_error", "failure_class": "stream_decode_error",
        "localization": "sdk_sse_json_decode" if trace["sdk_sse_json_frame_observed"]
                        else "stream_iteration_json_decode_unlocalized",
        "provider_cause": "undetermined",
        "message": exc.msg if exc.msg in _MESSAGES else "<decoder message omitted>",
        "position": position, "line": _nonnegative(exc.lineno), "column": _nonnegative(exc.colno),
        "document": {
            "characters": len(doc), "utf8_bytes": size, "sha256": digest,
            "encoding_for_hash": "utf-8/surrogatepass", "raw_saved": False,
            "head_shape": _shape(doc[:_HEAD_CHARS]),
            "error_window": {"start": left, "end": right, "shape": _shape(doc[left:right])},
            "shape_note": "Only JSON punctuation/whitespace retained; all other characters masked with ~, including keys and values.",
        },
        "traceback": trace,
        "transport": {"operation": "iterate", "stream_created": True,
                      "chunks": _nonnegative(chunks), "stream_ended": stream_ended is True,
                      "received_content_characters": _nonnegative(received_content_characters),
                      "received_tool_argument_characters": _nonnegative(received_tool_argument_characters)},
        "response": _response_metadata(response),
        "automatic_retry_eligible": False, "replay_performed": False,
        "fragments_executable": False, "assistant_turn_committed": False,
    }
