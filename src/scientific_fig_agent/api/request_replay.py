"""Pure policy for explicitly authorized, bounded *whole request* replays.

The caller discards a failed response. These helpers never concatenate streams,
execute tools, send requests, or infer that an interrupted call was unbilled.
The default profile is strict and does not permit uncertain-execution replays.
"""
from __future__ import annotations

import os
import re
import uuid
import errno
from urllib.parse import urlsplit


PROFILE = "bounded_replay_v1"
V2_PROFILE = "bounded_replay_v2"
REPLAY_PROFILES = frozenset({PROFILE, V2_PROFILE})
HEADER_GROUP = "X-Scifig-Retry-Group"
HEADER_ATTEMPT = "X-Scifig-Retry-Attempt"
HEADER_ROUTE = "X-Scifig-Retry-Route"
HEADER_KIND = "X-Scifig-Retry-Kind"
HEADER_CAUSE = "X-Scifig-Retry-Cause"
INTERNAL_HEADERS = frozenset(name.lower() for name in (
    HEADER_GROUP, HEADER_ATTEMPT, HEADER_ROUTE, HEADER_KIND, HEADER_CAUSE))
_REQUIRED_HEADERS = INTERNAL_HEADERS - {HEADER_CAUSE.lower()}
_GROUP = re.compile(r"[a-f0-9]{32}\Z")
_ROUTES = {"language": ("primary", "alternate"),
           "image": ("primary", "same", "alternate")}


def bounded_replay_enabled(base_url=None, environ=None):
    """Validate explicit opt-in; never enable replay against a remote origin."""
    env = os.environ if environ is None else environ
    value = env.get("SCIFIG_REQUEST_RETRY", "")
    if value not in REPLAY_PROFILES:
        if value not in {"", "strict", "strict_v1"}:
            raise ValueError("Unknown request retry profile")
        return False
    if env.get("SCIFIG_RETRY_OWNER") != "gateway":
        raise ValueError("Bounded request replay requires gateway retry ownership")
    target = base_url or env.get("OPENAI_BASE_URL") or env.get("SCIFIG_API_BASE_URL")
    if not target:
        raise ValueError("Bounded request replay requires a configured loopback gateway URL")
    parsed = urlsplit(str(target))
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Bounded request replay requires an authenticated loopback gateway")
    return True


def active_replay_profile(environ=None):
    """Return the explicit version, so receipts never mislabel a v2 run v1."""
    env = os.environ if environ is None else environ
    value = env.get("SCIFIG_REQUEST_RETRY", "")
    return value if value in REPLAY_PROFILES else None


def retryable_image_error(error, *, profile=None):
    """v2 also retries *unknown* image rejections, never safety/schema errors.

    The gateway exposes a classified category without disclosing request text.
    An unexplained HTTP 400 cannot prove a bad local argument. It may exhaust
    the same three primary sends and the one declared model fallback; it does
    not gain any extra sends. Definite argument errors need a local repair.
    """
    if retryable_request_error(error):
        return True
    if (profile or active_replay_profile()) != V2_PROFILE:
        return False
    if (getattr(error, "_scifig_dispatch_attempted", None) is False
            or getattr(error, "_scifig_image_no_retry", False)):
        return False
    status = getattr(error, "status_code", None)
    body = getattr(error, "body", None)
    data = body.get("error", body) if isinstance(body, dict) else None
    # Unknown classification is explicit. Do not interpret arbitrary free text
    # containing HTTP 400 as an authorization to replay or evade a refusal.
    category = data.get("code") if isinstance(data, dict) else None
    return status in {400, 404, 405, 422} and category == "request_rejected"


def new_retry_group():
    return uuid.uuid4().hex


def retry_headers(group, attempt, kind="language", *, cause=None):
    """Give one canonical route for each attempt; attempts are one-based."""
    if not isinstance(group, str) or not _GROUP.fullmatch(group):
        raise ValueError("Invalid request retry group")
    routes = _ROUTES.get(kind)
    if (routes is None or not isinstance(attempt, int) or isinstance(attempt, bool)
            or not 1 <= attempt <= len(routes)):
        raise ValueError("Invalid bounded request retry attempt or kind")
    result = {HEADER_GROUP: group, HEADER_ATTEMPT: str(attempt),
              HEADER_ROUTE: routes[attempt - 1], HEADER_KIND: kind}
    if cause is not None:
        if (attempt == 1 or cause not in {"transport_interrupted", "response_invalid"}
                or kind == "language" and cause != "transport_interrupted"):
            raise ValueError("Invalid request retry cause")
        result[HEADER_CAUSE] = cause
    return result


def parse_retry_headers(headers):
    """Return validated metadata, or None when no internal headers are present."""
    if any(str(key).lower().startswith("x-scifig-retry-")
           and str(key).lower() not in INTERNAL_HEADERS for key in headers):
        raise ValueError("Unknown request retry header")
    values = {str(key).lower(): value for key, value in headers.items()
              if str(key).lower() in INTERNAL_HEADERS}
    if not values:
        return None
    if hasattr(headers, "get_all") and any(len(headers.get_all(name, [])) != 1 for name in values):
        raise ValueError("Duplicate request retry headers")
    if not _REQUIRED_HEADERS.issubset(values):
        raise ValueError("Incomplete request retry headers")
    attempt_text = values[HEADER_ATTEMPT.lower()]
    if not isinstance(attempt_text, str) or not re.fullmatch(r"[1-3]", attempt_text):
        raise ValueError("Invalid bounded request retry attempt")
    group = values[HEADER_GROUP.lower()]
    kind = values[HEADER_KIND.lower()]
    attempt = int(attempt_text)
    cause = values.get(HEADER_CAUSE.lower())
    expected = retry_headers(group, attempt, kind, cause=cause)
    if values[HEADER_ROUTE.lower()] != expected[HEADER_ROUTE]:
        raise ValueError("Invalid request retry route")
    result = {"retry_group": group, "retry_attempt": attempt,
              "retry_route": expected[HEADER_ROUTE], "retry_kind": kind}
    if cause is not None:
        result["retry_cause"] = cause
    return result


def retryable_request_error(error, *, http_status=None):
    """Only transport/incomplete-response/5xx or explicit account rejections.

    Local limits and semantic/validation failures must not grow paid work. A
    returned True authorizes only the next fixed route, never an unbounded loop.
    """
    status = http_status if http_status is not None else getattr(error, "status_code", None)
    if (getattr(error, "_scifig_dispatch_attempted", None) is False
            or getattr(error, "_scifig_request_replay_exhausted", None)):
        return False
    output_failure = getattr(error, "_scifig_output_failure", None)
    if output_failure is not None and output_failure != "model_progress_timeout":
        return False
    # Wrappers must not disguise local argument/protocol/configuration errors.
    # An unrelated cause such as queue.Empty is not evidence against a genuine
    # progress timeout. Inspect only disqualifying types, with a hard chain cap.
    current, seen = error, set()
    for _ in range(8):
        if current is None:
            break
        if id(current) in seen:
            return False
        seen.add(id(current))
        name = type(current).__name__
        if (isinstance(current, (TypeError, ValueError, AssertionError, KeyError))
                or name in {"InternalJSONOutputError", "LocalProtocolError", "UnsupportedProtocol",
                            "PoolTimeout", "InvalidURL", "ResponseTooLarge"}):
            return False
        if type(current) is OSError and getattr(current, "errno", None) not in {
                errno.ECONNRESET, errno.ECONNABORTED, errno.EPIPE, errno.ETIMEDOUT,
                errno.EHOSTUNREACH, errno.ENETUNREACH, errno.ECONNREFUSED}:
            return False
        current = getattr(current, "__cause__", None)
    else:
        return False
    # Inspect bounded categories, not exception reprs containing request data.
    if isinstance(error, dict):
        data = error.get("error", error)
        text = " ".join(str(data.get(name, "")) for name in ("type", "code", "message")) if isinstance(data, dict) else str(data)
    else:
        text = type(error).__name__ + " " + str(error)
    text = text.lower()
    blocked = ("physical_call_limit", "dispatch_receipt_unavailable", "retry_group_",
               "retry_profile", "request_retry_", "invalid_local_credential", "model_not_allowed",
               "path_not_allowed", "invalid_json", "invalid_request", "context_length", "max_tokens",
               "content_filter", "safety", "moderation", "policy_violation", "budget_exhausted",
               "call_budget", "turn_budget", "local_budget", "model_condition", "output_limit",
               "request_budget_exhausted", "response_size_limit", "internaljsonoutputerror",
               "finish_reason=length", "finish_reason: length")
    if any(marker in text for marker in blocked):
        return False
    if isinstance(status, int):
        if status in {401, 402, 403, 408, 429} or 500 <= status <= 599:
            return True
        if 400 <= status <= 499:
            return False
    transient = ("timeout", "timed out", "timedout", "connectionreset", "connection reset",
                 "connectionerror", "connection error", "apiconnectionerror", "connection aborted",
                 "incompleteread", "incomplete read", "incomplete chunked", "remoteprotocolerror",
                 "remotedisconnected", "brokenpipe", "broken pipe", "eof", "endofstream",
                 "readerror", "writeerror", "connecterror", "network error", "server disconnected",
                 "peer closed connection", "connection closed", "response ended prematurely",
                 "stream disconnected", "streamdisconnected", "stream ended", "stream interrupted",
                 "stream_recovery_failed", "model_progress_timeout", "no progress", "no_progress",
                 "noprogress", "gaierror",
                 "protocolerror", "upstream_execution_unknown", "upstream_overloaded",
                 "upstream_authentication", "upstream_quota", "upstream_rate_limit",
                 "no_available_credential", "socketerror", "networkerror")
    return any(marker in text for marker in transient)


def retryable_language_error(error):
    return retryable_request_error(error)
