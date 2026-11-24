"""Opt-in transport compatibility for internal JSON authoring calls.

Streaming changes neither model, messages nor output budget. A first event is
not a completed response; normal termination and the trailing usage receipt
are collected before returning the existing ChatCompletion-shaped interface.
There is exactly one dispatch, with no retry or non-streaming fallback.
"""
from __future__ import annotations

import copy
import json
import math
import os
import queue
import threading
import time
from types import SimpleNamespace


class InternalJSONStreamError(RuntimeError):
    """A paid stream ended without a usable, complete internal response."""


class InternalJSONOutputError(InternalJSONStreamError):
    """The provider completed generation, but its output is not usable."""

    def __init__(self, kind: str, detail: str):
        self._scifig_output_failure = kind
        super().__init__(kind + ": " + detail)


class InternalJSONLocalLimitError(InternalJSONStreamError):
    """The harness stopped its own request; not evidence of a provider outage.

    Keep the partial receipt and consume the attempt. This marker does not
    authorize transparent retries or imply that provider billing is zero.
    """

    def __init__(self, kind: str, detail: str):
        self._scifig_output_failure = kind
        super().__init__(kind + ": " + detail)


class InternalJSONCaseBudgetStop(InternalJSONLocalLimitError):
    """The case has no JSON request window left, before provider dispatch.

    Distinct from an interrupted paid stream: this expected scheduler stop
    retains the existing candidate and never consumes a model call.
    """

    def __init__(self, request_budget: dict):
        super().__init__("request_budget_exhausted", "case request budget reserved for mechanical delivery")
        self._scifig_dispatch_attempted = False
        self._scifig_request_budget = copy.deepcopy(request_budget)

    def to_record(self) -> dict:
        return {"schema": "scifig-case-request-budget-stop/v1",
                "reason": "case_request_budget_reserved", "dispatch_attempted": False,
                "request_budget": copy.deepcopy(self._scifig_request_budget),
                "phase_observation_id": getattr(self, "_scifig_phase_request_id", None)}


class _UsageSnapshot:
    def __init__(self, value):
        self.value = copy.deepcopy(value)

    def model_dump(self):
        return copy.deepcopy(self.value)


def _get(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


CASE_CLOCK_ENV = "SCIFIG_CASE_REQUEST_CLOCK_JSON"


def case_request_clock(*, total_seconds: float, remaining_seconds: float, policy_sha256: str,
                       now: float | None = None) -> dict:
    """One launch shares the runner's already-accounted monotonic deadline.

    This record is a local runtime bound, never part of the provider request.
    Resumes get only the original case's remaining active execution time.
    """
    from scientific_fig_agent.api.completion_wait import completion_wait_policy
    wait = completion_wait_policy()
    if wait is not None:
        return {"schema": "scifig-case-request-clock/v2", "policy_sha256": policy_sha256,
                "nominal_case_total_seconds": float(total_seconds),
                "case_wall_limit_enforced": False, "wait_policy": wait.record()}
    total, remaining = float(total_seconds), float(remaining_seconds)
    if not math.isfinite(total) or not math.isfinite(remaining) or not 0 < remaining <= total:
        raise ValueError("Invalid case request clock budget")
    started = time.monotonic() if now is None else float(now)
    if not math.isfinite(started):
        raise ValueError("Invalid case request clock time")
    return {"schema": "scifig-case-request-clock/v1", "policy_sha256": policy_sha256,
            "case_total_seconds": total, "launch_remaining_seconds": remaining,
            "deadline_monotonic": started + remaining}


def internal_request_deadline(phase: str | None = None) -> dict:
    """Keep the 300s phase cap and leave time for deterministic delivery.

    The engineering clock does not change model effort or output tokens. A
    short case also limits a single request to half its original total budget.
    The runner remains authoritative for all work, including local rendering.
    """
    from scientific_fig_agent.api.completion_wait import completion_wait_policy
    wait = completion_wait_policy()
    if wait is not None:
        return {"timeout_seconds": wait.first_progress_seconds, "phase": phase,
                "source": "completion_wait_v1", "case_remaining_seconds": None,
                "reserved_delivery_seconds": 0.0, "wait_policy": wait.record()}
    from scientific_fig_agent.automation.evolution_runtime import active_policy, policy_hash, PolicyError
    policy = active_policy()
    raw = os.environ.get(CASE_CLOCK_ENV) if policy else None
    if not raw:
        return {"timeout_seconds": 300.0, "phase": phase, "source": "legacy_request_cap"}
    try:
        clock = json.loads(raw)
        total = float(clock["case_total_seconds"])
        launch_remaining = float(clock["launch_remaining_seconds"])
        deadline = float(clock["deadline_monotonic"])
        if (clock.get("schema") != "scifig-case-request-clock/v1"
                or clock.get("policy_sha256") != policy_hash(policy)
                or not all(math.isfinite(n) for n in (total, launch_remaining, deadline))
                or not 0 < launch_remaining <= total
                or total != float(policy["budget"]["minutes"]) * 60):
            raise ValueError()
    except (KeyError, TypeError, ValueError, OverflowError):
        failure = PolicyError("Invalid or mismatched case request clock")
        failure._scifig_dispatch_attempted = False
        raise failure from None
    remaining = min(launch_remaining, deadline - time.monotonic())
    reserve = min(60.0, total * .1)
    phase_cap = float(os.environ.get("SCIFIG_CONTROLLER_TIMEOUT_SECONDS", "180"))
    if not math.isfinite(phase_cap) or phase_cap <= 0:
        raise ValueError("Invalid controller request timeout")
    duration = min(phase_cap, total * .5, remaining - reserve)
    if duration <= 0:
        raise InternalJSONCaseBudgetStop({
            "timeout_seconds": 0.0, "phase": phase, "source": "case_remaining_and_phase_cap",
            "case_remaining_seconds": remaining, "reserved_delivery_seconds": reserve})
    return {"timeout_seconds": duration, "phase": phase, "source": "case_remaining_and_phase_cap",
            "case_remaining_seconds": remaining, "reserved_delivery_seconds": reserve}


def internal_json_completion(client, request: dict, *, phase: str | None = None):
    """Preserve legacy behavior unless both policy and frozen stream opt-in exist."""
    from scientific_fig_agent.automation.evolution_runtime import active_policy, PolicyError
    from scientific_fig_agent.api.completion_wait import completion_wait_policy
    from scientific_fig_agent.api.request_replay import bounded_replay_enabled
    actual_base = getattr(client, "base_url", None)
    bounded_replay_enabled(str(actual_base) if actual_base is not None else None)
    wait = completion_wait_policy()
    if wait is not None and not active_policy():
        raise PolicyError("completion_wait_v1 requires an explicit harness policy")
    if not active_policy() and wait is None:
        return client.chat.completions.create(**request)
    from scientific_fig_agent.api.request_capacity import apply_completion_capacity
    apply_completion_capacity(request, phase=phase)
    transport = os.environ.get("SCIFIG_INTERNAL_JSON_TRANSPORT", "nonstream")
    if transport not in {"stream", "nonstream"}:
        raise PolicyError("Unknown internal JSON transport")
    if transport == "nonstream" and wait is None:
        return client.chat.completions.create(**request)
    budget = internal_request_deadline(phase)
    return collect_json_stream(client, request, timeout_seconds=budget["timeout_seconds"], request_budget=budget)


def collect_json_stream(client, request: dict, *, timeout_seconds: float = 300,
                        max_characters: int = 2_000_000, request_budget: dict | None = None):
    """Return one completed response, or raise with any partial provider receipt.

    A bounded queue and daemon reader enforce a wall-clock deadline even while
    an SDK read blocks or a gateway sends endless heartbeats. On cancellation
    the existing stream is closed; a late-created stream is also closed by its
    reader. No second provider call is ever made.
    """
    from scientific_fig_agent.api.request_replay import bounded_replay_enabled
    actual_base = getattr(client, "base_url", None)
    bounded_replay_enabled(str(actual_base) if actual_base is not None else None)
    duration = float(timeout_seconds)
    if not math.isfinite(duration) or duration <= 0 or max_characters <= 0:
        raise ValueError("Stream deadline and body bound must be positive")
    sent = copy.deepcopy(request)
    sent["stream"] = True
    sent["stream_options"] = {**(sent.get("stream_options") or {}), "include_usage": True}
    # The collector owns cancellation and never permits hidden SDK retries.
    # Only stream opt-in uses this adapter. Its wall-clock deadline remains the
    # upper bound; a legacy reference client's 60-second read timeout must not
    # silently override it. The original client/nonstream behavior is unchanged.
    from scientific_fig_agent.api.completion_wait import completion_wait_policy, ProgressDeadline
    wait = completion_wait_policy()
    progress_deadline = ProgressDeadline(wait) if wait is not None else None
    sdk_timeout = max(wait.first_progress_seconds, wait.idle_seconds) if wait is not None else duration
    provider = client.with_options(max_retries=0, timeout=sdk_timeout) if hasattr(client, "with_options") else client
    started = time.monotonic()
    deadline = started + duration
    def remaining_window():
        return progress_deadline.remaining() if progress_deadline is not None else deadline-time.monotonic()
    events = queue.Queue(maxsize=8)
    cancelled = threading.Event()
    guard = threading.Lock()
    holder = {"stream": None, "closed": False, "dispatch_attempted": False}

    def close_stream():
        with guard:
            stream = holder["stream"]
            if stream is None or holder["closed"]:
                return
            holder["closed"] = True
        close = getattr(stream, "close", None)
        if close is not None:
            try:
                close()
            except Exception:
                # Closing cannot convert a failed/uncertain call into a retry.
                pass

    def put(kind, value=None):
        while not cancelled.is_set():
            remaining = remaining_window()
            if remaining <= 0:
                return False
            try:
                events.put((kind, value), timeout=min(.05, remaining))
                return True
            except queue.Full:
                continue
        return False

    def read():
        try:
            # A delayed reader must not issue a paid call after the collector
            # has already returned a local deadline failure. Claim dispatch
            # under the same lock used by cancellation and receipt snapshots.
            with guard:
                if cancelled.is_set() or remaining_window() <= 0:
                    return
                holder["dispatch_attempted"] = True
            stream = provider.chat.completions.create(**sent)
            with guard:
                holder["stream"] = stream
            if cancelled.is_set():
                return
            for chunk in stream:
                if not put("chunk", chunk):
                    return
            put("end")
        except BaseException as exc:
            # Transfer interrupts from the reader to the caller instead of
            # leaving its main thread waiting until the transport deadline.
            put("error", exc)
        finally:
            close_stream()

    reader = threading.Thread(target=read, name="scifig-json-stream", daemon=True)
    parts = []
    usage = None
    response_id = None
    response_model = None
    finish = None
    stream_ended = False
    refusal = False
    chunks = 0
    characters = 0
    first_event = None
    first_content = None

    def snapshot():
        with guard:
            stream = holder["stream"]
            dispatch_attempted = holder["dispatch_attempted"]
        headers = _get(_get(stream, "response"), "headers", {}) or {}
        request_id = headers.get("x-request-id") if hasattr(headers, "get") else None
        meta = {"mode": "stream", "dispatch_attempts": int(dispatch_attempted), "chunks": chunks,
                "stream_created": stream is not None,
                "stream_ended": stream_ended,
                "first_event_seconds": first_event, "first_content_seconds": first_content,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "finish_reason": finish, "received_characters": characters,
                "refusal_observed": refusal,
                "provider_request_id": request_id}
        if request_budget is not None:
            meta["request_budget"] = copy.deepcopy(request_budget)
        if progress_deadline is not None:
            meta["completion_wait"] = progress_deadline.record()
        return SimpleNamespace(id=response_id, model=response_model, _request_id=request_id,
            usage=_UsageSnapshot(usage) if usage is not None else None,
            choices=[SimpleNamespace(finish_reason=finish,
                message=SimpleNamespace(content="".join(parts), tool_calls=None))],
            _scifig_transport=meta)

    reader.start()
    try:
        while True:
            remaining = remaining_window()
            if remaining <= 0:
                kind = "model_progress_timeout" if progress_deadline is not None else "request_budget_exhausted"
                detail = ("stream has no complete response within its active wait window" if progress_deadline is not None
                          else "stream timeout before complete response (total deadline)")
                raise InternalJSONLocalLimitError(kind, detail)
            try:
                kind, value = events.get(timeout=remaining)
            except queue.Empty as exc:
                kind = "model_progress_timeout" if progress_deadline is not None else "request_budget_exhausted"
                detail = ("stream has no complete response within its active wait window" if progress_deadline is not None
                          else "stream timeout before complete response (total deadline)")
                raise InternalJSONLocalLimitError(kind, detail) from exc
            if kind == "error":
                raise value
            if kind == "end":
                stream_ended = True
                break
            chunks += 1
            if progress_deadline is not None:
                progress_deadline.observe(value)
            if first_event is None:
                first_event = round(time.monotonic() - started, 3)
            response_id = _get(value, "id") or response_id
            response_model = _get(value, "model") or response_model
            raw_usage = _get(value, "usage")
            if raw_usage is not None:
                raw_usage = raw_usage.model_dump() if hasattr(raw_usage, "model_dump") else raw_usage
                if isinstance(raw_usage, dict):
                    usage = copy.deepcopy(raw_usage)
            for choice in _get(value, "choices", []) or []:
                if _get(choice, "index", 0) != 0:
                    raise InternalJSONStreamError("stream returned multiple choices for a single JSON request")
                end = _get(choice, "finish_reason")
                if end:
                    if finish is not None and finish != end:
                        raise InternalJSONStreamError("stream has contradictory termination markers")
                    finish = end
                delta = _get(choice, "delta")
                content = _get(delta, "content")
                for name in ("content", "reasoning_content", "reasoning", "refusal"):
                    text = _get(delta, name)
                    if isinstance(text, str):
                        characters += len(text)
                if characters > max_characters:
                    raise InternalJSONLocalLimitError("response_size_limit", "stream response exceeded bounded body size")
                if _get(delta, "tool_calls"):
                    raise InternalJSONStreamError("unexpected tool call in internal JSON response")
                refusal = refusal or bool(_get(delta, "refusal"))
                if content:
                    if not isinstance(content, str):
                        raise InternalJSONStreamError("non-text body in internal JSON response")
                    if first_content is None:
                        first_content = round(time.monotonic() - started, 3)
                    parts.append(content)
        if refusal:
            raise InternalJSONOutputError("output_refused", "provider refused the output")
        if finish is None:
            interruption = InternalJSONStreamError("stream disconnected before normal completion; finish_reason=None")
            # Only natural EOF is a continuation candidate. Other protocol
            # errors using this exception class remain nonrecoverable.
            interruption._scifig_stream_interruption = "eof"
            raise interruption
        if finish == "length":
            raise InternalJSONOutputError("output_truncated", "provider ended at its output limit")
        if finish == "content_filter" or refusal:
            raise InternalJSONOutputError("output_refused", "provider filtered or refused the output")
        if finish != "stop":
            raise InternalJSONOutputError("output_invalid", "unexpected finish_reason=" + str(finish))
        if not "".join(parts).strip():
            raise InternalJSONOutputError("output_empty", "provider completed without a nonempty JSON body")
        return snapshot()
    except Exception as exc:
        # The observer records charged-but-incomplete responses without losing
        # usage when the final JSON or stream itself is invalid.
        with guard:
            cancelled.set()
            setattr(exc, "_scifig_dispatch_attempted", holder["dispatch_attempted"])
        setattr(exc, "_scifig_partial_response", snapshot())
        raise
    finally:
        with guard:
            cancelled.set()
        # A close operation itself must not defeat the total deadline. The
        # reader also closes late-created streams if creation was blocked.
        threading.Thread(target=close_stream, name="scifig-json-stream-close", daemon=True).start()
