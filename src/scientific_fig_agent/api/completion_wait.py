"""Explicit progress-aware waiting; frozen experiments keep their old clocks.

Only nonempty model content, reasoning and tool arguments renew a stream.
HTTP bytes, role events and keepalive comments are not model progress. Images
are non-streaming here, so they receive one wider response-completion window
rather than claiming that a few received bytes prove useful generation.
"""
from __future__ import annotations

import math
import os
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass


PROFILE = "completion_wait_v1"


def _seconds(name, default):
    value = float(os.environ.get(name, default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive finite seconds")
    return value


@dataclass(frozen=True)
class CompletionWaitPolicy:
    first_progress_seconds: float
    idle_seconds: float
    image_response_seconds: float
    gateway_grace_seconds: float

    def record(self):
        return {"profile": PROFILE, "case_wall_limit_enforced": False,
                "language_first_progress_seconds": self.first_progress_seconds,
                "language_idle_seconds": self.idle_seconds,
                "image_response_seconds": self.image_response_seconds,
                "gateway_grace_seconds": self.gateway_grace_seconds,
                "progress_basis": "nonempty_content_reasoning_or_tool_arguments",
                "heartbeat_renews_wait": False, "automatic_replay": False}


def completion_wait_policy():
    name = os.environ.get("SCIFIG_WAIT_POLICY", "")
    if name in {"", "strict"}:
        return None
    if name != PROFILE:
        raise ValueError("Unknown SCIFIG_WAIT_POLICY")
    return CompletionWaitPolicy(
        _seconds("SCIFIG_WAIT_FIRST_PROGRESS_SECONDS", 600),
        _seconds("SCIFIG_WAIT_IDLE_SECONDS", 300),
        _seconds("SCIFIG_WAIT_IMAGE_RESPONSE_SECONDS", 1200),
        _seconds("SCIFIG_WAIT_GATEWAY_GRACE_SECONDS", 30))


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def model_progress(value):
    """Recognize payload deltas without retaining their private contents."""
    for choice in _get(value, "choices", []) or []:
        delta = _get(choice, "delta", {}) or {}
        if any(isinstance(_get(delta, key), str) and _get(delta, key).strip()
               for key in ("content", "reasoning_content", "reasoning", "refusal")):
            return True
        for call in _get(delta, "tool_calls", []) or []:
            function = _get(call, "function", {}) or {}
            if isinstance(_get(function, "arguments"), str) and _get(function, "arguments").strip():
                return True
    # Responses and Anthropic streams are forwarded through the same gateway.
    kind = _get(value, "type", "")
    if kind in {"response.output_text.delta", "response.reasoning_text.delta",
                "response.reasoning_summary_text.delta", "response.function_call_arguments.delta"}:
        return isinstance(_get(value, "delta"), str) and bool(_get(value, "delta").strip())
    if kind == "content_block_delta":
        delta = _get(value, "delta", {}) or {}
        return any(isinstance(_get(delta, key), str) and _get(delta, key).strip()
                   for key in ("text", "thinking", "partial_json"))
    return False


class ProgressDeadline:
    def __init__(self, policy, *, now=None, grace=0):
        self.policy = policy
        self._now = now or time.monotonic
        self.started = self._now()
        self.deadline = self.started + policy.first_progress_seconds + grace
        self.grace = grace
        self.progress_events = 0
        self.last_progress = None

    def observe(self, value):
        if model_progress(value):
            self.last_progress = self._now()
            self.progress_events += 1
            self.deadline = self.last_progress + self.policy.idle_seconds + self.grace
            return True
        return False

    def remaining(self):
        return self.deadline - self._now()

    def record(self):
        return {**self.policy.record(), "meaningful_progress_events": self.progress_events,
                "last_progress_seconds": (None if self.last_progress is None else
                                          round(self.last_progress - self.started, 3)),
                "wait_phase": "first_progress" if self.last_progress is None else "idle"}


def require_main_thread_alarm():
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        error = RuntimeError("completion_wait_v1 controller requires the isolated main-thread runtime with setitimer")
        error._scifig_dispatch_attempted = False
        raise error


@contextmanager
def progress_alarm(deadline, error_factory):
    """Rearm a main-thread alarm only when parsed model payload progresses."""
    require_main_thread_alarm()
    main = True
    previous_handler = signal.getsignal(signal.SIGALRM) if main else None
    previous_timer = signal.getitimer(signal.ITIMER_REAL) if main else (0, 0)
    started = time.monotonic()
    outer_deadline = started + previous_timer[0] if previous_timer[0] > 0 else None

    def arm():
        if main:
            remaining = deadline.remaining()
            if outer_deadline is not None:
                remaining = min(remaining, outer_deadline-time.monotonic())
            signal.setitimer(signal.ITIMER_REAL, max(.000001, remaining))

    def expired(_signum, _frame):
        raise error_factory(deadline.record())

    def progress(value):
        if deadline.observe(value):
            arm()

    if main:
        signal.signal(signal.SIGALRM, expired)
        arm()
    try:
        yield progress
    finally:
        if main:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            if previous_timer[0] > 0:
                signal.setitimer(signal.ITIMER_REAL,
                                max(.000001, previous_timer[0]-(time.monotonic()-started)), previous_timer[1])
