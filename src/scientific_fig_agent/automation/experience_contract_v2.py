"""Typed prediction/action/outcome records for harness experience.

This module is an offline, backward-compatible contract.  It does not route a
model or change acceptance.  A v2 record joins an existing phase request with
its observed execution and keeps the router prediction, policy decision,
served tool calls, outcome, and evidence coverage independent.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

SCHEMA = "scifig-phase-experience/v2"
PHASES = frozenset({"contract", "assets_and_build", "local_repair", "preflight_content",
                    "reference_selection", "preflight_review", "visual_review"})
STATUSES = frozenset({"completed", "failed", "review_recommended", "unknown", "not_measured"})
RECORD_KINDS = frozenset({"transition_request", "transition_completion"})
OUTCOME_KEYS = frozenset({"delivered", "score_delta", "cost_usd", "unknown_usage", "status"})


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def record_hash(record: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in record.items() if k != "record_sha256"}
    return hashlib.sha256(_canonical(payload).encode()).hexdigest()


def _text(value: Any, field: str, *, allow_empty: bool = False, max_len: int = 200) -> str:
    if not isinstance(value, str) or len(value) > max_len or (not allow_empty and not value.strip()):
        raise ValueError(f"{field} must be bounded text")
    return value


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return dict(value)


def _bounded_list(value: Any, field: str, *, max_items: int = 32) -> list[Any]:
    if not isinstance(value, list) or len(value) > max_items:
        raise ValueError(f"{field} must be a bounded list")
    return list(value)


def validate_record(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and detach one v2 record; reject unknown fields."""
    if not isinstance(value, Mapping):
        raise ValueError("record must be an object")
    allowed = {"schema", "record_sha256", "record_kind", "record_id", "task_id", "phase", "model",
               "policy_sha256", "experience_sha256", "predicted_need", "policy_action",
               "served_action", "outcome", "evidence_coverage", "provenance"}
    unknown = set(value) - allowed
    if unknown:
        raise ValueError("unsupported fields: " + ", ".join(sorted(unknown)))
    if value.get("schema") != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA}")
    record_kind = value.get("record_kind", "transition_request")
    if record_kind not in RECORD_KINDS:
        raise ValueError("record_kind unsupported")
    for field in ("record_id", "task_id", "model"):
        _text(value.get(field), field, max_len=240)
    phase = value.get("phase")
    if phase not in PHASES:
        raise ValueError("unsupported phase")
    for field in ("policy_sha256", "experience_sha256"):
        raw = value.get(field)
        if raw is not None and (not isinstance(raw, str) or len(raw) != 64 or any(c not in "0123456789abcdef" for c in raw)):
            raise ValueError(f"{field} must be a sha256 or null")
    predicted = _mapping(value.get("predicted_need"), "predicted_need")
    _text(predicted.get("phase"), "predicted_need.phase")
    if predicted["phase"] not in PHASES:
        raise ValueError("predicted_need.phase unsupported")
    _text(predicted.get("failure_type", "none"), "predicted_need.failure_type", max_len=120)
    conf = predicted.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not 0 <= conf <= 1:
        raise ValueError("predicted_need.confidence must be in [0,1]")
    action = _mapping(value.get("policy_action"), "policy_action")
    _text(action.get("route"), "policy_action.route", max_len=160)
    _bounded_list(action.get("allowed_tools", []), "policy_action.allowed_tools", max_items=16)
    served = _mapping(value.get("served_action"), "served_action")
    calls = _bounded_list(served.get("tool_calls", []), "served_action.tool_calls", max_items=80)
    for call in calls:
        if not isinstance(call, str) or not call.strip() or len(call) > 120:
            raise ValueError("served_action.tool_calls entries must be bounded text")
    shapes = served.get("parameter_shapes", {})
    if not isinstance(shapes, dict) or len(shapes) > 32:
        raise ValueError("served_action.parameter_shapes must be a bounded object")
    for key, item in shapes.items():
        if not isinstance(key, str) or len(key) > 120:
            raise ValueError("served_action.parameter_shapes keys must be bounded text")
        if not isinstance(item, (str, int, float, bool, type(None), list, dict)):
            raise ValueError("served_action.parameter_shapes values must be summaries")
    outcome = _mapping(value.get("outcome"), "outcome")
    if outcome.get("status") not in STATUSES:
        raise ValueError("outcome.status unsupported")
    if not isinstance(outcome.get("delivered"), bool):
        raise ValueError("outcome.delivered must be boolean")
    for field in ("unknown_usage",):
        if not isinstance(outcome.get(field), bool):
            raise ValueError(f"outcome.{field} must be boolean")
    delta = outcome.get("score_delta")
    if delta is not None and (not isinstance(delta, (int, float)) or isinstance(delta, bool)):
        raise ValueError("outcome.score_delta must be numeric or null")
    cost = outcome.get("cost_usd")
    if cost is not None and (not isinstance(cost, (int, float)) or isinstance(cost, bool) or cost < 0):
        raise ValueError("outcome.cost_usd must be nonnegative or null")
    evidence = _mapping(value.get("evidence_coverage"), "evidence_coverage")
    for key in ("structural", "visual", "external_score"):
        if evidence.get(key) not in {"pass", "warn", "fail", "observed", "not_measured", "unknown"}:
            raise ValueError(f"evidence_coverage.{key} unsupported")
    provenance = _mapping(value.get("provenance"), "provenance")
    _bounded_list(provenance.get("source_record_ids", []), "provenance.source_record_ids", max_items=16)
    _bounded_list(provenance.get("trace_event_ids", []), "provenance.trace_event_ids", max_items=64)
    detached = dict(value)
    had_record_kind = "record_kind" in detached
    detached.setdefault("record_kind", record_kind)
    expected = record_hash(detached)
    # Records emitted before ``record_kind`` was introduced are accepted once
    # and normalized to the explicit default; newly written records always
    # hash the complete v2 shape.
    legacy_expected = record_hash(value) if not had_record_kind else expected
    if detached.get("record_sha256") not in (None, expected, legacy_expected):
        raise ValueError("record_sha256 mismatch")
    detached["record_sha256"] = expected
    return detached


def make_record(*, record_id: str, task_id: str, phase: str, model: str,
                predicted_need: Mapping[str, Any], policy_action: Mapping[str, Any],
                served_action: Mapping[str, Any], outcome: Mapping[str, Any],
                evidence_coverage: Mapping[str, Any], provenance: Mapping[str, Any],
                policy_sha256: str | None = None, experience_sha256: str | None = None,
                record_kind: str = "transition_request") -> dict[str, Any]:
    record = {"schema": SCHEMA, "record_kind": record_kind, "record_id": record_id, "task_id": task_id,
              "phase": phase, "model": model, "policy_sha256": policy_sha256,
              "experience_sha256": experience_sha256, "predicted_need": dict(predicted_need),
              "policy_action": dict(policy_action), "served_action": dict(served_action),
              "outcome": dict(outcome), "evidence_coverage": dict(evidence_coverage),
              "provenance": dict(provenance)}
    return validate_record(record)


def from_v1(request_record: Mapping[str, Any], observation_record: Mapping[str, Any], *,
            predicted_need: Mapping[str, Any], policy_action: Mapping[str, Any],
            served_action: Mapping[str, Any], outcome: Mapping[str, Any],
            evidence_coverage: Mapping[str, Any], provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Join v1 request/observation records without mutating either input."""
    if request_record.get("schema") != "scifig-phase-experience/v1" or request_record.get("event") != "request":
        raise ValueError("request_record must be a v1 request")
    if observation_record.get("schema") != "scifig-phase-experience/v1" or observation_record.get("event") != "observation":
        raise ValueError("observation_record must be a v1 observation")
    if request_record.get("phase") != observation_record.get("phase"):
        raise ValueError("request and observation phases differ")
    if request_record.get("request_id") != observation_record.get("request_id"):
        raise ValueError("request and observation request_id differ")
    return make_record(record_id=str(request_record["request_id"]),
                       task_id=str(provenance.get("task_id") or request_record["request_id"]),
                       phase=str(request_record["phase"]), model=str(request_record.get("model") or "unknown"),
                       predicted_need=predicted_need, policy_action=policy_action,
                       served_action=served_action, outcome=outcome,
                       evidence_coverage=evidence_coverage, provenance=provenance,
                       policy_sha256=request_record.get("policy_sha256"),
                       experience_sha256=request_record.get("experience_sha256"),
                       record_kind="transition_completion")
