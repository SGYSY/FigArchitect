"""Immutable experiment conditions, separate from optimizer-editable policies.

Model parameters are never changed.  A fixed-model lineage permits exactly
one online language/VLM model; offline teachers and frozen external judges
are separate roles, not fallback routes.  No-policy V10 remains untouched.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Mapping

SCHEMA = "scifig-model-condition/v1"
CONDITION_ENV = "SCIFIG_EVOLUTION_MODEL_CONDITION_JSON"
HASH_ENV = "SCIFIG_EVOLUTION_MODEL_CONDITION_HASH"
IMAGE_ENV_KEYS = ("SCIFIG_IMAGE_MODEL", "SCIFIG_IMAGE_PROTOCOL")


def condition_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(normalize_condition(value), sort_keys=True,
                                    ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def normalize_condition(value: Mapping) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError("model_condition must be an object")
    if set(value) - {"schema", "kind", "online_models", "teacher_model", "judge_model"}:
        raise ValueError("Unknown immutable model_condition field")
    kind = value.get("kind")
    models = value.get("online_models")
    if kind not in {"fixed_model", "fixed_model_set"}:
        raise ValueError("model_condition.kind must be fixed_model or fixed_model_set")
    if not isinstance(models, list) or not models or any(not isinstance(m, str) or not m.strip() or m != m.strip() for m in models):
        raise ValueError("model_condition requires explicit online_models")
    if len(models) != len(set(models)):
        raise ValueError("Duplicate online model")
    if kind == "fixed_model" and len(models) != 1:
        raise ValueError("fixed_model requires exactly one online model")
    if value.get("schema", SCHEMA) != SCHEMA:
        raise ValueError("Unknown model_condition schema")
    result = {"schema": SCHEMA, "kind": kind, "online_models": sorted(models),
              "teacher_model": value.get("teacher_model"), "judge_model": value.get("judge_model")}
    for role in ("teacher_model", "judge_model"):
        if result[role] is not None and (not isinstance(result[role], str) or not result[role].strip()):
            raise ValueError(f"Invalid {role}")
    return result


def condition_label(condition: Mapping) -> str:
    condition = normalize_condition(condition)
    prefix = "fixed-model" if condition["kind"] == "fixed_model" else "mixed-model-set"
    return prefix + ":" + "+".join(condition["online_models"])


def policy_models(policy: Mapping, *, include_disabled_escalation=False) -> set[str]:
    routing = policy["routing"]
    models = {routing["default_model"], *(route["model"] for route in routing["phases"].values())}
    escalation = routing["escalation"]
    if include_disabled_escalation or escalation["enabled"] or escalation["on_major_repair"]:
        models.add(escalation["model"])
    return models


def validate_policy_condition(policy: Mapping, condition: Mapping) -> dict:
    from scientific_fig_agent.automation.evolution_runtime import validate_policy
    result = validate_policy(policy)
    condition = normalize_condition(condition)
    forbidden = policy_models(result, include_disabled_escalation=True) - set(condition["online_models"])
    if forbidden:
        raise ValueError("Policy violates immutable model condition: " + ", ".join(sorted(forbidden)))
    escalation = result["routing"]["escalation"]
    if condition["kind"] == "fixed_model" and (escalation["enabled"] or escalation["on_major_repair"]):
        raise ValueError("fixed_model permanently forbids escalation, including on_major_repair")
    return result


def condition_from_env(env: Mapping[str, str] | None = None) -> dict | None:
    env = os.environ if env is None else env
    raw, expected = env.get(CONDITION_ENV), env.get(HASH_ENV)
    if not raw and not expected:
        return None
    if not raw or not expected:
        raise ValueError("Incomplete immutable model condition environment")
    condition = normalize_condition(json.loads(raw))
    if condition_hash(condition) != expected:
        raise ValueError("Immutable model condition hash mismatch")
    return condition


def assert_online_model(model: str, *, condition: Mapping | None = None, role="online") -> None:
    condition = condition_from_env() if condition is None else normalize_condition(condition)
    if condition is None:
        return
    if role == "online":
        if model not in condition["online_models"]:
            raise ValueError(f"Online model {model!r} violates immutable model condition")
    elif role in {"offline_teacher", "external_judge"}:
        declared = condition["teacher_model" if role == "offline_teacher" else "judge_model"]
        if declared is not None and model != declared:
            raise ValueError(f"Undeclared {role} model")
    else:
        raise ValueError("Unknown model request role")


def condition_environment(condition: Mapping, base: Mapping[str, str] | None = None) -> dict:
    result = dict(os.environ if base is None else base)
    normalized = normalize_condition(condition)
    result[CONDITION_ENV] = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
    result[HASH_ENV] = condition_hash(normalized)
    return result


def normalize_image_tools(value: Mapping | None = None) -> dict:
    """Freeze image backend overrides; retry count remains an execution policy."""
    value = {} if value is None else dict(value)
    if set(value) - {"environment", "image_model", "fallback_image_models", "strict_image_backend"}:
        raise ValueError("Unknown image_tools field")
    environment = value.get("environment", {})
    if not isinstance(environment, Mapping) or set(environment) - set(IMAGE_ENV_KEYS):
        raise ValueError("Only explicit image model/protocol overrides are allowed")
    result = {key: environment.get(key) for key in IMAGE_ENV_KEYS}
    if any(v is not None and (not isinstance(v, str) or not v.strip()) for v in result.values()):
        raise ValueError("Image override must be a nonempty string or null")
    image_model = value.get("image_model", result.get("SCIFIG_IMAGE_MODEL") or "gpt-image-2")
    fallbacks = value.get("fallback_image_models", ["gemini-3.1-flash-image-preview"])
    strict = value.get("strict_image_backend", False)
    if not isinstance(image_model, str) or not image_model.strip():
        raise ValueError("Explicit image_model must be nonempty")
    if not isinstance(fallbacks, list) or any(not isinstance(m, str) or not m.strip() for m in fallbacks):
        raise ValueError("Explicit fallback_image_models must be a list of model names")
    if not isinstance(strict, bool):
        raise ValueError("strict_image_backend must be boolean")
    if not strict and not fallbacks:
        raise ValueError("Empty fallback list requires strict_image_backend to prevent implicit CLI fallback")
    if result.get("SCIFIG_IMAGE_MODEL") and result["SCIFIG_IMAGE_MODEL"] != image_model:
        raise ValueError("Conflicting frozen image model overrides")
    return {"environment": result, "image_model": image_model,
            "fallback_image_models": list(fallbacks), "strict_image_backend": strict}


def image_tool_environment(config: Mapping, base: Mapping[str, str]) -> dict:
    result = dict(base)
    normalized = normalize_image_tools(config)
    for key, value in normalized["environment"].items():
        result.pop(key, None)
        if value is not None:
            result[key] = value
    result["SCIFIG_EVOLUTION_IMAGE_TOOLS_JSON"] = json.dumps(normalized, sort_keys=True)
    return result
