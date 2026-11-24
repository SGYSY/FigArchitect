"""Shared engineering constraints, outside the optimizer's policy search.

Human reliability revisions change this base in a new campaign, never H_t.
Legacy campaigns without a declared boundary remain readable as legacy.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from collections.abc import Mapping

SCHEMA = "scifig-engineering-boundary/v1"
ENV = "SCIFIG_ENGINEERING_BOUNDARY_JSON"
HASH_ENV = "SCIFIG_ENGINEERING_BOUNDARY_HASH"
DEFAULT_CEILINGS = {"minutes": 30, "model_calls": 48, "launches": 3, "image_retries": 3}
FIXED_POLICY_RULES = {
    "decomposition.preserve_source_topology": True,
    "assembly.preserve_source_topology": True,
    "assembly.preserve_editable_text": True,
    "verification.require_substantive_svg": True,
    "verification.require_raster_match": True,
    "verification.reject_placeholder": True,
    "memory.require_reviewed_asset": True,
    "memory.reuse_exact_variant_first": True,
    "repair.retain_best_candidate": True,
}


def default_boundary() -> dict:
    return {"schema": SCHEMA, "budget_ceiling": dict(DEFAULT_CEILINGS),
            "fixed_policy_rules": dict(FIXED_POLICY_RULES)}


def normalize_boundary(value: Mapping) -> dict:
    if not isinstance(value, Mapping) or set(value) - {"schema", "budget_ceiling", "fixed_policy_rules"}:
        raise ValueError("Unknown engineering boundary field")
    if value.get("schema", SCHEMA) != SCHEMA:
        raise ValueError("Unknown engineering boundary schema")
    ceilings = value.get("budget_ceiling", DEFAULT_CEILINGS)
    if not isinstance(ceilings, Mapping) or set(ceilings) != set(DEFAULT_CEILINGS):
        raise ValueError("Engineering boundary requires all four budget ceilings")
    maxima = {"minutes": 1440, "model_calls": 1000, "launches": 10, "image_retries": 3}
    for key, number in ceilings.items():
        if (isinstance(number, bool) or not isinstance(number, (int, float))
                or not math.isfinite(number) or not 1 <= number <= maxima[key]
                or (key != "minutes" and not isinstance(number, int))):
            raise ValueError(f"Invalid engineering budget ceiling: {key}")
    fixed = value.get("fixed_policy_rules", FIXED_POLICY_RULES)
    if (not isinstance(fixed, Mapping) or set(fixed) != set(FIXED_POLICY_RULES)
            or any(fixed[k] is not True for k in FIXED_POLICY_RULES)):
        raise ValueError("Engineering safeguards cannot be weakened")
    return {"schema": SCHEMA, "budget_ceiling": dict(ceilings), "fixed_policy_rules": dict(fixed)}


def digest(value: Mapping) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def boundary_hash(value: Mapping) -> str:
    return digest(normalize_boundary(value))


def campaign_boundary(campaign: Mapping) -> dict | None:
    if "engineering_boundary" not in campaign:
        if "engineering_boundary_hash" in campaign:
            raise ValueError("Engineering boundary hash has no declared boundary")
        return None
    result = normalize_boundary(campaign["engineering_boundary"])
    if campaign.get("engineering_boundary_hash", boundary_hash(result)) != boundary_hash(result):
        raise ValueError("Frozen engineering boundary changed")
    return result


def validate_policy_boundary(policy: Mapping, boundary: Mapping | None) -> dict:
    from scientific_fig_agent.automation.evolution_runtime import validate_policy
    p = validate_policy(policy)
    if boundary is None:
        return p
    b = normalize_boundary(boundary)
    for path, required in b["fixed_policy_rules"].items():
        current = p
        for key in path.split("."):
            current = current[key]
        if current is not required:
            raise ValueError(f"Policy violates fixed engineering rule: {path}")
    for key, ceiling in b["budget_ceiling"].items():
        if p["budget"][key] > ceiling:
            raise ValueError(f"Policy exceeds shared engineering budget ceiling: budget.{key}")
    return p


def from_env(env: Mapping | None = None) -> dict | None:
    env = os.environ if env is None else env
    raw, expected = env.get(ENV), env.get(HASH_ENV)
    if raw is None and expected is None:
        return None
    if not raw or not expected:
        raise ValueError("Incomplete engineering boundary environment")
    result = normalize_boundary(json.loads(raw))
    if boundary_hash(result) != expected:
        raise ValueError("Engineering boundary environment hash mismatch")
    return result


def environment(boundary: Mapping | None, base: Mapping) -> dict:
    result = dict(base)
    # Even legacy campaigns must not inherit some other campaign's boundary.
    result.pop(ENV, None)
    result.pop(HASH_ENV, None)
    if boundary is not None:
        normalized = normalize_boundary(boundary)
        result[ENV] = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
        result[HASH_ENV] = boundary_hash(normalized)
    return result


def base_fingerprint(campaign: Mapping) -> str | None:
    boundary = campaign_boundary(campaign)
    if boundary is None:
        return None
    # Model identities and learned policies deliberately do not enter this
    # shared base: a declared Sol baseline must use the same engineering layer.
    keys = ("implementation", "protocol_hash", "gate", "image_tools_hash", "internal_json_transport",
            "content_contract_recovery", "contract_edit_mode", "sketch_layout_mode")
    return digest({"boundary": boundary, **{key: copy.deepcopy(campaign.get(key)) for key in keys}})


def evidence(campaign: Mapping) -> dict | None:
    boundary = campaign_boundary(campaign)
    if boundary is None:
        return None
    return {"boundary": boundary, "boundary_hash": boundary_hash(boundary),
            "engineering_base_hash": base_fingerprint(campaign), "campaign_identity": campaign["identity"],
            "origin": "shared_manual_engineering_base_not_learned_policy"}
