"""Runtime contract for opt-in Harness Evolution policies.

This module deliberately stays independent of the figure generator.  The
stable V10 path has no policy side effects unless a policy is explicitly
loaded by :mod:`run_v10_product`.  A policy is executable configuration (not
free-form prompt text): model routing, bounded budgets, repair limits and the
empty/generated-only icon-pool mode are validated before a run starts.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


SCHEMA = "scifig-harness-policy/v1"
POLICY_ENV = "SCIFIG_HARNESS_POLICY"


class PolicyError(ValueError):
    """Raised when an evolution policy cannot be safely executed."""


class ProviderBlocked(RuntimeError):
    """Sanitized infrastructure stop, distinct from a drawing failure."""

    def __init__(self, kind: str, status_code: int | None = None):
        self.kind = kind
        self.status_code = status_code
        super().__init__(f"{kind}" + (f" (HTTP {status_code})" if status_code else ""))


def provider_block_kind(exc: Exception) -> str | None:
    """Recognize infrastructure errors without returning their sensitive body."""
    if isinstance(exc, ProviderBlocked):
        return exc.kind
    if getattr(exc, "_scifig_output_failure", None) in {
        "output_truncated", "output_refused", "output_empty", "output_invalid",
        "request_budget_exhausted", "response_size_limit", "model_progress_timeout",
    }:
        # A known model-output failure or local request limit is generation evidence, not an
        # infrastructure outage that may refund a launch or block other tasks.
        return None
    code = getattr(exc, "status_code", None)
    text = str(exc).lower()
    if any(token in text for token in ("insufficient_user_quota", "insufficient_quota", "额度不足")):
        return "provider_quota"
    if code in {401, 403} or any(token in text for token in ("invalid_api_key", "incorrect api key", "unauthorized", "authenticationerror")):
        return "provider_authentication"
    if code == 429 or any(token in text for token in ("too many requests", "at capacity", "rate limit", "rate_limit")):
        return "provider_capacity"
    if code in {500, 502, 503, 504} or any(token in text for token in ("connection error", "connection reset", "connectionerror", "timed out", "timeout", "stream disconnected")):
        return "provider_unavailable"
    return None


def default_policy() -> dict[str, Any]:
    """Return the conservative seed policy used for explicit evolution runs.

    ``generated_only`` means a new per-run namespace starts empty.  The
    existing production pool is never implicitly copied into an experiment.
    """
    return {
        "schema": SCHEMA,
        "id": "v10-evolution-seed",
        "task_analysis": {"complexity_strategy": "structural_counts", "budget_route": "balanced",
                          "contract_prompt_profile": "full"},
        "decomposition": {"mode": "source_grounded_regions", "preserve_source_topology": True,
                          "authoring_template": "source_regions"},
        "routing": {
            "default_model": "gpt-5.6-sol",
            "tool_strategy": "representation_first",
            "tool_sequence": "inspect_plan_execute_verify",
            "escalation": {"enabled": True, "model": "gpt-5.6-sol", "reasoning_effort": "inherit",
                           "after_controller_failures": 2, "on_major_repair": True},
            "phases": {
                "preflight_content": {"model": "gpt-5.6-sol", "reasoning_effort": "inherit"},
                "preflight_review": {"model": "gpt-5.6-sol", "reasoning_effort": "inherit"},
                "reference_selection": {"model": "gpt-5.6-sol", "reasoning_effort": "inherit"},
                "contract": {"model": "gpt-5.6-sol", "reasoning_effort": "inherit", "tool_choice": "required"},
                "assets_and_build": {"model": "gpt-5.6-sol", "reasoning_effort": "inherit", "tool_choice": "required"},
                "visual_review": {"model": "gpt-5.6-sol", "reasoning_effort": "inherit"},
                "local_repair": {"model": "gpt-5.6-sol", "reasoning_effort": "inherit", "tool_choice": "required"},
            },
        },
        "memory": {
            "icon_mode": "generated_only",
            "reference_mode": "fixed_declared",
            "pool_namespace": "evolution-empty-v1",
            "require_reviewed_asset": True,
            "reuse_exact_variant_first": True,
            "experience_file": None,
            "experience_sha256": None,
        },
        "assembly": {
            "connector_order": "after_layout",
            "scene_build_order": "regions_components_elements",
            "preserve_editable_text": True,
            "preserve_source_topology": True,
        },
        "verification": {
            "mode": "source_fidelity_and_editability",
            "require_substantive_svg": True,
            "require_raster_match": True,
            "reject_placeholder": True,
            "schedule": "standard",
            "delivery_gate": "all_mandatory_checks",
        },
        "repair": {
            "max_model_repairs": 2,
            "repair_scope": "critic_named_parent_region",
            "retain_best_candidate": True,
            "candidate_selection": "best_verified",
            "rollback": "on_quality_regression",
            "inspection": "standard",
            "context_scope": "full",
        },
        "budget": {
            "minutes": 30,
            "model_calls": 48,
            "launches": 3,
            "image_retries": 3,
        },
        "metadata": {"origin": "explicit-evolution-run", "unseen_promotion_required": True},
    }


def _merge(base: dict[str, Any], value: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, item in value.items():
        if isinstance(item, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _merge(dict(out[key]), item)
        else:
            out[key] = copy.deepcopy(item)
    return out


def _obj(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PolicyError(f"{name} must be an object")
    return dict(value)


def _bounded_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise PolicyError(f"{name} must be an integer in [{lo}, {hi}]")
    return value


def validate_policy(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a policy, returning a detached merged copy.

    Unsupported top-level policy sections are rejected rather than silently
    pretending that an optimizer change was executed.
    """
    if not isinstance(value, Mapping):
        raise PolicyError("policy must be an object")
    allowed = {"schema", "id", "task_analysis", "decomposition", "routing", "memory", "assembly",
               "verification", "repair", "budget", "metadata"}
    unknown = set(value) - allowed
    if unknown:
        raise PolicyError("unsupported policy sections: " + ", ".join(sorted(unknown)))
    def check_keys(candidate, template, prefix=""):
        for key, val in candidate.items():
            if key not in template:
                raise PolicyError(f"unsupported policy field: {prefix}{key}")
            if isinstance(template[key], dict):
                if not isinstance(val, Mapping):
                    raise PolicyError(f"{prefix}{key} must be an object")
                check_keys(val, template[key], prefix + key + ".")
    check_keys(value, default_policy())
    policy = _merge(default_policy(), value)
    if policy["schema"] != SCHEMA:
        raise PolicyError(f"schema must be {SCHEMA}")
    if not isinstance(policy["id"], str) or not policy["id"].strip():
        raise PolicyError("id must be a non-empty string")

    task_analysis = _obj(policy["task_analysis"], "task_analysis")
    if task_analysis["complexity_strategy"] not in {"structural_counts", "relation_weighted"}:
        raise PolicyError("task_analysis.complexity_strategy is invalid")
    if task_analysis["budget_route"] not in {"balanced", "complexity_adaptive"}:
        raise PolicyError("task_analysis.budget_route is invalid")
    if task_analysis["contract_prompt_profile"] not in {"full", "compact"}:
        raise PolicyError("task_analysis.contract_prompt_profile is invalid")

    decomposition = _obj(policy["decomposition"], "decomposition")
    if decomposition.get("mode") not in {"source_grounded_regions"}:
        raise PolicyError("decomposition.mode is not executable")
    if decomposition.get("preserve_source_topology") is not True:
        raise PolicyError("decomposition.preserve_source_topology is a fixed invariant")
    if decomposition["authoring_template"] not in {"source_regions", "topology_first"}:
        raise PolicyError("decomposition.authoring_template is invalid")
    routing = _obj(policy["routing"], "routing")
    if not isinstance(routing.get("default_model"), str) or not routing["default_model"].strip():
        raise PolicyError("routing.default_model must be a non-empty string")
    phases = _obj(routing.get("phases"), "routing.phases")
    escalation = _obj(routing["escalation"], "routing.escalation")
    if routing["tool_strategy"] not in {"representation_first", "structured_data_first"}:
        raise PolicyError("routing.tool_strategy is invalid")
    if routing["tool_sequence"] not in {"inspect_plan_execute_verify", "plan_inspect_execute_verify"}:
        raise PolicyError("routing.tool_sequence is invalid")
    if not isinstance(escalation["enabled"], bool):
        raise PolicyError("routing.escalation.enabled must be boolean")
    if not isinstance(escalation["model"], str) or not escalation["model"].strip():
        raise PolicyError("routing.escalation.model must be non-empty")
    _bounded_int(escalation["after_controller_failures"], "routing.escalation.after_controller_failures", 1, 3)
    if not isinstance(escalation["on_major_repair"], bool):
        raise PolicyError("routing.escalation.on_major_repair must be boolean")
    efforts = {"inherit", "none", "minimal", "low", "medium", "high", "xhigh", "max"}
    if escalation["reasoning_effort"] not in efforts:
        raise PolicyError("routing.escalation.reasoning_effort is invalid")
    if escalation["model"] == "gpt-6-astra" and escalation["reasoning_effort"] not in {"inherit", "low", "medium", "high", "xhigh", "max"}:
        raise PolicyError("GPT-6 Astra API does not support none/minimal/ultra reasoning")
    for phase, route in phases.items():
        route = _obj(route, f"routing.phases.{phase}")
        if not isinstance(route.get("model"), str) or not route["model"].strip():
            raise PolicyError(f"routing.phases.{phase}.model must be a non-empty string")
        if route.get("reasoning_effort") not in {"inherit", "none", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise PolicyError(f"routing.phases.{phase}.reasoning_effort is invalid")
        if "tool_choice" in route and route["tool_choice"] not in {"required", "auto"}:
            raise PolicyError(f"routing.phases.{phase}.tool_choice is invalid")
        if route["model"] == "gpt-6-astra" and route["reasoning_effort"] not in {"inherit", "low", "medium", "high", "xhigh", "max"}:
            raise PolicyError("GPT-6 Astra API does not support none/minimal/ultra reasoning")
    memory = _obj(policy["memory"], "memory")
    if memory.get("icon_mode") != "generated_only":
        raise PolicyError("evolution memory must use generated_only icons")
    if memory.get("reference_mode") not in {"fixed_declared", "empty"}:
        raise PolicyError("memory.reference_mode must be fixed_declared or empty")
    if not isinstance(memory.get("pool_namespace"), str) or not memory["pool_namespace"].strip():
        raise PolicyError("memory.pool_namespace must be a non-empty string")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", memory["pool_namespace"]):
        raise PolicyError("memory.pool_namespace must be a safe directory name")
    if memory.get("experience_file") is not None and (not isinstance(memory["experience_file"], str) or not memory["experience_file"].strip()):
        raise PolicyError("memory.experience_file must be a path or null")
    digest = memory.get("experience_sha256")
    if memory.get("experience_file") is None:
        if digest is not None:
            raise PolicyError("memory.experience_sha256 requires experience_file")
    elif not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise PolicyError("memory.experience_file requires its canonical experience_sha256")
    for key in ("require_reviewed_asset", "reuse_exact_variant_first"):
        if memory.get(key) is not True:
            raise PolicyError(f"memory.{key} is a fixed invariant")
    assembly = _obj(policy["assembly"], "assembly")
    if assembly.get("connector_order") not in {"after_layout"}:
        raise PolicyError("assembly.connector_order is not executable")
    if assembly["scene_build_order"] not in {"regions_components_elements", "topology_then_geometry"}:
        raise PolicyError("assembly.scene_build_order is invalid")
    for key in ("preserve_editable_text", "preserve_source_topology"):
        if assembly.get(key) is not True:
            raise PolicyError(f"assembly.{key} is a fixed invariant")
    verification = _obj(policy["verification"], "verification")
    if verification.get("mode") != "source_fidelity_and_editability":
        raise PolicyError("verification.mode is not executable")
    for key in ("require_substantive_svg", "require_raster_match", "reject_placeholder"):
        if verification.get(key) is not True:
            raise PolicyError(f"verification.{key} is a fixed invariant")
    if verification["schedule"] not in {"standard", "inspect_before_mutation"}:
        raise PolicyError("verification.schedule is invalid")
    if verification["delivery_gate"] not in {"all_mandatory_checks", "double_check_blockers"}:
        raise PolicyError("verification.delivery_gate is invalid")
    repair = _obj(policy["repair"], "repair")
    _bounded_int(repair.get("max_model_repairs"), "repair.max_model_repairs", 0, 2)
    if repair.get("repair_scope") != "critic_named_parent_region":
        raise PolicyError("repair.repair_scope is not executable")
    if repair.get("retain_best_candidate") is not True:
        raise PolicyError("repair.retain_best_candidate is a fixed invariant")
    if repair["candidate_selection"] not in {"best_verified", "latest_if_noninferior"}:
        raise PolicyError("repair.candidate_selection is invalid")
    if repair["rollback"] not in {"on_quality_regression", "on_any_new_blocker"}:
        raise PolicyError("repair.rollback is invalid")
    if repair["inspection"] not in {"standard", "named_region_first"}:
        raise PolicyError("repair.inspection is invalid")
    if repair["context_scope"] not in {"full", "named_region"}:
        raise PolicyError("repair.context_scope is invalid")
    budget = _obj(policy["budget"], "budget")
    minutes = budget.get("minutes")
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not 1 <= minutes <= 1440:
        raise PolicyError("budget.minutes must be a number in [1, 1440]")
    _bounded_int(budget.get("model_calls"), "budget.model_calls", 1, 1000)
    _bounded_int(budget.get("launches"), "budget.launches", 1, 10)
    _bounded_int(budget.get("image_retries"), "budget.image_retries", 1, 3)
    if not isinstance(policy.get("metadata"), Mapping):
        raise PolicyError("metadata must be an object")
    return policy


def canonical_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    return validate_policy(policy)


def policy_hash(policy: Mapping[str, Any]) -> str:
    payload = json.dumps(canonical_policy(policy), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_policy(path: str | Path | None = None) -> dict[str, Any]:
    """Load an explicit JSON policy, or return the inert default when absent."""
    raw_path = path or os.environ.get(POLICY_ENV)
    if not raw_path:
        return default_policy()
    source = Path(raw_path).expanduser().resolve()
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PolicyError(f"cannot read policy {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PolicyError(f"invalid policy JSON {source}: {exc}") from exc
    return validate_policy(value)


def policy_env(policy: Mapping[str, Any], *, base: Mapping[str, str] | None = None,
               experience_snapshot: str | Path | None = None) -> dict[str, str]:
    """Return child-process env implementing the executable policy knobs."""
    p = validate_policy(policy)
    env = dict(os.environ if base is None else base)
    from scientific_fig_agent.automation import evolution_engineering as engineering
    engineering.validate_policy_boundary(p, engineering.from_env(env))
    env["SCIFIG_HARNESS_POLICY_HASH"] = policy_hash(p)
    env["SCIFIG_HARNESS_POLICY_ID"] = p["id"]
    env["SCIFIG_ICON_POOL_MODE"] = p["memory"]["icon_mode"]
    env["SCIFIG_ICON_POOL_NAMESPACE"] = p["memory"]["pool_namespace"]
    env["SCIFIG_IMAGE_RETRIES"] = str(p["budget"]["image_retries"])
    env["SCIFIG_MAX_MODEL_REPAIRS"] = str(p["repair"]["max_model_repairs"])
    env["SCIFIG_HARNESS_ROUTING_JSON"] = json.dumps(p["routing"], ensure_ascii=False, sort_keys=True)
    env["SCIFIG_HARNESS_POLICY_JSON"] = json.dumps(p, ensure_ascii=False, sort_keys=True)
    for key in ("SCIFIG_HARNESS_EXPERIENCE_JSON", "SCIFIG_HARNESS_EXPERIENCE_SHA256"):
        env.pop(key, None)
    if p["memory"].get("experience_file"):
        if not experience_snapshot:
            raise PolicyError("experience must be snapshotted into the run before launching a child")
        env["SCIFIG_HARNESS_EXPERIENCE_JSON"] = str(Path(experience_snapshot).expanduser().resolve())
        env["SCIFIG_HARNESS_EXPERIENCE_SHA256"] = p["memory"]["experience_sha256"]
    if p["memory"]["reference_mode"] == "empty":
        env["SCIFIG_REFERENCE_POOL_EMPTY"] = "1"
    else:
        env.pop("SCIFIG_REFERENCE_POOL_EMPTY", None)
    return env


@lru_cache(maxsize=8)
def _cached_policy(raw: str) -> dict:
    return validate_policy(json.loads(raw))


def active_policy() -> dict | None:
    raw = os.environ.get("SCIFIG_HARNESS_POLICY_JSON")
    if not raw:
        return None
    from scientific_fig_agent.automation import evolution_engineering as engineering
    p = copy.deepcopy(_cached_policy(raw))
    # Check on every access; the immutable envelope must not be hidden by the
    # cached normalized policy or expanded by a later local model route.
    return engineering.validate_policy_boundary(p, engineering.from_env())


def task_features(extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return bounded observable task features used by context retrieval.

    Dataset labels are retained for audits, while runtime-generated structural
    counts let policies generalize without relying on benchmark names.
    """
    result: dict[str, Any] = {}
    for feature, env_name in (("dataset", "SCIFIG_EXPERIMENT_DATASET"),
                              ("category", "SCIFIG_EXPERIMENT_TASK_CATEGORY"),
                              ("source_family", "SCIFIG_EXPERIMENT_SOURCE_FAMILY")):
        value = os.environ.get(env_name)
        if value:
            result[feature] = value[:200]
    for key, value in dict(extra or {}).items():
        if not isinstance(key, str) or len(key) > 80:
            continue
        if isinstance(value, bool) or isinstance(value, str) and len(value) <= 200:
            result[key] = value
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            result[key] = value
        elif isinstance(value, (list, tuple, set)) and len(value) <= 32:
            result[key] = [str(item)[:120] for item in value]
    return result


def stage_guidance(phase: str, *, failure_types=(), available_tools=None,
                   task_features_override: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Render bounded advisory authoring guidance plus immutable selected rules.

    Guidance is deliberately labelled advisory. Deterministic inspection gates
    and scoped tool outputs are executed by the V3 provider/tool boundary.
    This boundary is shared by V10 even though V10 overrides its stage prompt.
    """
    policy = active_policy()
    if not policy:
        return {"text": "", "rule_ids": [], "experience_sha256": None, "strategies": {}}
    lines, strategies = [], {}
    if phase == "preflight_content":
        for key in ("complexity_strategy", "budget_route"):
            strategies[f"task_analysis.{key}"] = policy["task_analysis"][key]
        if policy["task_analysis"]["complexity_strategy"] == "relation_weighted":
            lines.append("Estimate task complexity from components, relations, visual slots, and text density; relation count has priority when allocating phase effort.")
        if policy["task_analysis"]["budget_route"] == "complexity_adaptive":
            lines.append("Reserve more repair and verification capacity for structurally complex tasks; keep all hard campaign ceilings unchanged.")
    if phase == "contract":
        template = policy["decomposition"]["authoring_template"]
        strategies["decomposition.authoring_template"] = template
        lines.append({
            "source_regions": "Decompose by source-grounded region, then module, then editable element; retain the source hierarchy.",
            "topology_first": "Before assigning coordinates, enumerate visible source/target relations and parallel branches in the plan. Then map each relation into the existing contract schema and place regions. Do not invent branches or extra schema fields.",
        }[template])
    if phase in {"contract", "assets_and_build", "local_repair"}:
        strategy = policy["routing"]["tool_strategy"]
        strategies["routing.tool_strategy"] = strategy
        lines.append({
            "representation_first": "Choose representations by visual function: readable data/topology/text remain native; complex semantic tokens use reviewed icon assets. Reuse exact approved family variants before generating missing ones.",
            "structured_data_first": "First identify components whose supplied values, axes, nodes or edges must remain exact. Use an available deterministic/native tool for them; never invent data. Then handle complex semantic icons via exact approved variant lookup and generate only missing variants.",
        }[strategy])
        sequence = policy["routing"]["tool_sequence"]
        strategies["routing.tool_sequence"] = sequence
        if sequence == "plan_inspect_execute_verify":
            lines.append("State the intended mutation and its evidence first, inspect the target, then execute and verify the result.")
    if phase == "assets_and_build":
        strategies["assembly.scene_build_order"] = policy["assembly"]["scene_build_order"]
        if policy["assembly"]["scene_build_order"] == "topology_then_geometry":
            lines.append("Materialize required relations and connector endpoints before refining geometry inside regions.")
    if phase == "local_repair":
        for key in ("candidate_selection", "rollback"):
            strategies[f"repair.{key}"] = policy["repair"][key]
        if policy["repair"]["candidate_selection"] == "latest_if_noninferior":
            lines.append("Retain the latest repair only when mandatory checks show it is noninferior to the saved best candidate.")
        if policy["repair"]["rollback"] == "on_any_new_blocker":
            lines.append("Rollback to the saved best candidate when a repair introduces any new blocking defect.")
        for key in ("inspection", "context_scope"):
            strategies[f"repair.{key}"] = policy["repair"][key]
        if policy["repair"]["inspection"] == "named_region_first":
            lines.append("Before a repair mutation, complete inspect_scene or inspect_regions for critic-named regions in a prior tool turn. Inspect the result, then repair only the evidence-identified issue.")
        if policy["repair"]["context_scope"] == "named_region":
            lines.append("Scene inspection is scoped to the critic-named regions plus adjacent connectors. Full source/history remain authoritative; do not infer that omitted passed regions may be changed.")
    strategies["verification.schedule"] = policy["verification"]["schedule"]
    strategies["verification.delivery_gate"] = policy["verification"]["delivery_gate"]
    if phase == "visual_review" and policy["verification"]["delivery_gate"] == "double_check_blockers":
        lines.append("Before delivery, repeat blocker checks against both the source contract and the current rendered candidate.")
    if policy["verification"]["schedule"] == "inspect_before_mutation" and phase in {"assets_and_build", "local_repair"}:
        lines.append("An inspection must complete in a prior tool turn before changing the current contract/scene revision. All mandatory rendering, scientific, SVG, and final acceptance checks remain required.")
    result = {"text": "Advisory authoring strategy (not permission to bypass tool validation):\n" + "\n".join(lines),
              "rule_ids": [], "experience_sha256": None, "strategies": strategies}
    memory = policy["memory"]
    if not memory["experience_file"]:
        return result
    from scientific_fig_agent.automation.experience_store import load_packet, render_guidance
    snapshot = os.environ.get("SCIFIG_HARNESS_EXPERIENCE_JSON")
    expected = memory["experience_sha256"]
    if not snapshot or os.environ.get("SCIFIG_HARNESS_EXPERIENCE_SHA256") != expected:
        raise PolicyError("missing or mismatched run-bound experience snapshot environment")
    # Validate every use. No cache may conceal a changed snapshot on resume.
    packet = load_packet(snapshot, expected_sha256=expected, allow_legacy=False)
    selected = render_guidance(packet, phase, failure_types=tuple(failure_types), max_chars=6000,
                               available_tools=available_tools,
                               task_features=task_features(task_features_override))
    result.update(rule_ids=list(selected["rule_ids"]),
                  rule_lifecycles=dict(selected.get("rule_lifecycles", {})),
                  rule_tool_names=dict(selected.get("rule_tool_names", {})),
                  experience_sha256=expected)
    if "context_generation" in selected:
        result["context_generation"] = selected["context_generation"]
    if selected["text"]:
        result["text"] += "\nEvidence-backed advisory experience:\n" + selected["text"]
    return result


def snapshot_policy_experience(policy: Mapping[str, Any], run_dir: Path) -> dict | None:
    """Freeze content before any provider call, refusing legacy packets or drift."""
    memory = validate_policy(policy)["memory"]
    if not memory["experience_file"]:
        return None
    from scientific_fig_agent.automation.experience_store import snapshot_packet
    return snapshot_packet(memory["experience_file"], run_dir,
                           expected_sha256=memory["experience_sha256"], allow_legacy=False)


def route_for_phase(phase: str, *, failure_streak: int = 0, major_repair: bool = False) -> dict | None:
    policy = active_policy()
    if not policy:
        return None
    route = policy["routing"]["phases"].get(phase) or {"model": policy["routing"]["default_model"], "reasoning_effort": "inherit"}
    escalation = policy["routing"]["escalation"]
    route = copy.deepcopy(route)
    if escalation["enabled"] and (failure_streak >= escalation["after_controller_failures"] or (phase == "local_repair" and major_repair and escalation["on_major_repair"])):
        route.update(model=escalation["model"], reasoning_effort=escalation["reasoning_effort"], escalated=True,
                     escalation_reason="controller_failure_streak" if failure_streak >= escalation["after_controller_failures"] else "major_repair")
    else:
        route["escalated"] = False
    return route


def phase_for_stage(stage: str) -> str:
    if "source_first_critic" in stage or "visual_critic" in stage or "acceptance" in stage:
        return "visual_review"
    if "reference" in stage or "rerank" in stage:
        return "reference_selection"
    if "content_contract" in stage:
        return "preflight_content"
    if "sketch" in stage:
        return "preflight_review"
    return stage.removeprefix("v3.")


def gemini_wire_tools(tools: list[dict]) -> list[dict]:
    """Translate numeric enums rejected by the gateway's Gemini proto schema.

    Keep the canonical local schemas intact. Numeric domains remain documented
    on the wire and are checked by validate_numeric_enums before execution.
    This is a transport adaptation, not permission to relax tool semantics.
    """
    def visit(value):
        if isinstance(value, list):
            return [visit(x) for x in value]
        if not isinstance(value, dict):
            return value
        out = {k: visit(v) for k, v in value.items()}
        domain = out.get("enum")
        if isinstance(domain, list) and any(not isinstance(x, str) for x in domain):
            out.pop("enum")
            out["description"] = (str(out.get("description") or "") +
                " Allowed values (validated locally): " + json.dumps(domain) + ".").strip()
        return out
    return visit(tools)


def validate_numeric_enums(schema: dict, value: Any, path: str = "arguments") -> None:
    """Enforce only the enum domains omitted from the provider wire schema."""
    domain = schema.get("enum")
    if isinstance(domain, list) and any(not isinstance(x, str) for x in domain):
        if not any(type(value) is type(x) and value == x for x in domain):
            raise ValueError(f"{path} must be one of {domain}")
    if isinstance(value, dict):
        for name, child in schema.get("properties", {}).items():
            if name in value:
                validate_numeric_enums(child, value[name], f"{path}.{name}")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            validate_numeric_enums(schema["items"], item, f"{path}[{index}]")


def apply_request_policy(request: dict, phase: str, *, selected_route: dict | None = None) -> dict | None:
    """Modify only explicit opt-in calls; never silently downgrade an effort."""
    route = selected_route or route_for_phase(phase)
    if not route:
        # A frozen experiment cannot bypass its model invariant by dropping
        # the policy or constructing an un-routed request.
        from scientific_fig_agent.automation.evolution_constraints import assert_online_model
        try:
            assert_online_model(request.get("model", ""))
        except ValueError as exc:
            raise PolicyError(str(exc)) from exc
        return None
    policy = active_policy()
    from scientific_fig_agent.automation.evolution_constraints import (
        assert_online_model, condition_from_env, validate_policy_condition,
    )
    try:
        condition = condition_from_env()
        if condition and policy:
            validate_policy_condition(policy, condition)
        assert_online_model(route["model"], condition=condition)
    except ValueError as exc:
        raise PolicyError(str(exc)) from exc
    if policy and route.get("escalated") and not policy["routing"]["escalation"]["enabled"]:
        raise PolicyError("selected route requests escalation while strong help is disabled")
    request["model"] = route["model"]
    if "tool_choice" in request and "tool_choice" in route:
        request["tool_choice"] = route["tool_choice"]
    if route["model"].startswith("gemini-") and "tools" in request:
        request["tools"] = gemini_wire_tools(request["tools"])
    if route["reasoning_effort"] != "inherit":
        extra = dict(request.get("extra_body") or {})
        extra.pop("reasoning_effort", None)
        if extra:
            request["extra_body"] = extra
        else:
            request.pop("extra_body", None)
        request["reasoning_effort"] = route["reasoning_effort"]
    if route["model"].startswith(("gpt-5", "gpt-6")):
        request.pop("temperature", None)
        if "max_tokens" in request:
            request["max_completion_tokens"] = request.pop("max_tokens")
    from scientific_fig_agent.automation.evolution_phase_experience import inject_phase_experience
    try:
        inject_phase_experience(request, phase)
    except (ValueError, OSError) as exc:
        raise PolicyError("Phase experience integrity check failed: " + str(exc)) from exc
    _record_request_route(request, phase, route, condition)
    return route


def _record_request_route(request: dict, phase: str, route: dict, condition: dict | None) -> None:
    """Record dispatch intent, not a bill or proof a provider accepted a call.

    No messages, tool arguments, credentials or raw model output are persisted.
    Completed-call counts still come from provider usage ledgers.
    """
    root = os.environ.get("SCIFIG_HARNESS_RUN_DIR")
    if not root:
        return
    import fcntl
    target = Path(root).resolve() / "model_request_audit.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    event = {"schema": "scifig-online-dispatch/v1", "type": "dispatch_intent",
             "time": datetime.now(timezone.utc).isoformat(), "phase": phase,
             "model": request.get("model"), "reasoning_effort": request.get("reasoning_effort", "inherit"),
             "escalated": bool(route.get("escalated")), "escalation_reason": route.get("escalation_reason"),
             "condition_hash": os.environ.get("SCIFIG_EVOLUTION_MODEL_CONDITION_HASH"),
             "condition_kind": condition.get("kind") if condition else None,
             "policy_hash": os.environ.get("SCIFIG_HARNESS_POLICY_HASH"),
             "usage_known": False}
    with target.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def write_provenance(out: Path, policy: Mapping[str, Any], *, source: str | None = None) -> Path:
    """Atomically persist auditable policy provenance in a run directory."""
    p = validate_policy(policy)
    out.mkdir(parents=True, exist_ok=True)
    record = {"schema": "scifig-harness-policy-provenance/v1", "policy": p,
              "policy_id": p["id"], "policy_hash": policy_hash(p), "source": source}
    target = out / "harness_policy.json"
    fd, name = tempfile.mkstemp(prefix=".harness_policy.", suffix=".tmp", dir=out)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(name, target)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return target


def effective_model(policy: Mapping[str, Any], requested: str | None) -> str:
    """Resolve the run-level model without overriding an explicit CLI choice."""
    p = validate_policy(policy)
    return requested or str(p["routing"]["default_model"])


def effective_limits(policy: Mapping[str, Any]) -> dict[str, Any]:
    p = validate_policy(policy)
    return {"minutes": p["budget"]["minutes"], "calls": p["budget"]["model_calls"],
            "attempts": p["budget"]["launches"]}
