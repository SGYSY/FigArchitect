from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageOps

from scientific_fig_agent.api.client import ImageExecutionUncertain, ImageResponseRefused
from scientific_fig_agent.automation.adaptive_sketch_v6 import (
    ContentContractPlanningError, SketchGateRejected, image_execution_failure, select_prompt_sketch,
)
from scientific_fig_agent.automation.delivery_v7 import (
    native_editable_svg,
    substantive_editable_svg,
    package_best_available,
    write_native_svg_fallback,
)
from scientific_fig_agent.automation.execution_limits import (
    ExecutionLimits,
    claim_resume,
    model_call_count,
)
from scientific_fig_agent.automation.sol_figure_agent_v3 import ToolDef
from scientific_fig_agent.automation.contract_drafts import ContractDraftStore, digest as draft_digest, edit_mode
from scientific_fig_agent.automation.visual_asset_identity import (
    canonical_asset_slot, declaration_schema, validate_asset_identities,
)
from scientific_fig_agent.automation.sol_figure_agent_v7 import FidelityRoutedFigureHarness
from scientific_fig_agent.automation.sol_figure_agent_v6 import source_bbox_in_pixels
from scientific_fig_agent.automation.visual_observation_proxy import (
    materialize_visual_observation_proxy,
)
from scientific_fig_agent.layout.semantic_capacity_v8 import (
    repair_component_metadata_containment,
)
from scientific_fig_agent.generation.academic_icon_pool import (
    AcademicIconPool,
    audit_icon_file,
    normalize_icon_key,
)
from scientific_fig_agent.assembly.svg_rasterizer import rasterization_matches
from scientific_fig_agent.automation.candidate_artifacts import (
    CandidateArtifactError, validate_candidate_assets, candidate_restore_payload, restore_candidate_assets,
)


ROOT = Path(__file__).resolve().parents[1]
MANUAL_CHECKPOINT_CONTINUATION_REVISION = "pending-local-repair/v1"


def internal_request_limit_failure(exc: Exception) -> dict[str, Any] | None:
    """Describe a known local request stop without changing its paid attempt.

    Whole-case reserve/window stops have their own evidence and classification.
    This is a diagnostic reference to the original receipt/body/phase, never a
    new request or permission to retry, accept partial JSON, or claim zero cost.
    Missing evidence remains missing for the independent audit to reject.
    """
    from scientific_fig_agent.api.internal_json_transport import InternalJSONLocalLimitError
    if (type(exc) is not InternalJSONLocalLimitError
            or getattr(exc, "_scifig_case_window_exhausted", None) is not None):
        return None
    response = getattr(exc, "_scifig_partial_response", None)
    transport = deepcopy(getattr(response, "_scifig_transport", None))
    return {
        "schema": "scifig-internal-request-limit-failure/v1",
        "reason": "internal_request_limit_failed",
        "failure_class": getattr(exc, "_scifig_output_failure", None),
        "error_type": type(exc).__name__,
        "dispatch_attempted": getattr(exc, "_scifig_dispatch_attempted", None),
        "phase_observation_id": getattr(exc, "_scifig_phase_request_id", None),
        "output_evidence": deepcopy(getattr(exc, "_scifig_json_failure_evidence", None)),
        "transport": transport,
        "request_budget": deepcopy(transport.get("request_budget")) if isinstance(transport, dict) else None,
    }


def source_preflight_failure(exc: Exception) -> dict[str, Any]:
    """Keep a preflight's typed cause instead of inventing a provider outage."""
    from scientific_fig_agent.api.internal_json_transport import (
        InternalJSONCaseBudgetStop, InternalJSONLocalLimitError, InternalJSONOutputError,
    )
    from scientific_fig_agent.automation.evolution_runtime import provider_block_kind

    result = {"phase": "source_preflight", "error_type": type(exc).__name__,
              "detail": f"{type(exc).__name__}: {exc}"}
    if getattr(exc, '_scifig_stream_recovery_child_failure', False):
        result.update(reason='stream_recovery_failed', failure_class='stream_recovery_failed',
            operation_complete=False, execution_status='interrupted', automatic_recovery_pending=False,
            stream_recovery_failure={'error_type': type(exc).__name__,
                'output_failure': getattr(exc, '_scifig_output_failure', None),
                'phase_observation_id': getattr(exc, '_scifig_phase_request_id', None),
                'output_evidence': deepcopy(getattr(exc, '_scifig_json_failure_evidence', None)),
                'detail': str(exc), 'automatic_recovery_pending': False})
        if getattr(exc, 'receipt_path', None) is not None:
            result['recovery_record'] = str(exc.receipt_path)
    elif isinstance(exc, ImageExecutionUncertain):
        failure = image_execution_failure(exc)
        result.update(reason="image_execution_uncertain", failure_class="image_execution_uncertain",
                      phase=failure.get("phase") or "source_preflight",
                      image_execution_failure=failure, operation_complete=False,
                      execution_status="interrupted", automatic_recovery_pending=False)
    elif isinstance(exc, InternalJSONCaseBudgetStop):
        result.update(reason="case_request_budget_reserved", failure_class="request_budget_exhausted",
                      budget_stop=exc.to_record())
    elif isinstance(exc, InternalJSONLocalLimitError):
        window = getattr(exc, "_scifig_case_window_exhausted", None)
        if window is not None:
            result.update(reason="case_request_window_exhausted", failure_class="request_budget_exhausted",
                          request_window_exhaustion=deepcopy(window))
        else:
            result.update(reason="internal_request_limit_failed", failure_class=exc._scifig_output_failure,
                          request_limit_failure=internal_request_limit_failure(exc))
    elif isinstance(exc, InternalJSONOutputError):
        result.update(reason="model_output_failed", failure_class=exc._scifig_output_failure,
                      model_output_failure=deepcopy(getattr(exc, "_scifig_json_failure_evidence", None)
                                                   or getattr(exc, "_scifig_output_evidence", None)))
    elif isinstance(exc, SketchGateRejected):
        result.update(reason="source_gate_rejected", failure_class="source_preflight_quality_gate")
    else:
        # Programming errors may quote provider vocabulary in their arguments.
        # Such a message is not evidence of an account or transport failure.
        programming_error = isinstance(exc, (ValueError, TypeError, KeyError, AttributeError,
                                             AssertionError, NameError))
        blocked = None if programming_error else provider_block_kind(exc)
        if blocked:
            result.update(reason="source_preflight_provider_unavailable", failure_class=blocked)
        else:
            result.update(reason="source_preflight_failed", failure_class="source_preflight_exception",
                          detail=type(exc).__name__)
    return result


def local_repair_resume_evidence(out: Path) -> dict[str, Any] | None:
    """Validate a resumable current render without laundering stale critic evidence.

    A provider can fail after a repair has been rendered and snapshotted but
    before the next critic call completes.  That state is safe to resume at
    ``visual_review``: the current scene/render has its own immutable candidate
    manifest, while the latest critic remains bound to the preceding revision.
    It is not safe to relabel that critic as a review of the new pixels.
    """
    def read(name: str) -> dict[str, Any]:
        value = json.loads((out / name).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("checkpoint object required")
        return value
    try:
        state = read("agent_state.json")
        revision = state.get("revision")
        if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
            return None
        prefix = f"candidates/revision_{revision:03d}"
        native_names = ("scene.json", "figure_contract.json", "final.svg", "final.png", "final.raster.json")
        names = ["agent_state.json", "figure_contract.json", "scene.json", "bounded_repair_v10.json",
                 "final.svg", "final.png", "final.raster.json"]
        names += [f"{prefix}/{name}" for name in ("scene.json", "final.svg", "final.png")]
        files = {}
        for name in names:
            path = out / name
            if not path.is_file() or not path.resolve().is_relative_to(out.resolve()):
                return None
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if (state.get("diagnostics_revision") != revision or not state.get("preview")
                or read("scene.json") != read(f"{prefix}/scene.json")
                or not read("figure_contract.json")
                or files["final.svg"] != files[f"{prefix}/final.svg"]
                or files["final.png"] != files[f"{prefix}/final.png"]):
            return None
        reports = state.get("critic_reports") or []
        critic = reports[-1] if reports else None
        fingerprint = {"sha256": files["final.png"], "size": (out / "final.png").stat().st_size}
        preview = Path(str(state["preview"]))
        if (preview.resolve() != (out / "final.png").resolve() or not preview.is_file()
                or hashlib.sha256(preview.read_bytes()).hexdigest() != fingerprint["sha256"]):
            return None
        if (not isinstance(critic, dict)
                or critic.get("review_mode") != "single_source_conditioned_visual_semantic_acceptance"
                or not rasterization_matches(out / "final.svg", out / "final.png")):
            return None
        critic_revision = critic.get("_revision")
        if not isinstance(critic_revision, int) or isinstance(critic_revision, bool) or critic_revision < 1:
            return None
        current_candidate = out / prefix
        if critic_revision == revision:
            if (critic.get("svg_sha256") != files["final.svg"]
                    or critic.get("png_sha256") != files["final.png"]
                    or ("render_fingerprint" in critic and critic["render_fingerprint"] != fingerprint)):
                return None
            manifest = validate_candidate_assets(out, current_candidate, critic=critic, allow_legacy=False)
            critic_binding = "current_reviewed_candidate"
            resume_phase = "local_repair"
        elif critic_revision < revision:
            # The current revision must be explicitly unreviewed.  Its own
            # manifest proves the new scene and pixels, and the old critic is
            # independently checked against the revision it actually saw.
            if any((current_candidate / name).is_file() for name in ("source_critic.json", "visual_critic.json")):
                return None
            # A newly rendered revision is a complete immutable working
            # snapshot.  Check every native file and its diagnostics before
            # allowing a fresh critic call.
            for name in (*native_names, "diagnostics.json"):
                working = out / name
                saved = current_candidate / name
                if not working.is_file() or not saved.is_file() or working.read_bytes() != saved.read_bytes():
                    return None
                files[f"{prefix}/{name}"] = hashlib.sha256(saved.read_bytes()).hexdigest()
                files[name] = hashlib.sha256(working.read_bytes()).hexdigest()
            manifest = validate_candidate_assets(out, current_candidate, allow_legacy=False)
            reviewed = out / "candidates" / f"revision_{critic_revision:03d}"
            validate_candidate_assets(out, reviewed, critic=critic, allow_legacy=False)
            reviewed_png = reviewed / "final.png"
            prior_fingerprint = {"sha256": hashlib.sha256(reviewed_png.read_bytes()).hexdigest(),
                                 "size": reviewed_png.stat().st_size}
            if (critic.get("svg_sha256") != hashlib.sha256((reviewed / "final.svg").read_bytes()).hexdigest()
                    or critic.get("png_sha256") != prior_fingerprint["sha256"]
                    or ("render_fingerprint" in critic and critic["render_fingerprint"] != prior_fingerprint)):
                return None
            critic_binding = "prior_reviewed_candidate"
            resume_phase = "visual_review"
            for name in ("scene.json", "figure_contract.json", "final.svg", "final.png", "final.raster.json",
                         "diagnostics.json", "candidate_artifacts.json"):
                path = reviewed / name
                if not path.is_file():
                    return None
                files[f"candidates/revision_{critic_revision:03d}/{name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            return None
        # Prove immutable image dependencies for the current render. Working
        # asset files may already contain the next repair and are not evidence.
        for name in [f"{prefix}/candidate_artifacts.json"] + [f"{prefix}/{row['snapshot_path']}" for row in manifest['assets']]:
            files[name] = hashlib.sha256((out/name).read_bytes()).hexdigest()
        return {"state_revision": revision, "candidate_prefix": prefix,
                "resume_phase": resume_phase, "critic_revision": critic_revision,
                "critic_binding": critic_binding,
                "critic_sha256": hashlib.sha256(json.dumps(critic, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "render_fingerprint": fingerprint, "checkpoint_files": files}
    except (OSError, ValueError, TypeError, KeyError):
        return None


def canonicalize_scene_region_ids(scene: dict[str, Any], contract: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Repair spelling aliases only when exact component membership proves a bijection.

    Never infer region identity from labels, visual similarity or coordinates.
    Missing/duplicate components and ambiguous regroupings remain validation errors.
    """
    regions = scene.get("regions") or []
    components = scene.get("components") or []
    expected = contract.get("components") or []
    if not all(isinstance(x, dict) for x in regions + components + expected):
        return scene, {}
    ids = [str(x.get("id") or "") for x in regions]
    wanted = {str(x.get("id") or "") for x in contract.get("regions", [])}
    if set(ids) == wanted or len(ids) != len(set(ids)) or "" in ids:
        return scene, {}
    actual_ids = [str(x.get("id") or "") for x in components]
    expected_ids = [str(x.get("id") or "") for x in expected]
    if (set(actual_ids) != set(expected_ids) or len(actual_ids) != len(set(actual_ids))
            or len(expected_ids) != len(set(expected_ids)) or "" in actual_ids):
        return scene, {}
    owners = {str(x["id"]): str(x.get("region_id") or "") for x in expected}
    mapping: dict[str, str] = {}
    for region in ids:
        targets = {owners[str(x["id"])] for x in components if str(x.get("region_id")) == region}
        if len(targets) != 1:
            return scene, {}
        target = targets.pop()
        if target not in wanted or (region in wanted and target != region):
            return scene, {}
        mapping[region] = target
    if len(set(mapping.values())) != len(mapping) or set(mapping.values()) != wanted:
        return scene, {}
    if any(str(x.get("region_id") or "") not in mapping for x in components):
        return scene, {}
    updated = json.loads(json.dumps(scene))
    for region in updated["regions"]:
        region["id"] = mapping[str(region["id"])]
    for item in updated.get("components", []) + updated.get("elements", []):
        if isinstance(item, dict) and str(item.get("region_id")) in mapping:
            item["region_id"] = mapping[str(item["region_id"])]
    return updated, {key: value for key, value in mapping.items() if key != value}


VISUAL_SLOT_CATEGORIES = {
    "semantic_pictogram",
    "semantic_compound_glyph",
    "scientific_illustration",
    "photo_or_frame",
    "chart",
    "matrix_or_graph",
    "simple_symbol",
}
ICON_LIKE_CATEGORIES = {"semantic_pictogram", "semantic_compound_glyph"}


def icon_generation_category_allowed(slot: dict[str, Any]) -> bool:
    """Execution and validation agree on identity-bearing illustration assets.

    Scientific illustrations are not universally icons: only an explicitly
    whole-token schematic, with no internally editable evidence, qualifies.
    """
    if slot.get("category") in ICON_LIKE_CATEGORIES:
        return True
    return (slot.get("category") == "scientific_illustration"
            and slot.get("read_unit") == "whole_semantic_token"
            and slot.get("encoding_mode") == "schematic_identity"
            and slot.get("human_authoring_route") == "icon_asset_library"
            and slot.get("primitive_feasibility") in {"possible_but_crude", "not_reasonable"}
            and slot.get("internal_parts_individually_editable") is False)


VISUAL_READ_UNITS = {"whole_semantic_token", "internally_readable_structure"}
VISUAL_ENCODING_MODES = {
    "schematic_identity",
    "quantitative_or_topological",
    "literal_media",
    "simple_geometry",
}
VISUAL_SLOT_STRATEGIES = {
    "native_vector",
    "chart_code",
    "image2_icon",
    "source_crop",
}
HUMAN_AUTHORING_ROUTES = {
    "basic_diagram_tool",
    "scientific_plotting_code",
    "icon_asset_library",
    "source_media",
}
PRIMITIVE_FEASIBILITY = {
    "straightforward",
    "possible_but_crude",
    "not_reasonable",
}


def _bbox_iou(left: Any, right: Any) -> float:
    try:
        lx, ly, lw, lh = [float(value) for value in left]
        rx, ry, rw, rh = [float(value) for value in right]
    except (TypeError, ValueError):
        return 0.0
    if min(lw, lh, rw, rh) <= 0:
        return 0.0
    x1, y1 = max(lx, rx), max(ly, ry)
    x2, y2 = min(lx + lw, rx + rw), min(ly + lh, ry + rh)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = lw * lh + rw * rh - intersection
    return intersection / union if union > 0 else 0.0


def validate_visual_representation_contract(
    contract: dict[str, Any], *, prompt_derived_source: bool = False
) -> list[str]:
    """Validate renderer decisions before editable assembly begins.

    The hierarchy alone cannot distinguish a chart from a recognizable pose or
    instrument.  This ledger makes that decision explicit without prescribing
    any case-specific object vocabulary.  It predicts the authoring provenance:
    would a paper author reasonably draw the slot from basic shapes in
    PowerPoint/Figma/draw.io, generate an exact visualization with plotting
    code, retrieve/draw one semantic icon, or preserve source media?
    """
    errors: list[str] = []
    if not str(contract.get("representation_summary") or "").strip():
        errors.append("contract requires a non-empty representation_summary")
    slots = contract.get("visual_slots")
    if not isinstance(slots, list):
        return [*errors, "contract requires visual_slots as a list"]
    components = {
        str(item.get("id")): item
        for item in contract.get("components", [])
        if isinstance(item, dict) and item.get("id")
    }
    regions = {
        str(item.get("id"))
        for item in contract.get("regions", [])
        if isinstance(item, dict) and item.get("id")
    }
    canvas = contract.get("canvas") or {}
    try:
        canvas_w = float(canvas.get("width")); canvas_h = float(canvas.get("height"))
    except (TypeError, ValueError):
        canvas_w = canvas_h = 0.0
    slot_ids: set[str] = set()
    family_style_cues: dict[str, str] = {}
    image2_slots = 0
    for index, slot in enumerate(slots):
        prefix = f"visual_slots[{index}]"
        if not isinstance(slot, dict):
            errors.append(f"{prefix} must be an object")
            continue
        slot_id = str(slot.get("id") or "").strip()
        if not slot_id:
            errors.append(f"{prefix} requires id")
        elif slot_id in slot_ids:
            errors.append(f"duplicate visual slot id: {slot_id}")
        slot_ids.add(slot_id)
        region_id = str(slot.get("region_id") or "")
        component_id = str(slot.get("component_id") or "")
        component = components.get(component_id)
        if region_id not in regions:
            errors.append(f"{prefix} references unknown region_id {region_id!r}")
        if component is None:
            errors.append(f"{prefix} references unknown component_id {component_id!r}")
        elif str(component.get("region_id") or "") != region_id:
            errors.append(f"{prefix} region_id disagrees with its component")
        category = str(slot.get("category") or "")
        strategy = str(slot.get("strategy") or "")
        read_unit = str(slot.get("read_unit") or "")
        encoding_mode = str(slot.get("encoding_mode") or "")
        authoring_route = str(slot.get("human_authoring_route") or "")
        primitive_feasibility = str(slot.get("primitive_feasibility") or "")
        internal_parts_editable = slot.get("internal_parts_individually_editable")
        if category not in VISUAL_SLOT_CATEGORIES:
            errors.append(f"{prefix} has invalid category {category!r}")
        if strategy not in VISUAL_SLOT_STRATEGIES:
            errors.append(f"{prefix} has invalid strategy {strategy!r}")
        if read_unit not in VISUAL_READ_UNITS:
            errors.append(f"{prefix} has invalid read_unit {read_unit!r}")
        if encoding_mode not in VISUAL_ENCODING_MODES:
            errors.append(f"{prefix} has invalid encoding_mode {encoding_mode!r}")
        if authoring_route not in HUMAN_AUTHORING_ROUTES:
            errors.append(f"{prefix} has invalid human_authoring_route {authoring_route!r}")
        if primitive_feasibility not in PRIMITIVE_FEASIBILITY:
            errors.append(f"{prefix} has invalid primitive_feasibility {primitive_feasibility!r}")
        if not isinstance(internal_parts_editable, bool):
            errors.append(f"{prefix} requires internal_parts_individually_editable boolean")
        if not str(slot.get("concept") or "").strip():
            errors.append(f"{prefix} requires a semantic concept")
        if not str(slot.get("decision_basis") or "").strip():
            errors.append(f"{prefix} requires decision_basis")
        bbox = slot.get("bbox")
        try:
            x, y, w, h = [float(value) for value in bbox]
        except (TypeError, ValueError):
            errors.append(f"{prefix} requires bbox [x,y,w,h]")
        else:
            if (w <= 0 or h <= 0 or x < -1 or y < -1
                    or x + w > canvas_w + 1 or y + h > canvas_h + 1):
                errors.append(f"{prefix} bbox is invalid or outside canvas")
        if category in ICON_LIKE_CATEGORIES and read_unit != "whole_semantic_token":
            errors.append(f"{prefix} icon-like category must be read as one whole_semantic_token")
        if category in ICON_LIKE_CATEGORIES and encoding_mode != "schematic_identity":
            errors.append(f"{prefix} icon-like category must encode schematic_identity")
        if category in ICON_LIKE_CATEGORIES and internal_parts_editable is True:
            errors.append(
                f"{prefix} icon-like category conflicts with individually editable internal parts; "
                "use matrix_or_graph, chart, or native primitives instead"
            )
        if category in ICON_LIKE_CATEGORIES and authoring_route != "icon_asset_library":
            errors.append(f"{prefix} icon-like visual must use human_authoring_route icon_asset_library")
        if category in ICON_LIKE_CATEGORIES and primitive_feasibility == "straightforward":
            errors.append(
                f"{prefix} is marked straightforward in basic primitives and therefore should not be icon-like"
            )
        if (
            category == "matrix_or_graph"
            and (
                read_unit == "whole_semantic_token"
                or internal_parts_editable is False
                or encoding_mode != "quantitative_or_topological"
            )
        ):
            errors.append(
                f"{prefix} is schematic/whole-token rather than an analytically readable matrix/graph; "
                "route it as semantic_compound_glyph"
            )
        if category == "chart" and encoding_mode != "quantitative_or_topological":
            errors.append(f"{prefix} chart must encode quantitative_or_topological information")
        if category in {"chart", "matrix_or_graph"} and authoring_route == "icon_asset_library":
            errors.append(
                f"{prefix} analytically readable chart/matrix/graph cannot use icon_asset_library"
            )
        if strategy == "native_vector" and primitive_feasibility != "straightforward":
            errors.append(
                f"{prefix} may use native_vector only when basic diagram-tool construction is straightforward"
            )
        if strategy == "chart_code" and authoring_route != "scientific_plotting_code":
            errors.append(f"{prefix} chart_code requires human_authoring_route scientific_plotting_code")
        if strategy == "image2_icon" and authoring_route != "icon_asset_library":
            errors.append(f"{prefix} image2_icon requires human_authoring_route icon_asset_library")
        if strategy == "image2_icon" and not icon_generation_category_allowed(slot):
            errors.append(f"{prefix} image2_icon is not executable for this category/read-unit; "
                          "use a whole-token schematic icon or a non-icon authoring strategy")
        if strategy == "source_crop" and authoring_route not in {"icon_asset_library", "source_media"}:
            errors.append(
                f"{prefix} source_crop requires icon_asset_library or source_media authoring provenance"
            )
        if strategy == "source_crop":
            reference_crop = slot.get("reference_crop_bbox")
            if not isinstance(reference_crop, list) or len(reference_crop) != 4:
                errors.append(
                    f"{prefix} source_crop requires an exact reference_crop_bbox [x,y,w,h]"
                )
        if category in ICON_LIKE_CATEGORIES and strategy not in {"image2_icon", "source_crop"}:
            errors.append(
                f"{prefix} icon-like visual must use image2_icon or source_crop; "
                "a recognizable semantic token may not be approximated by ad-hoc primitives"
            )
        if category in ICON_LIKE_CATEGORIES or strategy == "image2_icon":
            if not str(slot.get("family_key") or "").strip():
                errors.append(f"{prefix} icon-like visual requires family_key")
            if not str(slot.get("variant_key") or "").strip():
                errors.append(f"{prefix} icon-like visual requires variant_key")
            family = str(slot.get("family_key") or "").strip()
            cues = str(slot.get("family_style_cues") or "").strip()
            if not cues:
                errors.append(f"{prefix} icon-like visual requires family_style_cues")
            elif family and family in family_style_cues and family_style_cues[family] != cues:
                errors.append(f"{prefix} has inconsistent family_style_cues for family {family!r}")
            elif family:
                family_style_cues[family] = cues
        if prompt_derived_source and category in ICON_LIKE_CATEGORIES and strategy == "source_crop":
            errors.append(
                f"{prefix} is a prompt-derived icon-like visual and must use image2_icon; "
                "do not bake pixels from an AI sketch back into the editable delivery"
            )
        if strategy == "image2_icon":
            image2_slots += 1
            if component and component.get("render_strategy") not in {"image2_icon", "hybrid"}:
                errors.append(f"{prefix} requires component render_strategy image2_icon or hybrid")
        if strategy == "source_crop" and component and component.get("render_strategy") not in {"uploaded_photo", "hybrid"}:
            errors.append(f"{prefix} requires component render_strategy uploaded_photo or hybrid")
    if image2_slots and not [item for item in contract.get("asset_queries", []) if str(item).strip()]:
        errors.append("image2_icon visual slots require non-empty asset_queries")
    errors.extend(validate_asset_identities(contract))
    return errors



def visual_representation_repair_guidance(contract: dict[str, Any], errors: list[str],
                                         *, prompt_derived_source: bool = False) -> dict[str, Any]:
    """Explain joint constraints without choosing or applying a scientific edit."""
    import re
    indices = sorted({int(index) for error in errors
                      for index in re.findall(r"visual_slots\[(\d+)\]", error)})
    return {
        "instruction": (
            "Repair each affected slot as a coherent field combination, not by changing category alone. "
            "Choose only the combination matching the source's scientific meaning; do not relabel evidence "
            "merely to pass validation. Preserve IDs, geometry and topology. Inspect the associated component "
            "and patch its render_strategy when the chosen asset route requires it. "
            "These are alternatives, not automatic replacements; all validation still applies."
        ),
        "joint_fields": ["category", "strategy", "read_unit", "encoding_mode", "human_authoring_route",
                         "primitive_feasibility", "internal_parts_individually_editable"],
        "affected_slot_paths": [f"/visual_slots/{index}" for index in indices],
        "prompt_derived_source": prompt_derived_source,
        "allowed_combinations": [
            {"meaning": "Whole schematic identity, not literal media or individually editable data",
             "fields": {"category": ["semantic_pictogram", "semantic_compound_glyph", "scientific_illustration"],
                        "strategy": "image2_icon", "read_unit": "whole_semantic_token",
                        "encoding_mode": "schematic_identity", "human_authoring_route": "icon_asset_library",
                        "primitive_feasibility": ["possible_but_crude", "not_reasonable"],
                        "internal_parts_individually_editable": False},
             "also_required": "family_key, variant_key, consistent family_style_cues, asset_queries; component render_strategy=image2_icon or hybrid"},
            {"meaning": "Actual internally readable matrix/graph; simple native geometry",
             "fields": {"category": "matrix_or_graph", "strategy": "native_vector",
                        "read_unit": "internally_readable_structure", "encoding_mode": "quantitative_or_topological",
                        "human_authoring_route": "basic_diagram_tool", "primitive_feasibility": "straightforward",
                        "internal_parts_individually_editable": True}},
            {"meaning": "Simple editable geometric symbol, not a complex semantic pictogram",
             "fields": {"category": "simple_symbol", "strategy": "native_vector",
                        "read_unit": "whole_semantic_token", "encoding_mode": "simple_geometry",
                        "human_authoring_route": "basic_diagram_tool", "primitive_feasibility": "straightforward",
                        "internal_parts_individually_editable": True}},
            {"meaning": "Preserve permitted literal source media; never use a whole-figure raster shortcut",
             "fields": {"category": ["photo_or_frame", "scientific_illustration"], "strategy": "source_crop",
                        "read_unit": "whole_semantic_token", "encoding_mode": "literal_media",
                        "human_authoring_route": "source_media", "primitive_feasibility": "not_reasonable",
                        "internal_parts_individually_editable": False},
             "also_required": "Exact reference_crop_bbox and source provenance; component render_strategy=uploaded_photo or hybrid. Prompt-derived icon-like visuals must use image2_icon instead."},
        ],
    }


def latest_source_crop_writes(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The append order records physical writes to each run-local asset path.

    Keep every historical row on disk. Repeated crops can replace one path,
    including with another asset/slot identity; only the last write describes
    its current pixels. Timestamps are neither required nor used for ordering.
    """
    latest = {}
    for record in records:
        if isinstance(record, dict):
            path = str(record.get("scene_src") or "").lstrip("./")
            if path:
                latest.pop(path, None)
                latest[path] = record
    return latest


def validate_scene_visual_slot_bindings(
    contract: dict[str, Any],
    scene: dict[str, Any],
    *,
    run_dir: Path,
    icon_candidates: list[dict[str, Any]] | None = None,
    source_crops: list[dict[str, Any]] | None = None,
    expected_asset_hashes: dict[str, str] | None = None,
) -> list[str]:
    """Require every raster-backed visual decision to land in one exact asset.

    The representation ledger previously decided *what* should be an icon, but
    SceneSpec could still silently replace that slot with text, emoji, or an
    ad-hoc pile of primitives.  This validator closes that gap: a source_crop or
    image2_icon slot must be bound to one image element, and that element must
    name the audited run-local asset that produced it.
    """
    errors: list[str] = []
    slots = {
        str(item.get("id")): item
        for item in contract.get("visual_slots", []) or []
        if isinstance(item, dict) and item.get("id")
    }
    required = {
        slot_id: slot
        for slot_id, slot in slots.items()
        if str(slot.get("strategy") or "") in {"image2_icon", "source_crop"}
    }
    elements = [
        item for item in scene.get("elements", []) or [] if isinstance(item, dict)
    ]
    for element in elements:
        bound_slot = str(element.get("visual_slot_id") or "").strip()
        if bound_slot and bound_slot not in slots:
            errors.append(
                f"element {element.get('id')!r} references unknown visual_slot_id {bound_slot!r}"
            )
        if bound_slot and element.get("type") != "image":
            errors.append(
                f"visual slot {bound_slot!r} is attached to non-image element {element.get('id')!r}"
            )

    icon_records = [item for item in (icon_candidates or []) if isinstance(item, dict)]
    crop_records = latest_source_crop_writes(source_crops or [])
    for slot_id, slot in required.items():
        matches = [
            item for item in elements
            if item.get("type") == "image"
            and str(item.get("visual_slot_id") or "").strip() == slot_id
        ]
        if len(matches) != 1:
            errors.append(
                f"visual slot {slot_id!r} requires exactly one bound image element; found {len(matches)}"
            )
            continue
        element = matches[0]
        if str(element.get("region_id") or "") != str(slot.get("region_id") or ""):
            errors.append(f"visual slot {slot_id!r} image is in the wrong region")
        if str(element.get("component_id") or "") != str(slot.get("component_id") or ""):
            errors.append(f"visual slot {slot_id!r} image is in the wrong component")
        asset_id = str(element.get("asset_id") or "").strip()
        src = str(element.get("src") or "").strip().lstrip("./")
        if not asset_id:
            errors.append(f"visual slot {slot_id!r} image requires asset_id")
        if not src:
            errors.append(f"visual slot {slot_id!r} image requires src")
        elif not (run_dir / src).is_file():
            errors.append(f"visual slot {slot_id!r} source does not exist: {src}")
        # Older/partially recovered SceneSpec payloads sometimes use the
        # JSON-schema aliases ``width``/``height`` or omit image dimensions
        # even though the contract has an authoritative visual-slot bbox.
        # Treating an omitted ``w`` as zero caused valid source-crop slots to
        # enter an inspect-only loop (the Blog-17 recovery case).  Prefer the
        # explicit scene dimensions, then aliases, then the contract bbox;
        # this is only a recognizability fallback and does not rewrite scene
        # geometry.
        bbox = slot.get("bbox") or slot.get("reference_crop_bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            bbox = None

        def _displayed_dimension(primary: str, alias: str, index: int) -> float:
            for value in (element.get(primary), element.get(alias)):
                try:
                    parsed = float(value)
                except (TypeError, ValueError):
                    continue
                if parsed > 0:
                    return parsed
            if bbox is not None:
                try:
                    parsed = float(bbox[index])
                    if parsed > 0:
                        return parsed
                except (TypeError, ValueError):
                    pass
            return 0.0

        displayed_w = _displayed_dimension("w", "width", 2)
        displayed_h = _displayed_dimension("h", "height", 3)
        if min(displayed_w, displayed_h) < 12:
            errors.append(f"visual slot {slot_id!r} is too small to remain recognizable")

        strategy = str(slot.get("strategy") or "")
        if strategy == "image2_icon":
            record_matches = [
                item for item in icon_records
                if (str(item.get("visual_slot_id") or "") == slot_id
                    or (bool(slot.get("family_key") and slot.get("variant_key"))
                        and normalize_icon_key(str(item.get("family_key") or "")) == normalize_icon_key(str(slot["family_key"]))
                        and normalize_icon_key(str(item.get("variant_key") or "")) == normalize_icon_key(str(slot["variant_key"]))))
                and str(item.get("asset_id") or "") == asset_id
                and str(item.get("scene_src") or "").lstrip("./") == src
                and str(item.get("status") or "") in {"generated_candidate", "reused_approved_pool"}
                and (expected_asset_hashes is None or slot_id not in expected_asset_hashes
                     or item.get("asset_request_sha256") == expected_asset_hashes[slot_id])
            ]
            # Several slots can legitimately record one identical local asset.
            # Identity is the exact asset_id + path, not the number of ledger rows.
            if not record_matches:
                errors.append(
                    f"visual slot {slot_id!r} must use its exact generated or approved-pool icon asset"
                )
        else:
            record_matches = [
                item for item in [crop_records.get(src, {})]
                if str(item.get("visual_slot_id") or "") == slot_id
                and str(item.get("asset_id") or "") == asset_id
                and str(item.get("scene_src") or "").lstrip("./") == src
                and _bbox_iou(item.get("source_bbox"), source_bbox_in_pixels(
                    slot.get("reference_crop_bbox"), item.get("source_size"))) >= 0.45
            ]
            if len(record_matches) != 1:
                errors.append(
                    f"visual slot {slot_id!r} must use the exact source crop extracted for that slot"
                )
    return errors


def compact_diagnostic_text_overlaps(
    scene: dict[str, Any], diagnostics: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Resolve only safe text-box overlap invariants without changing content.

    Model-authored regional repairs sometimes leave a few pixels of overlap
    between otherwise correct native text boxes.  Reopening the region is both
    expensive and empirically regression-prone.  This bounded last-mile pass
    preserves text, font size, x/width, parent assignment and topology; it only
    tightens overly tall layout boxes around their existing center line.
    """
    value = json.loads(json.dumps(scene))
    elements = {
        str(item.get("id")): item
        for item in value.get("elements", [])
        if isinstance(item, dict)
    }
    actions: list[dict[str, Any]] = []
    affected: set[str] = set()
    for issue in diagnostics.get("issues", []) or []:
        if not isinstance(issue, dict) or issue.get("severity") != "error":
            continue
        if issue.get("code") != "text_text_overlap":
            continue
        affected.update(str(item) for item in issue.get("ids", []) if item)

    for element_id in sorted(affected):
        element = elements.get(element_id)
        if not element or element.get("type") != "text":
            continue
        try:
            old_y = float(element.get("y"))
            old_h = float(element.get("h"))
            font_size = float(element.get("fontSize") or 11)
        except (TypeError, ValueError):
            continue
        # 1.25 em remains a conservative native text line box.  Centering the
        # new box leaves the visible baseline essentially unchanged.
        new_h = round(min(old_h, max(12.0, font_size * 1.25)), 2)
        if new_h >= old_h - 0.25:
            continue
        new_y = round(old_y + (old_h - new_h) / 2.0, 2)
        element["y"] = new_y
        element["h"] = new_h
        actions.append({
            "action": "compact_native_text_layout_box",
            "element_id": element_id,
            "before": {"y": old_y, "h": old_h},
            "after": {"y": new_y, "h": new_h},
            "preserved": ["text", "fontSize", "x", "w", "region_id", "component_id"],
        })
    return value, actions


def remove_exact_duplicate_text(
    scene: dict[str, Any], diagnostics: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Remove only visually redundant text atoms implicated by diagnostics.

    The model can emit the same label twice at the same coordinates, usually
    once as an early title placeholder and once as the final visible label.
    Keeping the higher-z atom preserves the pixels and semantics while
    removing a false overlap that would otherwise trigger another model pass.
    """
    value = json.loads(json.dumps(scene))
    elements = {
        str(item.get("id")): item
        for item in value.get("elements", [])
        if isinstance(item, dict)
    }
    remove_ids: set[str] = set()
    actions: list[dict[str, Any]] = []
    for issue in diagnostics.get("issues", []) or []:
        if not isinstance(issue, dict) or issue.get("severity") != "error":
            continue
        if issue.get("code") != "text_text_overlap":
            continue
        ids = [str(item) for item in issue.get("ids", []) if item]
        if len(ids) != 2:
            continue
        first, second = (elements.get(ids[0]), elements.get(ids[1]))
        if not first or not second or first.get("type") != "text" or second.get("type") != "text":
            continue
        normalize = lambda item: " ".join(str(item.get("text") or "").split()).casefold()
        if not normalize(first) or normalize(first) != normalize(second):
            continue
        if str(first.get("component_id") or "") != str(second.get("component_id") or ""):
            continue
        try:
            a = [float(first.get(key) or 0) for key in ("x", "y", "w", "h")]
            b = [float(second.get(key) or 0) for key in ("x", "y", "w", "h")]
        except (TypeError, ValueError):
            continue
        # Similar text in another location may be an intentional repeated label.
        if max(abs(a[index] - b[index]) for index in range(4)) > 3.0:
            continue
        keep, drop = sorted(
            (first, second),
            key=lambda item: (float(item.get("z") or 0), str(item.get("id") or "")),
            reverse=True,
        )
        drop_id = str(drop.get("id"))
        if drop_id in remove_ids:
            continue
        # Preserve non-visual semantic classification required by the native
        # schema (for example the sole title role) on the visible atom.
        for key in ("role", "text_role"):
            if not keep.get(key) and drop.get(key):
                keep[key] = drop[key]
        if "title" in drop_id.casefold() and "title" not in str(keep.get("id") or "").casefold():
            # The canonical scene schema identifies the native title by ID.
            # Carry that non-visual identity onto the surviving visible atom.
            keep["id"] = f"{keep.get('id')}_title"
        remove_ids.add(drop_id)
        actions.append({
            "action": "remove_exact_duplicate_text_atom",
            "removed_element_id": drop_id,
            "kept_element_id": str(keep.get("id")),
            "preserved": ["visible_text", "placement", "component_id", "topology"],
        })
    if remove_ids:
        value["elements"] = [
            item for item in value.get("elements", [])
            if not isinstance(item, dict) or str(item.get("id")) not in remove_ids
        ]
    return value, actions


def expand_diagnostic_component_metadata(
    scene: dict[str, Any], diagnostics: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Expand only parent metadata named by containment diagnostics.

    Unlike a general component repack, this operation considers only the
    already-rendered atoms explicitly reported outside their logical parent.
    It refuses any atom that actually escapes the first-level region.
    """
    value = json.loads(json.dumps(scene))
    regions = {
        str(item.get("id")): item for item in value.get("regions", [])
        if isinstance(item, dict)
    }
    components = {
        str(item.get("id")): item for item in value.get("components", [])
        if isinstance(item, dict)
    }
    elements = {
        str(item.get("id")): item for item in value.get("elements", [])
        if isinstance(item, dict)
    }
    canvas = value.get("canvas") if isinstance(value.get("canvas"), dict) else {}
    try:
        canvas_width = float(canvas.get("width") or 0)
        canvas_height = float(canvas.get("height") or 0)
    except (TypeError, ValueError):
        canvas_width = canvas_height = 0.0
    flagged: dict[str, list[dict[str, Any]]] = {}
    for issue in diagnostics.get("issues", []) or []:
        if not isinstance(issue, dict) or issue.get("severity") != "error":
            continue
        if issue.get("code") != "element_escapes_component":
            continue
        cid = str(issue.get("component_id") or "")
        element = elements.get(str(issue.get("id") or ""))
        if cid and element:
            flagged.setdefault(cid, []).append(element)

    actions: list[dict[str, Any]] = []
    for cid, children in flagged.items():
        component = components.get(cid)
        if not component:
            continue
        region = regions.get(str(component.get("region_id") or ""))
        try:
            old = [float(item) for item in component.get("bbox", [])]
            rb = [float(item) for item in (region or {}).get("bbox", [])]
        except (TypeError, ValueError):
            continue
        if len(old) != 4 or len(rb) != 4:
            continue
        boxes: list[list[float]] = []
        for child in children:
            try:
                box = [float(child.get(key) or 0) for key in ("x", "y", "w", "h")]
            except (TypeError, ValueError):
                continue
            if box[2] <= 0 or box[3] <= 0:
                continue
            if (
                box[0] < 0 or box[1] < 0
                or box[0] + box[2] > canvas_width
                or box[1] + box[3] > canvas_height
            ):
                boxes = []
                break
            boxes.append(box)
        if not boxes:
            continue
        region_new = [
            round(min([rb[0], *(box[0] for box in boxes)]), 2),
            round(min([rb[1], *(box[1] for box in boxes)]), 2),
            0.0,
            0.0,
        ]
        region_x2 = max([rb[0] + rb[2], *(box[0] + box[2] for box in boxes)])
        region_y2 = max([rb[1] + rb[3], *(box[1] + box[3] for box in boxes)])
        region_new[2] = round(region_x2 - region_new[0], 2)
        region_new[3] = round(region_y2 - region_new[1], 2)
        if region_new != rb and region is not None:
            region["bbox"] = region_new
            actions.append({
                "action": "expand_diagnostic_region_metadata",
                "region_id": str(component.get("region_id") or ""),
                "old_bbox": rb,
                "new_bbox": region_new,
                "element_ids": [str(item.get("id")) for item in children],
            })
        x1 = min([old[0], *(box[0] for box in boxes)])
        y1 = min([old[1], *(box[1] for box in boxes)])
        x2 = max([old[0] + old[2], *(box[0] + box[2] for box in boxes)])
        y2 = max([old[1] + old[3], *(box[1] + box[3] for box in boxes)])
        new = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
        if new == old:
            continue
        component["bbox"] = new
        actions.append({
            "action": "expand_diagnostic_component_metadata",
            "component_id": cid,
            "region_id": str(component.get("region_id") or ""),
            "old_bbox": old,
            "new_bbox": new,
            "element_ids": [str(item.get("id")) for item in children],
        })
    return value, actions


SOURCE_FIRST_CRITIC_SYSTEM = r"""
You are the single independent acceptance-and-repair critic for an editable reconstruction of an authoritative source
image. The source image always controls geometry, hierarchy, topology, local visual identity, and style. When the user
message explicitly includes a PROMPT-DERIVED SEMANTIC AUTHORITY, use that text only to check scientific entities,
relations, exact terminology, accuracy, and completeness; never let it redesign the source geometry. Without such a
semantic authority, the source image is the complete specification. Do not reward extra decoration.

Check, in this order: (1) first-level narrative regions and reading order, (2) second-level component identity and
parent assignment, (3) branch/parallel/feedback topology and arrow direction, (4) visible labels and symbols,
(5) photo/chart/local-visual slot identity, (6) containment, clipping and legibility, and (7) source style fidelity.
Native editable text, charts and connectors are required, but a different valid SVG implementation is not an error.
Audit each slot's human_authoring_route with this counterfactual: would a careful paper author reasonably construct the
visual from regular shapes in PowerPoint, Figma, or draw.io? If yes, native vector is appropriate. If no, and the internal
values/connectivity are not evidence, it is an icon/compound glyph and must not be approximated by ad-hoc primitives. If
the exact internal values or topology are evidence, it belongs to plotting/chart code instead of an icon. Organic
silhouettes, irregular identity-bearing pictograms, and compact semantic thumbnails are strong icon signals.
Implementation equivalence does not excuse replacing a coherent recognizable pictogram (pose, person, robot, device,
organism, instrument or other identity-bearing silhouette) with visibly crude circles, lines or polygons. The same rule
applies to a repeated compound glyph such as a compact memory item, class prototype, or state thumbnail when it is read
as one semantic token: its internal decorative marks do not turn it into an analytic chart. Conversely, keep a graph,
matrix, or chart native when readers must inspect its individual values, nodes, edges, or labels. Compare the saved
visual_slots ledger with the final render. If the ledger chose the wrong renderer, report a contract-level
representation_choice_mismatch. If the renderer was correct but the scene omitted/degraded the asset, report a
scene-level visual_slot_realization_mismatch.

For every run-generated icon candidate shown in the icon audit sheet, return a local asset review. Approve it only when
the concept is correct, its silhouette or compound visual remains recognizable at the small preview, it matches other
members of the named family, it has no text/tile/background, and the final scene uses it in the intended slot. A figure
may fail elsewhere while a locally correct icon is approved for reuse; never approve an icon merely because the overall
figure is attractive.

Classify the root cause. Use "contract" only when component grouping, parent assignment, relation endpoints, region
ordering or component identity must change. Use "scene" for geometry, text fitting, styling, asset choice, or atom-level
connector rendering under an otherwise correct plan. Localize every issue to the smallest first-level region.

Return only JSON:
{"accepted":boolean,"score":0..100,"root_error_level":"none"|"scene"|"contract"|"mixed",
"failing_regions":[{"region_id":string,"component_ids":[string],"severity":"blocking"|"major"|"minor",
"failure_level":"scene"|"contract","failure_types":[string],"evidence":string,"repair_scope":string}],
"visual_slot_reviews":[{"visual_slot_id":string,"asset_id":string,"approved_as_local_asset":boolean,
"semantic_match":0..100,"small_size_legibility":0..100,"family_consistency":0..100,"reason":string}],
"source_fidelity_notes":[string],"reason":string}
"""


SOURCE_FIRST_RUNTIME_GUIDANCE = r"""
SOURCE-FIRST BOUNDED ASSEMBLY
- The attached source image is the sole visual authority. Reconstruct it; do not redesign it from the original prompt.
- Produce one hierarchical Assembly Contract: 2-7 first-level narrative regions, each with 1-6 compound components.
- Before saving that Contract, enumerate a visual_slots representation ledger. For each meaningful local visual choose
  native_vector, chart_code, image2_icon, or source_crop and record the reason. Decide by visual reading function, not by
  object vocabulary. First predict its human authoring provenance: basic diagram tool, scientific plotting code, icon
  asset library, or source media. Ask whether a careful paper author would reasonably build it from regular shapes in
  PowerPoint/Figma/draw.io. If not, do not force it into ad-hoc primitives. Then ask whether the local visual is read as
  one whole semantic token or whether readers must
  inspect its individual nodes, values, edges, labels, or subparts. Record encoding_mode explicitly: schematic_identity
  means approximate internal marks communicate a concept; quantitative_or_topological means their exact values or
  connectivity carry scientific evidence. A small repeated compound thumbnail whose internal
  marks are unlabeled and not individually edited is a semantic_compound_glyph, even if it contains dots, cards, curves,
  or mini graphs. It uses image2_icon/source_crop just like an identity-bearing pose or object pictogram. A real chart,
  matrix, or graph with analytically meaningful internal structure remains native/chart code. Ordinary arrows, brackets,
  boxes, tokens, and simple symbols remain native. For prompt-derived sketches, icon-like visuals must use a generated
  and reviewed Image2 asset; do not crop AI-sketch pixels back into the editable delivery. Reserve source_crop for
  user/reference-image local imagery or identity that must be copied exactly.
- Every icon-like visual records family_key plus variant_key. family_key names the shared visual grammar; variant_key
  names the semantic member. Also record one identical family_style_cues string for every member of that family. Repeated
  instances of one member reuse one variant asset; distinct semantic members receive distinct variant slots unless the
  source truly reads the whole group as one inseparable token. Search the approved pool for that exact family/variant
  before generation, and generate only a missing member.
- A visual slot is a placement, not a new asset identity. To reuse the same scientific entity and appearance at multiple
  placements, explicitly declare visual_asset_identities and each placement's asset_identity_ref. Record a canonical
  source slot, all member slots, scientific_identity, shared_appearance_basis and source_compatibility_basis. Preserve
  each placement's original concept, crop, role and geometry. Family/variant equality alone is not scientific identity.
  These are operator/model assertions for the source critic, not verified scientific facts or visual approval.
- Text, charts, connectors and ordinary diagram primitives remain native and editable. Use source crops only for
  identity-bearing photos or irreducible scientific imagery, never for labels, cards, arrows or whole panels.
- Treat local visual identity as an asset-routing decision. When the source contains a complex repeated object, texture,
  photograph, scientific map, or icon that native primitives cannot reproduce faithfully, crop that local source slot
  and keep its labels, borders, captions, and connectors native. If no usable source slot exists, generate only the
  missing local icon with the image tool. Never substitute a generic shape for a critic-identified identity-bearing asset.
- The runtime permits one ordinary model-authored repair and an evidence-gated second repair. If the critic identifies
  a scene-level error, patch or rebuild only the named region. If it identifies a contract-level error, replace only
  that parent region's component assembly.
- Do not add optional decoration. A third critic pass is terminal; the second may open one evidence-gated final repair.
"""


def sketch_handoff_guidance(payload):
    handoff = payload.get('_sketch_svg_handoff')
    if not isinstance(handoff, dict) or not (handoff.get('svg_corrections') or handoff.get('uncertain_findings') or handoff.get('known_findings')):
        return ''
    return ('\nPROMPT-DERIVED SKETCH RECONSTRUCTION NOTES: The sketch is a layout reference, '
            'not authority for known transcription mistakes. Apply the listed contract-grounded label '
            'corrections in native SVG text. Uncertain findings are hypotheses, not established errors: '
            'resolve them against the supplied scientific contract, preserve the composition, and record '
            'unresolved ambiguity for review. Do not invent new science. Do not penalize a listed '
            'contract-grounded spelling correction as source infidelity. The scientific contract takes '
            'precedence over prompt-derived sketch content, topology, and affected local geometry. '
            'Known findings are review diagnoses to address against that contract, not permission to '
            'invent facts. Repair labels, values, connections and local assets in SVG where possible; '
            'preserve unaffected layout and style. Do not reproduce diagnosed mistakes for source fidelity '
            'or stop solely because quality findings remain. Within the existing budget, repair, render, '
            'and recheck; then deliver any valid SVG with remaining issues explicitly recorded. '
            'The critic must check these obligations against the final figure and must not penalize '
            'contract-grounded corrections as source infidelity.\n' + json.dumps(handoff, ensure_ascii=False))


def source_normalized_payload(
    payload: dict[str, Any],
    source: Path,
    *,
    prompt_semantic_authority: bool = False,
) -> dict[str, Any]:
    """Normalize all downstream work around an authoritative image.

    A true reference image is authoritative for both content and presentation.
    A prompt-derived sketch is authoritative for presentation, while the saved
    prompt remains a non-geometric semantic completeness source.
    """
    original = {
        "input_mode": payload.get("input_mode") or "prompt",
        "title": payload.get("title"),
        "prompt": payload.get("prompt") or payload.get("figure_description"),
        "required_regions": payload.get("required_regions") or [],
    }
    normalized = dict(payload)
    normalized["source_first_provenance"] = original
    normalized["source_authority_mode"] = (
        "geometry_style_plus_prompt_semantics"
        if prompt_semantic_authority and str(original["input_mode"]) == "prompt"
        else "sole_visual_source"
    )
    normalized["input_mode"] = "reference_image"
    if normalized["source_authority_mode"] == "geometry_style_plus_prompt_semantics":
        normalized["prompt"] = (
            "Faithfully reconstruct the attached authoritative sketch as a publication-ready editable SVG and PPT. "
            "Preserve its hierarchy, component identities, topology, geometry, local visual slots, and style. "
            "Use the saved provenance prompt only to recover required scientific entities, relations, exact terminology, "
            "accuracy, and completeness inside that fixed visual structure; do not redesign the composition."
        )
    else:
        normalized["prompt"] = (
            "Faithfully reconstruct the attached authoritative source image as a publication-ready editable SVG and PPT. "
            "Preserve its visible hierarchy, component identities, text, topology, geometry, local visual slots, and style. "
            "Do not add content that is absent from the source."
        )
    normalized["prompt"] += sketch_handoff_guidance(normalized)
    normalized["figure_description"] = normalized["prompt"]
    normalized["required_regions"] = []
    normalized["source_image"] = str(source.resolve())
    return normalized


class SourceFirstBoundedFigureHarness(FidelityRoutedFigureHarness):
    """A bounded source-to-editable-figure harness.

    V10 intentionally removes V8's separate coverage critic, V9 StyleSpec,
    and the final independent acceptance call. One source-conditioned critic
    type is both the repair gate and final strict verdict. Deterministic rendering,
    diagnostics, fidelity checks and export remain code-owned.
    """

    AUTO_PHASES = {"render", "visual_review", "export", "finish"}
    # Historical V8 trajectories show a large first-repair gain (+9.94 critic
    # points on average) and a small/noisy second-repair gain (+1.56 versus
    # the prior durable best).  Therefore repair one is unconditional while
    # repair two is evidence-gated; a third model repair is never allowed.
    MAX_MODEL_REPAIRS = 2
    MAX_CRITIC_PASSES = 3
    MUTATING_REPAIR_TOOLS = {
        "repair_visual_assets",
        "patch_scene",
        "rebuild_components",
        "reflow_components",
        "replace_region_assembly",
    }

    def __init__(self, **kwargs: Any) -> None:
        from scientific_fig_agent.automation.evolution_runtime import active_policy
        policy = active_policy()
        self._contract_edit_mode = edit_mode() if policy else "replace_only"
        # Asset routes are already decided by the accepted contract. Executing
        # them does not need another model decision; 0 preserves legacy replay.
        self._auto_prepare_visual_assets = os.environ.get("SCIFIG_AUTO_PREPARE_VISUAL_ASSETS", "1") != "0"
        if self._auto_prepare_visual_assets:
            self.AUTO_PHASES = {*self.AUTO_PHASES, "assets_and_build"}
        if policy:
            self.MAX_MODEL_REPAIRS = policy["repair"]["max_model_repairs"]
            self.MAX_CRITIC_PASSES = self.MAX_MODEL_REPAIRS + 1
        run_dir = Path(kwargs["run_dir"])
        source = Path(kwargs["sketch"]) if kwargs.get("sketch") else None
        payload = dict(kwargs.get("input_payload") or {})
        self.source_authority_mode = str(payload.get("source_authority_mode") or "sole_visual_source")
        self.visual_observation_proxy, self.visual_observation_manifest = (
            materialize_visual_observation_proxy(source, run_dir)
        )
        self.budget_path = run_dir / "bounded_repair_v10.json"
        self.first_render_dir = run_dir / "first_render"
        super().__init__(**kwargs)
        self.icon_pool = AcademicIconPool(ROOT / "data" / "generated_icon_pool")
        if self.icon_pool.isolated:
            # Raw directory search would bypass family/variant QA and expose
            # legacy screenshot assets. Strict reuse goes via generate_icon.
            self.backend.state.asset_roots = []
        self.icon_candidates_path = self.run_dir / "icon_candidates_v10.json"
        self.icon_pool_feedback_path = self.run_dir / "icon_pool_feedback_v10.json"
        self.slot_binding_path = self.run_dir / "visual_slot_bindings_v10.json"
        self._migrate_legacy_visual_slots()
        self._migrate_legacy_scene_slot_bindings()
        self._budget = self._load_budget()
        manifest = json.loads(self.routing_path.read_text(encoding="utf-8"))
        manifest.update({
            "schema": "scientific_figure_model_routing/v10-source-first-bounded",
                "source_first": {
                "authoritative_source": str(source.resolve()) if source else None,
                "prompt_after_source_selection": (
                    "semantic_authority_only" if self.source_authority_mode == "geometry_style_plus_prompt_semantics"
                    else "provenance_only"
                ),
                "style_spec": False,
                "separate_semantic_or_formula_critic": False,
                "merged_source_critic": True,
                "strict_visual_slot_asset_binding": True,
                "automatic_asset_preparation": self._auto_prepare_visual_assets,
                "repair_policy": "one ordinary plus one evidence-gated repair",
                "max_model_repairs": self.MAX_MODEL_REPAIRS,
                "max_critic_passes": self.MAX_CRITIC_PASSES,
                "delivery_after_first_render": True,
            },
        })
        self.routing_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (self.run_dir / "visual_observation_v10.json").write_text(
            json.dumps(self.visual_observation_manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _reconcile_durable_best(self) -> None:
        # V10 critics bind both SVG and PNG hashes. Earlier V10 records lacked
        # V4's PNG fingerprint key; adapt only exact current snapshot evidence.
        # A present-but-wrong fingerprint still follows V4's stale protection.
        reports = self.backend.state.critic_reports
        current = self.run_dir / "candidates" / f"revision_{self.backend.state.revision:03d}"
        if reports and current.is_dir() and not (current / "candidate_artifacts.json").exists():
            # This constructor reconciliation already mutates/restores run state.
            # Legacy preparation belongs here, never in public evidence/verdict queries.
            preparation = {"schema":"scifig-legacy-candidate-preparation/v1", "candidate":str(current)}
            try:
                validate_candidate_assets(self.run_dir, current, critic=reports[-1], allow_legacy=True)
                preparation.update(status="prepared", manifest_sha256=hashlib.sha256(
                    (current / "candidate_artifacts.json").read_bytes()).hexdigest())
            except (OSError, ValueError, TypeError, KeyError) as exc:
                preparation.update(status="not_prepared", error=type(exc).__name__+": "+str(exc))
            (self.run_dir / "candidate_legacy_preparation_v10.json").write_text(
                json.dumps(preparation, indent=2) + "\n", encoding="utf-8")
        evidence = local_repair_resume_evidence(self.run_dir)
        if evidence and reports:
            latest = reports[-1]
            if ("render_fingerprint" not in latest
                    and latest.get("_revision") == evidence["state_revision"]
                    and latest.get("png_sha256") == evidence["render_fingerprint"]["sha256"]):
                latest["render_fingerprint"] = evidence["render_fingerprint"]
        super()._reconcile_durable_best()

    def _migrate_legacy_visual_slots(self) -> None:
        """Keep frozen runs resumable as representation metadata evolves."""
        contract = self.backend.state.contract
        if not isinstance(contract, dict):
            return
        changed = False
        for slot in contract.get("visual_slots", []) or []:
            if not isinstance(slot, dict):
                continue
            category = str(slot.get("category") or "")
            if "read_unit" not in slot:
                slot["read_unit"] = (
                    "whole_semantic_token"
                    if category in ICON_LIKE_CATEGORIES or category in {"simple_symbol", "photo_or_frame", "scientific_illustration"}
                    else "internally_readable_structure"
                )
                changed = True
            if "encoding_mode" not in slot:
                slot["encoding_mode"] = {
                    "chart": "quantitative_or_topological",
                    "matrix_or_graph": "quantitative_or_topological",
                    "photo_or_frame": "literal_media",
                    "simple_symbol": "simple_geometry",
                }.get(category, "schematic_identity")
                changed = True
            if "internal_parts_individually_editable" not in slot:
                slot["internal_parts_individually_editable"] = category in {"chart", "matrix_or_graph"}
                changed = True
            strategy = str(slot.get("strategy") or "")
            if "human_authoring_route" not in slot:
                slot["human_authoring_route"] = (
                    "icon_asset_library"
                    if category in ICON_LIKE_CATEGORIES or strategy == "image2_icon"
                    else "source_media"
                    if strategy == "source_crop"
                    else "scientific_plotting_code"
                    if strategy == "chart_code"
                    else "basic_diagram_tool"
                )
                changed = True
            if "primitive_feasibility" not in slot:
                slot["primitive_feasibility"] = (
                    "possible_but_crude"
                    if category in ICON_LIKE_CATEGORIES or strategy == "image2_icon"
                    else "not_reasonable"
                    if strategy == "source_crop"
                    else "straightforward"
                )
                changed = True
            if category in ICON_LIKE_CATEGORIES and not slot.get("variant_key"):
                slot["variant_key"] = slot.get("id") or slot.get("family_key") or "default"
                changed = True
            if category in ICON_LIKE_CATEGORIES and not slot.get("family_style_cues"):
                slot["family_style_cues"] = (
                    "preserve the authoritative source's local outline weight, palette, viewpoint, "
                    "visual density, and foreground scale"
                )
                changed = True
        if changed:
            (self.run_dir / "figure_contract.json").write_text(
                json.dumps(contract, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (self.run_dir / "representation_ledger_migration_v10.json").write_text(
                json.dumps({
                    "schema": "representation_ledger_migration/v2",
                    "reason": "explicit_reading_granularity_icon_variants_and_human_authoring_provenance",
                    "model_calls_added": 0,
                }, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    def _load_budget(self) -> dict[str, Any]:
        if self.budget_path.is_file():
            try:
                value = json.loads(self.budget_path.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    return value
            except (OSError, json.JSONDecodeError):
                pass
        value = {
            "schema": "source_first_bounded_repair/v1",
            "model_repairs_used": 0,
            "critic_passes": 0,
            "repair_events": [],
        }
        self.budget_path.parent.mkdir(parents=True, exist_ok=True)
        self.budget_path.write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return value

    def _save_budget(self) -> None:
        self.budget_path.write_text(
            json.dumps(self._budget, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def _load_icon_candidates(self) -> list[dict[str, Any]]:
        path = getattr(self, "icon_candidates_path", self.run_dir / "icon_candidates_v10.json")
        if not path.is_file():
            return []
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []

    def _save_icon_candidates(self, values: list[dict[str, Any]]) -> None:
        self.icon_candidates_path.write_text(
            json.dumps(values, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _load_source_crops(self) -> list[dict[str, Any]]:
        path = getattr(self, "source_crop_path", self.run_dir / "source_crops_v6.json")
        if not path.is_file():
            return []
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []

    def _slot_binding_errors(
        self,
        scene: dict[str, Any],
        *,
        contract: dict[str, Any] | None = None,
    ) -> list[str]:
        return validate_scene_visual_slot_bindings(
            contract or self.backend.state.contract or {},
            scene,
            run_dir=self.run_dir,
            icon_candidates=self._load_icon_candidates(),
            source_crops=self._load_source_crops(),
            expected_asset_hashes={slot['id']: self._asset_request_identity(slot)[1]
                for slot in (contract or self.backend.state.contract or {}).get('visual_slots', [])
                if isinstance(slot, dict) and slot.get('strategy') == 'image2_icon'}
                if self._automatic_assets_enabled() else None,
        )

    def _record_slot_binding_audit(
        self,
        scene: dict[str, Any],
        errors: list[str],
        *,
        stage: str,
    ) -> None:
        bindings = [
            {
                key: item.get(key)
                for key in ("id", "visual_slot_id", "asset_id", "src", "region_id", "component_id")
            }
            for item in scene.get("elements", []) or []
            if isinstance(item, dict) and item.get("visual_slot_id")
        ]
        event = {
            "time": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "revision": self.backend.state.revision,
            "passed": not errors,
            "errors": errors[:40],
            "bindings": bindings,
        }
        payload: dict[str, Any] = {
            "schema": "visual_slot_asset_binding/v1",
            "events": [],
        }
        path = getattr(self, "slot_binding_path", self.run_dir / "visual_slot_bindings_v10.json")
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
            except (OSError, json.JSONDecodeError):
                pass
        payload.setdefault("events", []).append(event)
        payload["latest"] = event
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def _migrate_legacy_scene_slot_bindings(self) -> None:
        """Infer only unambiguous bindings so existing durable runs remain resumable."""
        scene = self.backend.state.scene
        contract = self.backend.state.contract
        if not isinstance(scene, dict) or not isinstance(contract, dict):
            return
        elements = [
            item for item in scene.get("elements", []) or [] if isinstance(item, dict)
        ]
        candidates = self._load_icon_candidates()
        crops = self._load_source_crops()
        changed = False
        for slot in contract.get("visual_slots", []) or []:
            if not isinstance(slot, dict):
                continue
            slot_id = str(slot.get("id") or "")
            strategy = str(slot.get("strategy") or "")
            if not slot_id or strategy not in {"image2_icon", "source_crop"}:
                continue
            if any(str(item.get("visual_slot_id") or "") == slot_id for item in elements):
                continue
            records = (
                [item for item in candidates if str(item.get("visual_slot_id") or "") == slot_id]
                if strategy == "image2_icon"
                else crops
            )
            matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for record in records:
                src = str(record.get("scene_src") or "").lstrip("./")
                asset_id = str(record.get("asset_id") or "")
                for element in elements:
                    if element.get("type") != "image" or element.get("visual_slot_id"):
                        continue
                    if str(element.get("region_id") or "") != str(slot.get("region_id") or ""):
                        continue
                    if str(element.get("component_id") or "") != str(slot.get("component_id") or ""):
                        continue
                    if str(element.get("src") or "").lstrip("./") == src and src:
                        matches.append((element, record))
            if len(matches) != 1:
                continue
            element, record = matches[0]
            element["visual_slot_id"] = slot_id
            element["asset_id"] = str(record.get("asset_id") or "")
            if strategy == "source_crop" and not record.get("visual_slot_id"):
                record["visual_slot_id"] = slot_id
                record["region_id"] = slot.get("region_id")
                record["component_id"] = slot.get("component_id")
            changed = True
        if not changed:
            return
        self.backend.state.scene = scene
        (self.run_dir / "scene.json").write_text(
            json.dumps(scene, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if crops:
            self.source_crop_path.write_text(
                json.dumps(crops, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        (self.run_dir / "visual_slot_binding_migration_v10.json").write_text(
            json.dumps({
                "schema": "visual_slot_binding_migration/v1",
                "reason": "unambiguous_asset_and_component_match",
                "model_calls_added": 0,
            }, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _extract_source_crop(self, args: dict[str, Any]) -> dict[str, Any]:
        """Extract a source asset only when it is assigned to an exact ledger slot."""
        slot_id = str(args.get("visual_slot_id") or "").strip()
        slot = self._contract_visual_slot(slot_id)
        if slot is None:
            return {"ok": False, "error": f"unknown visual_slot_id {slot_id!r}"}
        if str(slot.get("strategy") or "") != "source_crop":
            return {
                "ok": False,
                "error": f"visual slot {slot_id!r} does not permit a source crop",
            }
        expected_bbox = slot.get("reference_crop_bbox")
        requested_bbox = args.get("source_bbox")
        if not self.sketch or not self.sketch.is_file():
            return {"ok": False, "error": "an authoritative source sketch is required"}
        with Image.open(self.sketch) as source:
            expected_pixels = source_bbox_in_pixels(expected_bbox, source.size)
            requested_pixels = source_bbox_in_pixels(requested_bbox, source.size)
        if _bbox_iou(expected_pixels, requested_pixels) < 0.45:
            return {
                "ok": False,
                "error": (
                    f"source crop for visual slot {slot_id!r} does not overlap its contract-locked "
                    "reference_crop_bbox closely enough"
                ),
                "expected_reference_crop_bbox": expected_bbox,
                "expected_source_pixel_bbox": expected_pixels,
                "requested_source_bbox": requested_bbox,
                "minimum_iou": 0.45,
                "source_coordinate_frame": self._source_coordinate_context(),
                **self._source_crop_recovery_feedback(slot_id),
            }
        result = super()._extract_source_crop({**args, "source_bbox": requested_pixels})
        if result.get("ok") is not True:
            return result
        records = self._load_source_crops()
        asset_id = str(result.get("asset_id") or "")
        for record in reversed(records):
            if str(record.get("asset_id") or "") == asset_id:
                record["visual_slot_id"] = slot_id
                record["region_id"] = slot.get("region_id")
                record["component_id"] = slot.get("component_id")
                break
        self.source_crop_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return {
            **result,
            "visual_slot_id": slot_id,
            "region_id": slot.get("region_id"),
            "component_id": slot.get("component_id"),
        }

    def _write_scene_with_slot_bindings(self, args: dict[str, Any]) -> dict[str, Any]:
        scene = args.get("scene")
        if not isinstance(scene, dict):
            return {"ok": False, "error": "scene must be an object"}
        if self.backend.state.critic_reports and self.backend.state.scene is not None:
            return {"ok": False, "error": "after visual critic review use patch_scene; global scene replacement is frozen"}
        from scientific_fig_agent.automation.evolution_engineering import from_env
        if from_env() is not None or self._automatic_assets_enabled():
            return self._scene_draft_store().submit(scene, self._commit_scene_with_slot_bindings)
        return self._commit_scene_with_slot_bindings(scene)

    def _scene_draft_store(self):
        from scientific_fig_agent.automation.scene_drafts import SceneDraftStore
        return SceneDraftStore(self.run_dir, self.backend.state.contract or {})

    def _inspect_scene_draft(self, args):
        return self._scene_draft_store().inspect(args.get('base_draft_sha256'), args.get('element_ids'),
            section=args.get('section', 'elements'), cursor=args.get('cursor', 0))

    def _patch_scene_draft(self, args):
        if self.backend.state.scene is not None or self.backend.state.critic_reports:
            return {'ok': False, 'error': 'Scene drafts are only editable before the first scene commit/review'}
        return self._scene_draft_store().patch(args.get('base_draft_sha256'), args.get('edits'),
                                              self._commit_scene_with_slot_bindings, metadata_updates=args.get('metadata_updates'))

    def _commit_scene_with_slot_bindings(self, scene):
        scene, aliases = canonicalize_scene_region_ids(scene, self.backend.state.contract or {})
        if aliases:
            self.events.append("scene_region_id_alias_recovery", {
                "mapping": aliases, "basis": "exact_component_membership_bijection",
                "geometry_changed": False, "model_calls_added": 0})
        normalized = self.backend._normalize_scene(scene)
        errors = self._slot_binding_errors(normalized)
        self._record_slot_binding_audit(normalized, errors, stage="write_scene")
        if errors:
            return {
                "ok": False,
                "error_code": "scene_assets_incomplete",
                "execution_status": "incomplete", "operation_complete": False,
                "draft_only": True,
                "error": "visual slot decisions were not realized by their exact audited assets",
                "visual_slot_binding_errors": errors[:40],
            }
        return self.backend._write_scene({"scene": normalized})

    def _automatic_assets_enabled(self) -> bool:
        return getattr(self, "_auto_prepare_visual_assets", False) is True

    def _asset_native_checkpoint(self) -> dict[str, Any]:
        return self._scene_draft_store().native_checkpoint()

    def _visual_asset_spec(self, slot):
        return canonical_asset_slot(getattr(self.backend.state, 'contract', None) or {}, slot)

    @staticmethod
    def _replacement_request(args: dict[str, Any]) -> bool:
        return (args.get("intent") == "replace" or any(args.get(name) for name in
                ("replace", "regenerate", "force_regenerate", "replacement_of")))

    @staticmethod
    def _asset_replacement_rejected() -> dict[str, Any]:
        return {"ok": False, "error_code": "explicit_asset_replacement_not_supported",
                "error": "Reuse is not replacement; this request did not change or regenerate any asset.",
                "retryable": False, "new_model_calls": 0,
                "next_action": "Inspect the exact current asset and critic evidence. If the saved representation "
                    "is wrong, use only the existing critic-directed contract/region repair workflow and its "
                    "unchanged repair budget. A corrected source-grounded variant is a contract change, not "
                    "a new key invented to redraw the same asset. For a current critic-named existing icon, use "
                    "repair_visual_assets; it preserves this route and uses the normal bounded repair budget."}

    def _repair_visual_assets(self, args: dict[str, Any]) -> dict[str, Any]:
        from scientific_fig_agent.automation.repair_asset_transaction import repair_visual_assets
        return repair_visual_assets(self, args)

    def _repairable_visual_slot_ids(self) -> list[str]:
        from scientific_fig_agent.automation.repair_asset_transaction import repairable_slots
        return repairable_slots(self)

    def _asset_request_identity(self, slot: dict[str, Any]) -> tuple[str, str]:
        source = getattr(self, "sketch", None)
        source_hash = hashlib.sha256(Path(source).read_bytes()).hexdigest() if source and Path(source).is_file() else None
        asset, _ = self._visual_asset_spec(slot)
        semantic = {key: asset.get(key) for key in ("strategy", "category", "concept", "family_key",
                    "variant_key", "family_style_cues", "reference_crop_bbox")}
        semantic["source_sha256"] = source_hash
        semantic_hash = draft_digest(semantic)
        dispatch_hash = draft_digest({"visual_slot_id": slot["id"], "request_sha256": semantic_hash})
        return dispatch_hash, semantic_hash

    def _asset_dispatch_ledger(self) -> dict[str, Any]:
        path = self.run_dir / "automatic_visual_assets_v10.json"
        if not path.exists():
            return {"schema": "scifig-automatic-visual-assets/v1", "attempts": {}}
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "scifig-automatic-visual-assets/v1" or not isinstance(data.get("attempts"), dict):
            raise ValueError("Invalid automatic visual asset receipt; refusing dispatch")
        return data

    def _pending_visual_slot_ids(self) -> list[str]:
        """Controller may request new saved routes, never reconsider old assets."""
        attempts = self._asset_dispatch_ledger()["attempts"]
        pending = []
        for slot in (self.backend.state.contract or {}).get("visual_slots", []):
            if slot.get("strategy") not in {"image2_icon", "source_crop"}:
                continue
            key, semantic_hash = self._asset_request_identity(slot)
            if key in attempts:
                continue
            if slot.get("strategy") == "image2_icon" and any(
                row.get("request_sha256") == semantic_hash and (
                    row.get("status") != "completed"
                    or row.get("result", {}).get("ok") is not True
                    or row.get("result", {}).get("deterministic_audit", {}).get("passed") is False
                ) for row in attempts.values()
            ):
                continue  # Renaming a failed slot cannot reopen the same request.
            pending.append(slot["id"])
        return pending

    def _resolve_pending_visual_slots(self, args: dict[str, Any]) -> dict[str, Any]:
        """Controller boundary; internal receipt reads remain idempotent."""
        if self._replacement_request(args):
            return self._asset_replacement_rejected()
        if not self._asset_native_checkpoint().get('ready'):
            return {'ok': False, 'error_code': 'native_scene_checkpoint_required', 'new_model_calls': 0,
                    'next_action': 'Use write_scene to save source-grounded native elements first. '
                        'For a pure-image contract with no native obligations, save actual region/component/slot placements '
                        'with valid source-grounded positions instead of inventing native decoration. '
                        'A draft missing required image files remains incomplete; no final scene is committed.'}
        ids = args.get("visual_slot_ids")
        pending = self._pending_visual_slot_ids()
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 8
                or any(not isinstance(sid, str) or sid not in pending for sid in ids)):
            return {"ok": False, "error_code": "asset_route_not_pending", "retryable": False,
                    "new_model_calls": 0, "pending_visual_slot_ids": pending,
                    "next_action": "Use the already supplied asset paths or retained failure evidence. "
                        "Do not spend a decision turn on reuse or repeat an attempted route."}
        return self._resolve_visual_slots(args)

    def _save_asset_dispatch_ledger(self, data: dict[str, Any]) -> None:
        path = self.run_dir / "automatic_visual_assets_v10.json"
        with tempfile.NamedTemporaryFile(mode="w", dir=self.run_dir, prefix=".visual-assets-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _asset_operation_once(self, slot: dict[str, Any], operation: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """A durable reservation prevents controller repetition from replaying a paid operation."""
        key, semantic_hash = self._asset_request_identity(slot)
        data = self._asset_dispatch_ledger()
        previous = data["attempts"].get(key)
        if previous is not None:
            self.backend.last_extra_images = []
            if previous.get("status") != "completed":
                return {"ok": False, "error_code": "asset_dispatch_already_attempted", "retryable": False,
                        "visual_slot_id": slot["id"], "dispatch_sha256": key,
                        "previous_status": previous.get("status"), "previous_error": previous.get("error"),
                        "next_action": "Do not repeat this route. Inspect the retained failure; no automatic replay is authorized."}
            result = deepcopy(previous["result"])
            if previous.get("artifact_sha256"):
                path = (self.run_dir / str(result.get("scene_src") or "")).resolve()
                if (not path.is_relative_to(self.run_dir.resolve()) or not path.is_file()
                        or hashlib.sha256(path.read_bytes()).hexdigest() != previous["artifact_sha256"]):
                    return {"ok": False, "error_code": "asset_receipt_artifact_changed", "retryable": False,
                            "visual_slot_id": slot["id"], "dispatch_sha256": key,
                            "next_action": "Retained asset is missing or changed; do not silently regenerate or accept it."}
            return {**result, "dispatch_noop": True, "dispatch_sha256": key,
                    "next_action": ("Use the returned exact asset path; reuse is not a replacement or a quality acceptance."
                                    if result.get("ok") is True else
                                    "The same route already failed. Inspect its retained error; no repeated generation is authorized.")}
        if slot.get("strategy") == "image2_icon":
            same_request = [row for row in data["attempts"].values()
                            if row.get("request_sha256") == semantic_hash]
            if any(row.get("status") != "completed" or row.get("result", {}).get("ok") is not True
                   for row in same_request):
                return {"ok": False, "error_code": "identical_asset_request_already_failed", "retryable": False,
                        "next_action": "A different slot ID does not authorize another attempt of the same image request."}
        guard = self._execution_guard_reason()
        if guard:
            return {"ok": False, "error_code": guard, "retryable": False, "new_model_calls": 0}
        # Check the shared case window before any image/crop work. This does not
        # change its deadline or reset any time/call/repair budget.
        from scientific_fig_agent.api.internal_json_transport import internal_request_deadline
        request_budget = internal_request_deadline("asset_preparation")
        record = {"status": "started", "visual_slot_id": slot["id"], "strategy": slot.get("strategy"),
                  "contract_sha256": draft_digest(self.backend.state.contract),
                  "request_sha256": semantic_hash, "started_at": datetime.now(timezone.utc).isoformat(),
                  "observed_model_calls_before": model_call_count(self.run_dir), "request_budget": request_budget}
        _, assertion = self._visual_asset_spec(slot)
        if assertion is not None:
            record['asset_identity_assertion'] = assertion
        data["attempts"][key] = record
        self._save_asset_dispatch_ledger(data)
        try:
            result = operation()
        except Exception as exc:
            record.update(status="failed", error=str(exc)[:1000], error_type=type(exc).__name__)
            failure = image_execution_failure(exc)
            if failure is not None:
                record.update(image_execution_failure=failure, automatic_retry_eligible=False,
                              execution_outcome="unknown")
            self._save_asset_dispatch_ledger(data)
            raise
        record.update(status="completed", result=deepcopy(result), completed_at=datetime.now(timezone.utc).isoformat(),
                      observed_model_calls_after=model_call_count(self.run_dir))
        asset = (self.run_dir / str(result.get("scene_src") or "")).resolve()
        if asset.is_relative_to(self.run_dir.resolve()) and asset.is_file():
            record["artifact_sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
        self._save_asset_dispatch_ledger(data)
        return {**result, "dispatch_noop": False, "dispatch_sha256": key}

    def _resolve_visual_slot(self, slot: dict[str, Any]) -> dict[str, Any]:
        sid = slot["id"]
        if slot.get("strategy") == "image2_icon":
            return self._generate_or_reuse_icon({
                "visual_slot_id": sid, "asset_id": "asset_" + normalize_icon_key(sid),
                "concept": slot.get("concept"), "family_key": slot.get("family_key"),
                "variant_key": slot.get("variant_key"), "reference_crop_bbox": slot.get("reference_crop_bbox")})
        if slot.get("strategy") == "source_crop":
            def crop():
                records = [r for r in latest_source_crop_writes(self._load_source_crops()).values()
                           if r.get("visual_slot_id") == sid
                           and (self.run_dir / str(r.get("scene_src") or "")).is_file()]
                if records:
                    current = records[-1]
                    if _bbox_iou(current.get("source_bbox"), source_bbox_in_pixels(
                            slot.get("reference_crop_bbox"), current.get("source_size"))) < .45:
                        return {"ok": False, "error": "latest source crop write does not match the contract crop",
                            "visual_slot_id": sid, "current_source_bbox": current.get("source_bbox"),
                            "expected_reference_crop_bbox": slot.get("reference_crop_bbox"), "minimum_iou": .45,
                            "next_step": "Use extract_source_crop with this saved slot and a contract-compatible source-pixel bbox; an older crop record cannot validate overwritten pixels."}
                    if self._automatic_assets_enabled():
                        # Old crop records have no source-content digest. Verify
                        # exact pixels instead of assuming that an unchanged box
                        # proves compatibility with the current source file.
                        try:
                            with Image.open(self.sketch).convert("RGBA") as source:
                                x, y, w, h = [int(round(float(v))) for v in current["source_bbox"]]
                                expected = source.crop((x, y, x + w, y + h))
                                with Image.open(self.run_dir / current["scene_src"]).convert("RGBA") as actual:
                                    matches = (list(source.size) == current.get("source_size")
                                               and actual.size == expected.size and actual.tobytes() == expected.tobytes())
                        except (OSError, TypeError, ValueError, KeyError):
                            matches = False
                        if not matches:
                            return {"ok": False, "error_code": "existing_crop_pixels_do_not_match_source",
                                    "visual_slot_id": sid, "retryable": False,
                                    "next_action": "The old crop cannot be reused as this source's exact asset. "
                                        "Inspect the source/crop evidence; no silent overwrite or replacement was performed."}
                    return {"ok": True, **current, "reused": True}
                suffix = "_" + self._asset_request_identity(slot)[0][:16] if self._automatic_assets_enabled() else ""
                return self._extract_source_crop({
                    "visual_slot_id": sid, "asset_id": "asset_" + normalize_icon_key(sid) + suffix,
                    "source_bbox": slot.get("reference_crop_bbox"), "role": "uploaded_photo",
                    "evidence": slot.get("decision_basis") or slot.get("concept")})
            return self._asset_operation_once(slot, crop) if self._automatic_assets_enabled() else crop()
        return {"ok": True, "route": slot.get("strategy"), "next_action": "Author editable native elements"}

    def _resolve_visual_slots(self, args):
        """Execute existing exact slot routes without asking the model to copy keys."""
        if self._automatic_assets_enabled() and self._replacement_request(args):
            return self._asset_replacement_rejected()
        if self._automatic_assets_enabled() and args.get("intent", "reuse_or_generate") != "reuse_or_generate":
            return {"ok": False, "error": "Unknown asset intent", "retryable": False}
        ids = args.get("visual_slot_ids")
        if not isinstance(ids, list) or not 1 <= len(ids) <= 8 or any(not isinstance(x, str) for x in ids):
            return {"ok": False, "error": "Select 1-8 explicit saved visual slot IDs"}
        slots = [self._contract_visual_slot(x) for x in ids]
        if any(slot is None for slot in slots):
            return {"ok": False, "error": "Unknown visual slot ID; no tools dispatched"}
        results, images = [], []
        for slot in slots:
            result = self._resolve_visual_slot(slot)
            results.append({"visual_slot_id": slot["id"], **result})
            images.extend(self.backend.last_extra_images)
            self.backend.last_extra_images = []
            if not result.get("ok"):
                break
        self.backend.last_extra_images = images
        return {"ok": all(r.get("ok") for r in results), "results": results,
                "remaining_ids": ids[len(results):], "routes_changed": False}

    def _prepare_visual_assets_automatically(self) -> tuple[bool, dict[str, Any] | None]:
        if not self._automatic_assets_enabled() or not self.backend.state.contract or self.backend.state.scene:
            return False, None
        provenance = self.input_payload.get("source_first_provenance") or {}
        route_errors = validate_visual_representation_contract(self.backend.state.contract,
            prompt_derived_source=str(provenance.get("input_mode") or "") == "prompt")
        if route_errors:
            raise ValueError("Automatic asset preparation requires the unchanged accepted visual-slot contract: " + "; ".join(route_errors))
        slots = [slot for slot in self.backend.state.contract.get("visual_slots", [])
                 if isinstance(slot, dict) and slot.get("strategy") in {"source_crop", "image2_icon"}]
        checkpoint = self._asset_native_checkpoint()
        if slots and not checkpoint.get('ready'):
            (self.run_dir / 'asset_schedule_v10.json').write_text(json.dumps({
                'schema': 'scifig-native-before-assets/v1', 'status': 'awaiting_native_scene_checkpoint',
                'checkpoint': checkpoint, 'required_placement_count': len(slots),
                'model_calls_added': 0, 'final_asset_requirements_unchanged': True,
                'next_action': 'write_scene preserves independent native work before required image dispatch.'},
                ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            return False, None
        attempts = self._asset_dispatch_ledger()["attempts"]
        rows = [attempts.get(self._asset_request_identity(slot)[0]) for slot in slots]
        # A failed/uncertain dispatch requires evidence-led controller handling;
        # automatically preparing the next batch must not bypass that signal.
        if any(row and (row.get("status") != "completed" or row.get("result", {}).get("ok") is not True) for row in rows):
            return False, None
        pending = self._pending_visual_slot_ids()
        if not pending:
            return False, None
        started = time.perf_counter()
        result = self._resolve_visual_slots({"visual_slot_ids": pending[:8]})
        if (result.get('ok') is True and not self._pending_visual_slot_ids()
                and self._scene_draft_store().summary().get('draft_sha256')):
            # The model already authored this exact proposal before dispatch.
            # Recheck it with every original asset/scene validator rather than
            # spending another model call to repeat the same complete scene.
            result['scene_draft_revalidation'] = self._scene_draft_store().revalidate(
                self._commit_scene_with_slot_bindings)
        self._append_automatic_event("asset_preparation", result, time.perf_counter() - started)
        content = [{"type": "text", "text": "Automatic execution of accepted visual-slot routes (not visual approval):\n"
                   + json.dumps(result, ensure_ascii=False)}]
        for label, path in self._prepare_provider_images(self.backend.last_extra_images):
            if path.is_file():
                content.extend(self._image_content(label, path))
        self.backend.last_extra_images = []
        self.messages.append({"role": "user", "content": content})
        self._persist_messages()
        return True, None

    def _contract_visual_slot(self, slot_id: str) -> dict[str, Any] | None:
        for slot in (self.backend.state.contract or {}).get("visual_slots", []):
            if isinstance(slot, dict) and str(slot.get("id") or "") == slot_id:
                return slot
        return None

    def _generate_or_reuse_icon(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._automatic_assets_enabled():
            return self._generate_or_reuse_icon_legacy(args)
        if self._replacement_request(args):
            return self._asset_replacement_rejected()
        if args.get("intent", "reuse_or_generate") != "reuse_or_generate":
            return {"ok": False, "error": "Unknown asset intent; use reuse_or_generate or explicit replace", "retryable": False}
        slot = self._contract_visual_slot(str(args.get("visual_slot_id") or ""))
        if slot is None:
            return {"ok": False, "error": "Unknown saved visual slot; no dispatch"}
        for key in ("family_key", "variant_key", "concept", "reference_crop_bbox"):
            if key in args and args[key] != slot.get(key):
                return {"ok": False, "error_code": "asset_request_contract_mismatch", "field": key,
                        "error": "Use the exact saved slot. Changed instructions are not a cache-reuse request.",
                        "retryable": False, "next_action": "Any semantic route correction requires the existing critic-directed contract repair."}
        if args.get("style_cues") and args["style_cues"] != slot.get("family_style_cues"):
            return {"ok": False, "error_code": "asset_request_contract_mismatch", "field": "style_cues", "retryable": False}
        _, semantic_hash = self._asset_request_identity(slot)
        asset, _ = self._visual_asset_spec(slot)
        canonical = {**args, "asset_id": "icon_" + semantic_hash[:24],
                     "concept": asset.get("concept"), "family_key": asset.get("family_key"),
                     "variant_key": asset.get("variant_key"), "style_cues": asset.get("family_style_cues"),
                     "reference_crop_bbox": asset.get("reference_crop_bbox")}
        return self._asset_operation_once(slot, lambda: self._generate_or_reuse_icon_legacy(canonical))

    def _generate_or_reuse_icon_legacy(self, args: dict[str, Any]) -> dict[str, Any]:
        """Resolve one exact family member before asking the image model to draw it."""
        slot_id = str(args.get("visual_slot_id") or "").strip()
        slot = self._contract_visual_slot(slot_id)
        if slot is None:
            return {"ok": False, "error": f"unknown visual_slot_id {slot_id!r}"}
        if not icon_generation_category_allowed(slot):
            return {
                "ok": False,
                "error": f"visual slot {slot_id!r} is not classified as an icon-like semantic token",
                "retryable": False,
                "declared_strategy": slot.get("strategy"),
                "next_action": "Follow the saved non-icon strategy; an unchanged generate_icon call cannot repair this contract mismatch.",
                **(self._source_crop_recovery_feedback(slot_id) if slot.get("strategy") == "source_crop" else {}),
            }
        if str(slot.get("strategy") or "") != "image2_icon":
            return {
                "ok": False,
                "error": f"visual slot {slot_id!r} does not permit image generation",
                **(self._source_crop_recovery_feedback(slot_id) if slot.get("strategy") == "source_crop" else {}),
            }
        family = normalize_icon_key(args.get("family_key"))
        variant = normalize_icon_key(args.get("variant_key"))
        expected_family = normalize_icon_key(slot.get("family_key"))
        expected_variant = normalize_icon_key(slot.get("variant_key"))
        if family != expected_family or variant != expected_variant:
            return {
                "ok": False,
                "error": "generate_icon family/variant must exactly match the saved representation ledger",
                "expected": {"family_key": expected_family, "variant_key": expected_variant},
            }

        asset_id = normalize_icon_key(args.get("asset_id"), fallback=f"icon_{variant}")
        destination = self.run_dir / "assets" / f"{asset_id}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        candidates = self._load_icon_candidates()
        # Assembly may request a repeated family member before the final
        # critic has admitted it to the global pool. Reuse that run-local
        # candidate; don't pay to redraw it or overwrite a file already used
        # by another slot. A later critic-directed repair can still regenerate.
        request_hash = self._asset_request_identity(slot)[1] if self._automatic_assets_enabled() else None
        if not self.backend.state.critic_reports or self._automatic_assets_enabled():
            for prior in reversed(candidates):
                if request_hash and prior.get("asset_request_sha256") != request_hash:
                    continue
                path = self.run_dir / str(prior.get("scene_src") or "")
                if request_hash and (not path.is_file() or audit_icon_file(path).get("passed") is not True):
                    return {"ok": False, "error_code": "existing_exact_asset_failed_local_audit", "retryable": False,
                            "visual_slot_id": slot_id, "next_action": "Inspect the retained candidate; unchanged asset generation is not an authorized repair."}
                if getattr(self.icon_pool, "isolated", False) is True and path.is_file():
                    provenance = prior.get("pool_provenance") or (prior.get("pool_record") or {}).get("provenance")
                    if not AcademicIconPool.generated_provenance_valid(provenance, hashlib.sha256(path.read_bytes()).hexdigest()):
                        continue
                if (normalize_icon_key(prior.get("family_key")) == family
                        and normalize_icon_key(prior.get("variant_key")) == variant
                        and prior.get("status") in {"generated_candidate", "reused_approved_pool"}
                        and path.is_file() and audit_icon_file(path).get("passed") is True):
                    record = {**prior, "visual_slot_id": slot_id,
                              "region_id": slot.get("region_id"), "component_id": slot.get("component_id")}
                    _, assertion = self._visual_asset_spec(slot)
                    if assertion is not None:
                        record['asset_identity_assertion'] = assertion
                    self._save_icon_candidates([x for x in candidates if str(x.get("visual_slot_id")) != slot_id] + [record])
                    self.backend.state.selected_assets[str(record["asset_id"])] = path
                    self.backend.last_extra_images = [(f"REUSED LOCAL ICON {family}/{variant}", path)]
                    return {"ok": True, **record, "reused": True,
                            "reuse_scope": "current_run_candidate", "generation": None}
        existing = self.icon_pool.lookup(family, variant)
        if existing and request_hash:
            # Older manifests lack exact source/style identity. Same-name entries
            # are not evidence of compatibility; only reviewed exact requests reuse.
            provenance = existing.get("provenance") or {}
            if (provenance.get("asset_request_sha256") != request_hash
                    or audit_icon_file(Path(existing["path"])).get("passed") is not True):
                existing = None
        if existing:
            shutil.copy2(Path(existing["path"]), destination)
            self.backend.state.selected_assets[asset_id] = destination
            record = {
                "visual_slot_id": slot_id,
                "asset_id": asset_id,
                "family_key": family,
                "variant_key": variant,
                "concept": str(args.get("concept") or slot.get("concept") or ""),
                "path": str(destination),
                "scene_src": f"assets/{destination.name}",
                "status": "reused_approved_pool",
                "pool_record": {
                    key: value for key, value in existing.items() if key != "path"
                },
            }
            if request_hash:
                record.update(asset_request_sha256=request_hash, region_id=slot.get("region_id"),
                              component_id=slot.get("component_id"))
            _, assertion = self._visual_asset_spec(slot)
            if assertion is not None:
                record['asset_identity_assertion'] = assertion
            candidates = [
                item for item in candidates
                if str(item.get("visual_slot_id")) != slot_id
            ] + [record]
            self._save_icon_candidates(candidates)
            self.backend.last_extra_images = [(f"REUSED ICON {family}/{variant}", destination)]
            return {"ok": True, **record, "reused": True, "generation": None}

        concept = str(args.get("concept") or slot.get("concept") or "scientific concept").strip()
        family_cues = str(slot.get("family_style_cues") or "").strip()
        requested_cues = str(args.get("style_cues") or "").strip()
        style_cues = "; ".join(dict.fromkeys(cue for cue in (family_cues, requested_cues) if cue))
        if str(slot.get("category")) == "semantic_compound_glyph":
            concept = (
                "one compact compound semantic glyph that is perceived as a single reusable token: "
                + concept
                + ". Preserve the characteristic internal motif, but include no readable text and no external card background"
            )
        concept += f". Shared icon family: {family}; semantic variant: {variant}."
        if style_cues:
            concept += f" Match these source-derived family cues: {style_cues}."
        try:
            generated = self.backend._generate_icon({
                "asset_id": asset_id,
                "concept": concept,
                "reference_crop_bbox": args.get("reference_crop_bbox"),
            })
        except ImageExecutionUncertain as exc:
            image_execution_failure(exc, phase="asset_preparation", visual_slot_id=slot_id,
                destination=destination, diagnostic_path=self.run_dir / "image_execution_failure_v10.json")
            raise
        if generated.get("ok") is not True:
            return generated
        audit = audit_icon_file(destination)
        record = {
            "visual_slot_id": slot_id,
            "asset_id": asset_id,
            "family_key": family,
            "variant_key": variant,
            "concept": str(slot.get("concept") or args.get("concept") or ""),
            "region_id": slot.get("region_id"),
            "component_id": slot.get("component_id"),
            "path": str(destination),
            "scene_src": f"assets/{destination.name}",
            "status": "generated_candidate",
            "generated_revision": self.backend.state.revision,
            "deterministic_audit": audit,
            "generation": generated.get("generation"),
        }
        if request_hash:
            record["asset_request_sha256"] = request_hash
        _, assertion = self._visual_asset_spec(slot)
        if assertion is not None:
            record['asset_identity_assertion'] = assertion
        if getattr(self.icon_pool, "isolated", False) is True:
            record["pool_provenance"] = {
                "asset_kind": "generated_local_icon",
                "source_run": str(self.run_dir),
                "source_case": self.input_payload.get("title"),
                "visual_slot_id": slot_id,
                "asset_id": asset_id,
                "model": self.backend.image_model,
                "candidate_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "generation": generated.get("generation"),
            }
            if request_hash:
                record["pool_provenance"]["asset_request_sha256"] = request_hash
        candidates = [
            item for item in candidates
            if str(item.get("visual_slot_id")) != slot_id
        ] + [record]
        self._save_icon_candidates(candidates)
        return {"ok": True, **record, "reused": False}

    def _icon_audit_sheet(self) -> Path | None:
        candidates = [
            item for item in self._load_icon_candidates()
            if item.get("status") == "generated_candidate"
            and Path(str(item.get("path") or "")).is_file()
        ]
        if not candidates:
            return None
        tile_w, tile_h, columns = 360, 190, 2
        rows = (len(candidates) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * tile_w, rows * tile_h), "white")
        draw = ImageDraw.Draw(sheet)
        for index, item in enumerate(candidates):
            source = Path(str(item["path"]))
            with Image.open(source).convert("RGBA") as icon:
                large = ImageOps.contain(icon, (130, 130), Image.Resampling.LANCZOS)
                small = ImageOps.contain(icon, (48, 48), Image.Resampling.LANCZOS)
            x0 = (index % columns) * tile_w
            y0 = (index // columns) * tile_h
            large_bg = Image.new("RGBA", large.size, "white")
            large_bg.alpha_composite(large)
            small_bg = Image.new("RGBA", small.size, "white")
            small_bg.alpha_composite(small)
            sheet.paste(large_bg.convert("RGB"), (x0 + 10, y0 + 10))
            sheet.paste(small_bg.convert("RGB"), (x0 + 160, y0 + 48))
            draw.text((x0 + 220, y0 + 15), str(item.get("visual_slot_id"))[:26], fill="#16324F")
            draw.text((x0 + 220, y0 + 42), str(item.get("family_key"))[:26], fill="#4B6177")
            draw.text((x0 + 220, y0 + 65), str(item.get("variant_key"))[:26], fill="#4B6177")
            draw.text((x0 + 220, y0 + 92), "large + 48 px", fill="#73869A")
        path = self.run_dir / "icon_audit_sheet_v10.png"
        sheet.save(path)
        return path

    def _update_icon_pool_from_critic(self, report: dict[str, Any]) -> list[dict[str, Any]]:
        if getattr(self.icon_pool, "read_only", False) is True:
            return []
        candidates = {
            str(item.get("visual_slot_id")): item
            for item in self._load_icon_candidates()
            if item.get("status") == "generated_candidate"
        }
        blocked_regions = {
            str(item.get("region_id"))
            for item in report.get("failing_regions", []) or []
            if isinstance(item, dict)
            and any(
                failure in {"representation_choice_mismatch", "visual_slot_realization_mismatch"}
                for failure in item.get("failure_types", []) or []
            )
        }
        feedback: list[dict[str, Any]] = []
        for review in report.get("visual_slot_reviews", []) or []:
            if not isinstance(review, dict):
                continue
            slot_id = str(review.get("visual_slot_id") or "")
            candidate = candidates.get(slot_id)
            if not candidate:
                continue
            if str(candidate.get("region_id") or "") in blocked_regions:
                review = {
                    **review,
                    "approved_as_local_asset": False,
                    "reason": "slot is inside a critic-identified representation failure",
                }
            result = self.icon_pool.promote(
                Path(str(candidate["path"])),
                family_key=str(candidate["family_key"]),
                variant_key=str(candidate["variant_key"]),
                concept=str(candidate.get("concept") or ""),
                quality_review=review,
                provenance=candidate.get("pool_provenance") if getattr(self.icon_pool, "isolated", False) is True else {
                    "source_run": str(self.run_dir),
                    "source_case": self.input_payload.get("title"),
                    "visual_slot_id": slot_id,
                    "asset_id": candidate.get("asset_id"),
                    "model": self.backend.image_model,
                    **({"asset_request_sha256": candidate["asset_request_sha256"]}
                       if candidate.get("asset_request_sha256") else {}),
                },
            )
            feedback.append({"visual_slot_id": slot_id, **result})
        self.icon_pool_feedback_path.write_text(
            json.dumps(feedback, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return feedback

    @property
    def model_repairs_used(self) -> int:
        return int(self._budget.get("model_repairs_used") or 0)

    @property
    def critic_passes(self) -> int:
        return int(self._budget.get("critic_passes") or 0)

    def _source_observation_path(self) -> Path | None:
        return self.visual_observation_proxy or self.sketch

    def _source_observation_label(self) -> str:
        if self.source_authority_mode == "geometry_style_plus_prompt_semantics":
            return "AUTHORITATIVE GEOMETRY, TOPOLOGY, AND STYLE SKETCH"
        return "AUTHORITATIVE SOURCE IMAGE (SOLE DOWNSTREAM SPECIFICATION)"

    def _semantic_authority(self) -> str:
        if self.source_authority_mode != "geometry_style_plus_prompt_semantics":
            return ""
        provenance = self.input_payload.get("source_first_provenance") or {}
        return str(provenance.get("prompt") or "").strip()

    def _initial_user_message(self) -> dict[str, Any]:
        semantic = self._semantic_authority()
        authority = (
            "The sketch is authoritative for composition, hierarchy, topology, geometry, local visual identity, and style. "
            "The semantic text below is authoritative only for scientific entities, relations, terminology, accuracy, and completeness. "
            "Encode its important content inside the sketch-locked structure; do not use it to invent a different layout."
            if semantic else
            "The attached source image is the sole authority for both visual structure and scientific content."
        )
        semantic_block = f"\n\nPROMPT-DERIVED SEMANTIC AUTHORITY:\n{semantic}" if semantic else ""
        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": (
                "Reconstruct the attached authoritative source image as an editable scientific figure. " + authority + " "
                "First emit one hierarchical Assembly Contract, then assemble the complete SceneSpec. "
                "The Contract must include an explicit visual_slots representation ledger before any atom is drawn. "
                "Do not add an internal title unless visible in the source."
                + semantic_block
            ),
        }]
        for label, path in self._prepare_provider_images(
            self._observation_images(include_preview=False)
        ):
            content.extend(self._image_content(label, path))
        return {"role": "user", "content": content}

    def _engineering_asset_state(self) -> dict[str, Any]:
        """Deterministic checkpoint facts, not teacher experience or acceptance."""
        rows = []
        candidates = self._load_icon_candidates()
        for slot in (self.backend.state.contract or {}).get("visual_slots", []):
            if not isinstance(slot, dict) or not slot.get("id"):
                continue
            row = {key: slot.get(key) for key in ("id", "strategy", "component_id")}
            if slot.get('strategy') == 'source_crop':
                records = [r for r in self._load_source_crops() if r.get('visual_slot_id') == slot['id']
                           and (self.run_dir / str(r.get('scene_src') or '')).is_file()]
                row.update(state='missing', reference_crop_bbox=slot.get('reference_crop_bbox'))
                if records:
                    row.update(state='existing_source_crop', asset_id=records[-1].get('asset_id'),
                               scene_src=records[-1].get('scene_src'))
                rows.append(row)
                continue
            if slot.get("strategy") != "image2_icon":
                row["state"] = "use_declared_non_icon_route"
                rows.append(row)
                continue
            row.update(family_key=slot.get("family_key"), variant_key=slot.get("variant_key"))
            _, assertion = self._visual_asset_spec(slot)
            if assertion is not None:
                row['asset_identity_assertion'] = assertion
            if self._automatic_assets_enabled():
                planned_id = 'icon_' + self._asset_request_identity(slot)[1][:24]
                row.update(planned_asset_id=planned_id, planned_scene_src=f'assets/{planned_id}.png')
            matching = [record for record in candidates
                        if normalize_icon_key(record.get("family_key")) == normalize_icon_key(slot.get("family_key"))
                        and normalize_icon_key(record.get("variant_key")) == normalize_icon_key(slot.get("variant_key"))
                        and (not self._automatic_assets_enabled()
                             or record.get("asset_request_sha256") == self._asset_request_identity(slot)[1])]
            row["state"] = "missing"
            for record in reversed(matching):
                path = (self.run_dir / str(record.get("scene_src") or "")).resolve()
                if not path.is_relative_to(self.run_dir.resolve()) or not path.is_file():
                    continue
                audit = audit_icon_file(path)
                row.update(state="locally_checked_candidate" if audit.get("passed") else "failed_local_audit",
                           asset_id=record.get("asset_id"), scene_src=record.get("scene_src"),
                           audit_reason=audit.get("reason"))
                break
            rows.append(row)
        return {"slots": rows, "note": "Locally checked is not final visual acceptance or approved global memory. "
                "Reuse these exact local paths. Do not regenerate all slots to rediscover existing assets. "
                "When missing/failed assets are resolved, write_scene; do not restart planning."}

    def _state_summary(self) -> dict[str, Any]:
        summary = super()._state_summary()
        if self._automatic_assets_enabled() and self.backend.state.contract:
            summary["automatic_asset_preparation"] = {
                "enabled": True, "receipt": "automatic_visual_assets_v10.json",
                "native_checkpoint": self._asset_native_checkpoint(),
                "replacement_generation": "repair_visual_assets: current-critic scoped, versioned pixels, one bounded repair transaction",
                "repairable_visual_slot_ids": self._repairable_visual_slot_ids(),
                **self._engineering_asset_state()}
        from scientific_fig_agent.automation.evolution_engineering import from_env
        if (from_env() is not None or self._automatic_assets_enabled()) and self.backend.state.contract and not self.backend.state.scene:
            summary["assembly_asset_state"] = self._engineering_asset_state()
            contract = self.backend.state.contract
            # Prevent scheduled context rotation from throwing away the very
            # contract the model just spent several turns reading. Bound the
            # checkpoint; larger contracts retain the paged inspection tool.
            if len(json.dumps(contract, ensure_ascii=False)) <= 60000:
                summary["authoritative_assembly_contract"] = contract
            else:
                summary["contract_readback"] = "Contract exceeds checkpoint budget; use inspect_contract paths/cursor."
            summary['repairable_scene_draft'] = self._scene_draft_store().summary()
        return summary

    @staticmethod
    def _source_crop_recovery_feedback(slot_id: str) -> dict[str, Any]:
        return {"error_code": "contract_locked_source_crop_mismatch", "retryable": False,
            "contract_edit_available_in_assets_and_build": False,
            "recovery_tool": {"name": "resolve_visual_slots", "arguments": {"visual_slot_ids": [slot_id]}},
            "next_action": "Do not repeat this rejected request or call unavailable save_contract. If this route is "
                "still pending, resolve_visual_slots extracts the saved source_crop route. Otherwise use the "
                "already supplied exact asset path or retained failure evidence, without another reuse decision. "
                "This does not correct a wrong contract crop or prove visual acceptance. Contract changes require "
                "a critic-directed region repair after the first complete scene; do not substitute generate_icon."}

    def _source_coordinate_context(self) -> dict[str, Any]:
        source = getattr(self, "sketch", None)
        if source is None or not Path(source).is_file():
            return {"source_dimensions": None, "reference_crop_coordinates": "original source pixels [x,y,width,height] or fully normalized [0,1]"}
        with Image.open(source) as image:
            source_size = list(image.size)
        proxy = getattr(self, "visual_observation_proxy", None)
        proxy_size = None
        if proxy and Path(proxy).is_file():
            with Image.open(proxy) as image:
                proxy_size = list(image.size)
        return {"source_dimensions": source_size, "observation_proxy_dimensions": proxy_size,
            "reference_crop_coordinates": "original source pixels [x,y,width,height] or fully normalized [0,1]",
            "scene_coordinates": "regions/components/visual-slot bbox use the separately declared scene canvas",
            "conversion_policy": "Never use scene/proxy pixel coordinates as original-source crop pixels. Choose crop coordinates in the stated source frame before saving the contract; no automatic conversion is performed."}

    def _stage_prompt(self) -> str:
        phase = self._phase()
        runtime_guidance = SOURCE_FIRST_RUNTIME_GUIDANCE
        if self._automatic_assets_enabled():
            # Keep source/representation requirements intact. Asset execution
            # is code-owned, so planning it again during the contract is wasted.
            runtime_guidance = runtime_guidance.replace(
                "Search the approved pool for that exact family/variant\n"
                "  before generation, and generate only a missing member.",
                "After the Contract is accepted, the runtime performs exact asset lookup, reuse, and\n"
                "  generation of missing members. Record the complete slot requirements; do not plan or invoke\n"
                "  asset search/reuse/generation yourself.",
            ).replace(
                "If no usable source slot exists, generate only the\n"
                "  missing local icon with the image tool.",
                "If no usable source slot exists, declare the missing local icon as image2_icon; the runtime\n"
                "  invokes the image model using the accepted concept, style, and source reference.",
            )
        authority_note = (
            "The source locks visual structure/style; the original prompt supplies semantic completeness only."
            if self._semantic_authority() else
            "The source image is the sole visual and semantic authority."
        )
        directions = {
            "contract": (
                "Emit the single source-grounded hierarchical Assembly Contract now. Explicitly classify every "
                "meaningful local visual in visual_slots before choosing native, chart, Image2 icon, or source crop."
            ),
            "assets_and_build": "Use the saved Contract and source to build the complete editable SceneSpec. "
                "save_contract is unavailable in this phase. Do not retry rewriting it. Follow the saved source_crop routes; "
                "changing the crop contract requires critic-directed region repair after a scene exists.",
            "local_repair": (
                "This is a bounded model repair. Use the latest critic's failure_level. "
                "For scene errors patch/rebuild atoms; for contract errors replace only that parent region assembly. "
                "Call read_repair_context up to four times in ONE assistant turn to receive consecutive bounded "
                "JSON pages with exact issue and element IDs. Each call advances automatically. "
                "After complete=true, execute the targeted mutation, not another inspection. "
                "If an element ID is rejected, mutation tools are temporarily unavailable: call read_repair_state "
                "up to four times in ONE assistant turn (the runtime executes those reads sequentially), "
                "until complete=true, then replan from that exact current revision and legal ID set. "
                "Do not try another guessed ID or use add to disguise replacement of an existing scientific element. "
                "If repair cannot be performed safely, use report_repair_blocked with the concrete reason and evidence. "
                "A successful mutation must be rendered and checked again; reporting a blocker never grants acceptance."
            ),
            "render": "The runtime renders and checks geometry automatically.",
            "visual_review": "The runtime runs the merged source-conditioned critic automatically.",
            "export": "The runtime exports editable outputs automatically.",
            "finish": "The runtime delivers the current best artifact automatically.",
        }[phase]
        if phase in {"contract", "assets_and_build"}:
            directions += " SOURCE COORDINATE FRAME: " + json.dumps(self._source_coordinate_context(), ensure_ascii=False)
        if phase == "assets_and_build":
            slots = [
                item for item in (self.backend.state.contract or {}).get("visual_slots", [])
                if isinstance(item, dict) and item.get("id")
            ]
            slot_ledger = "; ".join(
                f"{item.get('id')}={item.get('family_key')}/{item.get('variant_key')}"
                for item in slots
                if item.get("strategy") == "image2_icon"
            )
            if getattr(self, "_auto_prepare_visual_assets", False) is True:
                directions += (" First author the independent source-grounded native text, connectors and diagram elements "
                    "with write_scene, using planned_asset_id/planned_scene_src for still-missing image placements. "
                    "The complete proposal is saved as a native scene draft checkpoint before any required image dispatch. "
                    "Missing image files keep it incomplete: no final scene, rendering or acceptance is granted. "
                    "If the source contract has no independent native obligations, save a nonempty valid image-placement "
                    "draft with actual regions/components/slots and positions; never invent native decoration to pass a checkpoint. "
                    "Do not replace required icons with native approximations. After the checkpoint, the runtime prepares "
                    "accepted icon/crop routes; "
                    "consult the exact current results below, including any unresolved or failed slots. "
                    "Use their exact asset_id and scene_src below to build the complete SceneSpec; native elements "
                    "still require source-grounded authoring. Do not repeat resolve/generate calls to rediscover "
                    "unchanged assets. A cached asset is not a replacement and not visual approval. Explicit "
                    "replacement is unsupported here; use the existing critic-directed repair workflow or report "
                    "a concrete blocker, without inventing family/variant keys to force another image call. "
                    + json.dumps(self._engineering_asset_state(), ensure_ascii=False))
            else:
                directions += (
                    (" Follow this bounded work order: (1) inspect the Contract summary once; "
                     "if paged, read distinct paths/next_cursor pages until all required scientific fields, visual slots, "
                     "component geometry and relations are available. Do not reread an unchanged page; "
                     if self._draft_patch_enabled() else
                     " Follow this bounded work order: (1) inspect the Contract at most once; ")
                    + "(2) search the approved pool once for all required variants; "
                    "(3) in one assistant turn issue generate_icon calls for every still-missing unique family/variant, "
                    "reusing one asset for repeated slots; (4) immediately call write_scene with the complete editable "
                    "scene; (5) call compose_component only after write_scene has created a scene. Never invent or rename "
                    "a visual_slot_id. Do not call resolve_capability for a visual already classified by the Contract. "
                    "Do not spend turns repeatedly searching or rereading an unchanged Contract."
                )
            if slot_ledger:
                directions += " Exact image2_icon ledger: " + slot_ledger + "."
            from scientific_fig_agent.automation.evolution_engineering import from_env
            if from_env() is not None:
                directions += " Durable assembly progress: " + json.dumps(self._engineering_asset_state(), ensure_ascii=False)
                if not self._automatic_assets_enabled():
                    directions += (' Use resolve_visual_slots with batches of at most eight missing slot IDs to execute '
                                   'their exact saved routes. ')
                directions += (
                    'Do not rewrite family keys, crop coordinates or concepts already in the contract. '
                    'If a complete write_scene is rejected, it is durably saved: inspect_scene_draft and '
                    'patch_scene_draft changes named element fields and explicit regions/components metadata_updates, preserving '
                    'unmentioned content. Use inspect_scene_draft section/cursor to discover current IDs and metadata after '
                    'context rotation. Apply metadata and related element-reference repairs in one transaction. Current scene draft: '
                    + json.dumps(self._scene_draft_store().summary(), ensure_ascii=False))
        if self._automatic_assets_enabled() and phase in {"assets_and_build", "local_repair"}:
            directions += (" Icon reuse/search decisions are code-owned; generate_icon and search_assets are unavailable. "
                "Use existing exact paths directly. resolve_visual_slots is available only for the following "
                "unattempted routes in the currently accepted contract (at most eight per call): "
                + json.dumps(self._pending_visual_slot_ids()) + ". "
                "Previously attempted routes, including failures, cannot be replayed.")
            if phase == "local_repair":
                directions += (" Asset state: " + json.dumps(self._engineering_asset_state(), ensure_ascii=False)
                    + " Critic-scoped replacement is now available through repair_visual_assets for these exact "
                    "current visual slots: " + json.dumps(self._repairable_visual_slot_ids())
                    + ". Pass the current revision and 1-8 slot IDs; include all placements of a shared asset. "
                    "It preserves the accepted route/family and consumes one ordinary successful repair. "
                    "New asset pixels must be rendered and reviewed; this is not acceptance.")
        if phase == "contract" and getattr(self, "_contract_edit_mode", "replace_only") == "draft_patch_v1":
            draft = self._contract_draft_store().summary()
            directions += (
                " Initial-contract draft editing is enabled. save_contract always replaces the whole object; "
                "it never merges omitted fields. After a rejected complete proposal, use inspect_contract_draft "
                "and patch_contract with the exact draft_sha256 to change only named JSON Pointer fields. "
                "Every patch is checked as a complete contract before assembly. Draft state: "
                + json.dumps(draft, ensure_ascii=False)
            )
        return f"{runtime_guidance}\nAUTHORITY MODE: {authority_note}\nCURRENT PHASE: {phase}\n{directions}" + sketch_handoff_guidance(self.input_payload)

    def _phase(self) -> str:
        state = self.backend.state
        if not state.contract:
            return "contract"
        if not state.scene:
            return "assets_and_build"
        if not state.preview or state.diagnostics_revision != state.revision:
            return "render"
        latest = state.critic_reports[-1] if state.critic_reports else None
        if not latest or int(latest.get("_revision") or -1) != state.revision:
            if self.critic_passes >= self.MAX_CRITIC_PASSES:
                # A last-mile edit may leave the critic stale. Export once,
                # then finish with the unchanged strict-quality verdict.
                return "finish" if state.exported else "export"
            return "visual_review"
        hard_geometry_passed = bool(state.diagnostics and state.diagnostics.get("passed") is True)
        strict_passed = bool(latest.get("accepted") is True and hard_geometry_passed)
        if not strict_passed and self._model_repair_allowed():
            from scientific_fig_agent.automation.experience_control import repair_stop_requested
            if not repair_stop_requested(self):
                return "local_repair"
        if not state.exported:
            return "export"
        return "finish"

    def _model_repair_allowed(self) -> bool:
        if self._repair_execution_blocker():
            return False
        if (self.run_dir / 'repair_progress.json').exists():
            blocked = self._repair_progress().data['blocked']
            if blocked:
                self._repair_execution_blocker(blocked)
                return False
        if self.model_repairs_used >= self.MAX_MODEL_REPAIRS:
            return False
        if self.critic_passes >= self.MAX_CRITIC_PASSES:
            return False
        # The first source-conditioned repair has strong empirical value.
        if self.model_repairs_used == 0:
            return True
        # A second repair is admitted only when the first repair produced a
        # material score gain, revealed a Contract-level root cause, or left
        # an executable hard error that would block editable export.
        reports = [
            item for item in self.backend.state.critic_reports
            if isinstance(item, dict) and item.get("review_mode") == "single_source_conditioned_visual_semantic_acceptance"
            and item.get("restored_from_revision") is None
        ]
        if len(reports) < 2:
            return False
        current, previous = reports[-1], reports[-2]
        evaluation_pair = []
        for item in (previous, current):
            revision = item.get("_revision")
            report_path = self.run_dir / f"source_critic_r{revision}.json"
            evaluation_pair.append({"critic_pass":item.get("critic_pass"),"revision":revision,"score":item.get("score"),
                "report_path":report_path.name,
                "report_sha256":hashlib.sha256(report_path.read_bytes()).hexdigest() if report_path.is_file() else None})
        improvement = float(current.get("score") or 0) - float(previous.get("score") or 0)
        current_score = float(current.get("score") or 0)
        contract_root = str(current.get("root_error_level") or "") in {"contract", "mixed"} or any(
            str(item.get("failure_level") or "") == "contract"
            for item in current.get("failing_regions", []) if isinstance(item, dict)
        )
        hard_error = bool(
            self.backend.state.diagnostics
            and self.backend.state.diagnostics.get("passed") is not True
        )
        severities = {
            str(item.get("severity") or "").lower()
            for item in current.get("failing_regions", []) if isinstance(item, dict)
        }
        high_score_scene_only = bool(
            current_score >= 90.0
            and not contract_root
            and not hard_error
            and severities.issubset({"", "minor"})
        )
        if high_score_scene_only:
            self._budget["second_repair_decision"] = {
                "allowed": False,
                "evaluation_pair": evaluation_pair,
                "score_improvement": improvement,
                "threshold": 3.0,
                "current_score": current_score,
                "contract_root": contract_root,
                "hard_error": hard_error,
                "high_score_scene_only_early_stop": True,
                "policy_basis": "paired_v10_second_repair_marginal_gain",
            }
            self._save_budget()
            return False
        decision = improvement >= 3.0 or contract_root or hard_error
        self._budget["second_repair_decision"] = {
            "allowed": decision,
            "evaluation_pair": evaluation_pair,
            "score_improvement": improvement,
            "threshold": 3.0,
            "current_score": current_score,
            "contract_root": contract_root,
            "hard_error": hard_error,
            "high_score_scene_only_early_stop": False,
            "policy_basis": "historical_v8_revision_trajectories",
        }
        self._save_budget()
        return decision

    def _repair_progress(self):
        from scientific_fig_agent.automation.repair_progress import RepairProgress
        return RepairProgress(self.run_dir, self.backend.state)

    def _repair_execution_blocker(self, blocker=None):
        # Export may restore another scene/critic identity. Keep the cause of
        # interrupted repair independently of that reversible artifact choice.
        path = self.run_dir / 'repair_execution_stop.json'
        if blocker and not path.exists():
            record = {'schema': 'scifig-repair-execution-stop/v1',
                      'revision': getattr(self.backend.state, 'revision', None), 'blocker': deepcopy(blocker)}
            staged = path.with_suffix('.tmp')
            staged.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
            staged.replace(path)
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        if (not isinstance(record, dict) or record.get('schema') != 'scifig-repair-execution-stop/v1'
                or not isinstance(record.get('blocker'), dict) or not record['blocker']):
            raise ValueError('Invalid durable repair execution stop')
        return deepcopy(record['blocker'])

    def _controller_tool_protocol_stop(self):
        path = self.run_dir / 'controller_tool_protocol_stop.json'
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        if (not isinstance(record, dict) or
                record.get('schema') != 'scifig-controller-tool-protocol-stop/v1' or
                not isinstance(record.get('evidence'), dict) or
                record['evidence'].get('reason') != 'controller_tool_protocol_exhausted'):
            raise ValueError('Invalid durable controller tool protocol stop')
        return deepcopy(record['evidence'])

    def _read_repair_context(self, args):
        return self._repair_progress().read()

    def _read_repair_state(self, args):
        return self._repair_progress().read_state()

    def _report_repair_blocked(self, args):
        result = self._repair_progress().block(args['reason'], args['detail'])
        self._repair_execution_blocker(result['repair_blocked'])
        return result

    def _rotate_context(self, reason):
        # Preserve already delivered repair pages through ordinary context
        # rotation; otherwise the durable cursor would hide forgotten evidence.
        retained = []
        if hasattr(self, 'run_dir') and (self.run_dir / 'repair_progress.json').exists():
            progress = self._repair_progress()
            if (progress.data['offset'] and not progress.data['blocked'] and
                    progress.data.get('initial_context_delivered_via') != 'read_repair_state'):
                retained = [{'role': 'user', 'content':
                    'Previously delivered repair context (JSON fragments concatenated):\n' +
                    progress.raw[:progress.data['offset']]}]
            refresh = progress.data.get('state_refresh') or {}
            if refresh.get('offset') and not progress.data['blocked']:
                retained.append({'role': 'user', 'content':
                    'Previously delivered exact repair state after an ID rejection (JSON fragments concatenated):\n' +
                    json.dumps(refresh['packet'], ensure_ascii=False, sort_keys=True,
                               separators=(',', ':'))[:refresh['offset']]})
        result = super()._rotate_context(reason)
        self.messages.extend(retained)
        return result

    def _available_names(self) -> list[str]:
        phase = self._phase()
        definitions = self._tool_defs()
        requested = {
            "contract": ["save_contract"],
            "assets_and_build": [
                "inspect_contract", "search_assets", "generate_icon", "extract_source_crop",
                "extract_source_crops", "write_scene", "resolve_capability", "compose_component",
            ],
            "local_repair": [
                "inspect_contract", "inspect_scene", "inspect_regions", "search_assets", "generate_icon", "repair_visual_assets",
                "extract_source_crop", "extract_source_crops", "patch_scene", "rebuild_components",
                "reflow_components", "replace_region_assembly", "request_capability", "resolve_capability",
                "compose_component",
            ],
        }.get(phase, [])
        if phase == "contract" and getattr(self, "_contract_edit_mode", "replace_only") == "draft_patch_v1":
            requested += ["patch_contract"]
            if not self._contract_draft_store().inspection_stalled():
                requested += ["inspect_contract_draft"]
        from scientific_fig_agent.automation.evolution_engineering import from_env
        if phase == 'assets_and_build' and (from_env() is not None or self._automatic_assets_enabled()):
            requested += ['resolve_visual_slots', 'inspect_scene_draft', 'patch_scene_draft']
        if self._automatic_assets_enabled() and phase in {'assets_and_build', 'local_repair'}:
            requested = [name for name in requested if name not in
                         {"generate_icon", "resolve_visual_slots", "search_assets"}]
            if self._pending_visual_slot_ids() and self._asset_native_checkpoint().get('ready'):
                requested += ['resolve_visual_slots']
        if phase == 'local_repair':
            requested = [name for name in requested if name not in
                         {'inspect_contract', 'inspect_scene', 'inspect_regions', 'search_assets'}]
            progress = self._repair_progress()
            if progress.state_refresh_required():
                # An unknown ID is an executable state transition. Merely
                # returning a truncated ID list and permitting another guess
                # consumed the old run's three rejects without any replan.
                requested = ['read_repair_state', 'report_repair_blocked']
            else:
                requested += ['report_repair_blocked']
            if not progress.state_refresh_required() and not progress.data['read_complete']:
                requested += ['read_repair_context']
        return [name for name in requested if name in definitions
                and not (name == "search_assets" and getattr(getattr(self, "icon_pool", None), "isolated", False) is True)]

    def _tracked_repair_handler(self, name, handler):
        def wrapped(args):
            progress = self._repair_progress()
            blocker = self._repair_execution_blocker(progress.data['blocked'])
            if blocker:
                return {'ok': False, 'error_code': 'repair_blocked',
                        'error': 'This unchanged repair state exhausted its rejection limit.',
                        'repair_blocked': blocker, 'retryable': False,
                        'next_action': 'export_best_available_with_unresolved_issues'}
            if progress.state_refresh_required():
                return {'ok': False, 'error_code': 'repair_state_read_required',
                        'error': 'An element ID was rejected. Read the complete current repair state before replanning any mutation.',
                        'revision': progress.revision, 'state_identity': progress.key,
                        'retryable': True, 'next_action': 'read_repair_state'}
            before = self.backend.state.revision
            from scientific_fig_agent.automation.repair_progress import _content
            content_before = _content(deepcopy({'scene': self.backend.state.scene,
                                               'contract': self.backend.state.contract}))
            result = handler(args)
            content_changed = content_before != _content({'scene': self.backend.state.scene,
                                                         'contract': self.backend.state.contract})
            if ((result.get('ok') is not True and
                 (content_changed or self.backend.state.revision != before)) or
                    (content_changed and self.backend.state.revision == before)):
                # A rejected patch must be atomic. Do not recover IDs or
                # export a candidate after a handler left uncommitted edits.
                blocker = {'reason': 'repair_mutation_not_atomic', 'tool': name,
                           'revision_before': before, 'revision_after': self.backend.state.revision,
                           'returned_error_code': result.get('error_code')}
                self._repair_execution_blocker(blocker)
                return {**result, 'ok': False, 'error_code': 'repair_mutation_not_atomic',
                        'repair_blocked': blocker, 'retryable': False,
                        'next_action': 'stop_with_uncommitted_repair_evidence'}
            if result.get('ok') is True and self.backend.state.revision == before:
                result = {**result, 'ok': False, 'error_code': 'mutation_without_revision_progress',
                          'error': 'Mutation made no scene revision progress'}
            if result.get('ok') is not True or self.backend.state.revision == before:
                result['repair_failure'] = progress.fail(name, result)
                if progress.data['blocked']:
                    self._repair_execution_blocker(progress.data['blocked'])
                    result.update(repair_blocked=progress.data['blocked'], retryable=False,
                                  next_action='export_best_available_with_unresolved_issues')
                elif result.get('error_code') == 'unknown_element_id':
                    # Preserve the same failure counter and immutable input;
                    # the explicit refresh is not another successful repair.
                    result['state_refresh'] = progress.require_state_refresh(
                        self.backend.state, args.get('target_region_ids', []))
                    result['next_action'] = 'read_repair_state'
            return result
        return wrapped

    def _bounded_handler(
        self, name: str, handler: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        def wrapped(args: dict[str, Any]) -> dict[str, Any]:
            if self.model_repairs_used >= self.MAX_MODEL_REPAIRS:
                return {
                    "ok": False,
                    "error": "bounded repair budget already consumed; render and deliver the best current artifact",
                }
            state = self.backend.state
            before = state.revision
            # A pre-render draft has a separate lifecycle from the committed
            # scene. Verify its old contract before a mutation, then retire it
            # only after every validation/rollback decision below succeeds.
            scene_draft_store = self._scene_draft_store()
            scene_draft_store.summary()
            snapshot = {
                "contract": json.loads(json.dumps(state.contract)) if state.contract else None,
                "scene": json.loads(json.dumps(state.scene)) if state.scene else None,
                "preview": state.preview,
                "diagnostics": json.loads(json.dumps(state.diagnostics)) if state.diagnostics else None,
                "diagnostics_revision": state.diagnostics_revision,
                "acceptance": (
                    json.loads(json.dumps(getattr(state, "acceptance", None)))
                    if getattr(state, "acceptance", None) else None
                ),
                "exported": bool(getattr(state, "exported", False)),
            }
            result = handler(args)
            if result.get("ok") is True and state.revision > before and state.scene:
                from scientific_fig_agent.automation.repair_progress import _content
                if (_content(state.scene) == _content(snapshot['scene'])
                        and _content(state.contract) == _content(snapshot['contract'])):
                    for key, value in snapshot.items():
                        setattr(state, key, value)
                    state.revision = before
                    for filename, document in [('figure_contract.json', state.contract),
                                               ('scene.json', state.scene)]:
                        if document:
                            (self.run_dir / filename).write_text(
                                json.dumps(document, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
                    return {'ok': False, 'error_code': 'mutation_without_scene_change',
                            'error': 'Mutation made no scene or contract content change; repair budget preserved.',
                            'revision': before, 'retryable': True,
                            'next_action': 'Change a failing component or report_repair_blocked.'}
                binding_errors = self._slot_binding_errors(state.scene)
                self._record_slot_binding_audit(
                    state.scene, binding_errors, stage=f"repair:{name}"
                )
                if binding_errors:
                    state.contract = snapshot["contract"]
                    state.scene = snapshot["scene"]
                    state.preview = snapshot["preview"]
                    state.diagnostics = snapshot["diagnostics"]
                    state.diagnostics_revision = snapshot["diagnostics_revision"]
                    state.acceptance = snapshot["acceptance"]
                    state.exported = bool(snapshot["exported"])
                    state.revision = before
                    if state.contract:
                        (self.run_dir / "figure_contract.json").write_text(
                            json.dumps(state.contract, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                    if state.scene:
                        (self.run_dir / "scene.json").write_text(
                            json.dumps(state.scene, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                    return {
                        "ok": False,
                        "error": "repair would break an exact visual-slot asset binding; mutation rolled back",
                        "visual_slot_binding_errors": binding_errors[:40],
                    }
                result['scene_draft_retirement'] = scene_draft_store.retire(
                    state.contract or {}, scene=state.scene, revision=state.revision,
                    reason='successful_scene_repair')
                self._budget["model_repairs_used"] = self.model_repairs_used + 1
                self._budget.setdefault("repair_events", []).append({
                    "tool": name,
                    "revision_before": before,
                    "revision_after": state.revision,
                    "time": datetime.now(timezone.utc).isoformat(),
                })
                self._save_budget()
            return result

        return wrapped

    def _save_contract_with_representation_audit(self, args: dict[str, Any]) -> dict[str, Any]:
        if getattr(self, "_contract_edit_mode", "replace_only") == "draft_patch_v1":
            if self.backend.state.contract or self.backend.state.scene:
                return {"ok": False, "error": "draft edits are available only before initial contract acceptance"}
            return self._contract_draft_store().submit(args.get("contract"), self._validate_initial_contract)
        return self._validate_initial_contract(args.get("contract"))

    def _contract_draft_store(self) -> ContractDraftStore:
        if getattr(self, "_contract_edit_mode", "replace_only") != "draft_patch_v1":
            raise ValueError("Contract draft editing is not enabled")
        if not hasattr(self, "_draft_store"):
            context = {"input": self.input_payload, "run": str(self.run_dir.resolve())}
            for name in ("harness_policy.json", "source_sketch.png"):
                path = self.run_dir / name
                context[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            self._draft_store = ContractDraftStore(self.run_dir, context_hash=draft_digest(context))
        return self._draft_store

    def _inspect_contract_draft(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.backend.state.contract or self.backend.state.scene:
            return {"ok": False, "error": "draft inspection is available only before initial contract acceptance"}
        return self._contract_draft_store().inspect(base_draft_sha256=args.get("base_draft_sha256"),
                                                    paths=args.get("paths"), error_offset=args.get("error_offset"))

    def _patch_contract(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.backend.state.contract or self.backend.state.scene:
            return {"ok": False, "error": "draft edits are available only before initial contract acceptance"}
        return self._contract_draft_store().patch(base_draft_sha256=args.get("base_draft_sha256"),
            operations=args.get("operations"), validate_and_commit=self._validate_initial_contract)

    def _validate_initial_contract(self, contract: Any) -> dict[str, Any]:
        if not isinstance(contract, dict):
            return {"ok": False, "error": "contract must be an object"}
        provenance = self.input_payload.get("source_first_provenance") or {}
        prompt_derived = str(provenance.get("input_mode") or "") == "prompt"
        errors = validate_visual_representation_contract(
            contract, prompt_derived_source=prompt_derived
        )
        if errors:
            return {
                "ok": False,
                "error": "visual representation contract is incomplete or inconsistent",
                "representation_errors": errors,
                "repair_guidance": visual_representation_repair_guidance(
                    contract, errors, prompt_derived_source=prompt_derived),
            }
        result = self.backend._save_contract({"contract": contract})
        if result.get("ok") is True:
            result["visual_slots"] = len(contract.get("visual_slots", []))
            result["representation_summary"] = contract.get("representation_summary")
        return result

    def _replace_region_assembly(self, args: dict[str, Any]) -> dict[str, Any]:
        state = self.backend.state
        if not state.contract or not state.scene or not state.critic_reports:
            return {"ok": False, "error": "contract, scene and current critic are required"}
        latest = state.critic_reports[-1]
        if int(latest.get("_revision") or -1) != state.revision:
            return {"ok": False, "error": "the critic must describe the current revision"}
        region_id = str(args.get("region_id") or "")
        failing = {
            str(item.get("region_id"))
            for item in latest.get("failing_regions", [])
            if isinstance(item, dict)
        }
        if region_id not in failing:
            return {"ok": False, "error": "region must be named by the current critic", "failing": sorted(failing)}

        components = [item for item in args.get("components", []) if isinstance(item, dict)]
        if not 1 <= len(components) <= 6:
            return {"ok": False, "error": "replacement region requires 1-6 components"}
        for component in components:
            component["region_id"] = region_id
        new_component_ids = {str(item.get("id") or "") for item in components}
        if "" in new_component_ids or len(new_component_ids) != len(components):
            return {"ok": False, "error": "replacement component IDs must be unique and non-empty"}
        elements = [item for item in args.get("elements", []) if isinstance(item, dict)]
        if not elements:
            return {"ok": False, "error": "replacement region requires editable elements"}
        for element in elements:
            if str(element.get("component_id") or "") not in new_component_ids:
                return {"ok": False, "error": f"element references unknown replacement component: {element.get('id')}"}
            element["region_id"] = region_id

        contract = json.loads(json.dumps(state.contract))
        scene = json.loads(json.dumps(state.scene))
        old_component_ids = {
            str(item.get("id")) for item in contract.get("components", [])
            if isinstance(item, dict) and str(item.get("region_id")) == region_id
        }
        other_components = [
            item for item in contract.get("components", [])
            if isinstance(item, dict) and str(item.get("region_id")) != region_id
        ]
        all_component_ids = {str(item.get("id")) for item in other_components} | new_component_ids
        contract["components"] = [*other_components, *components]

        replacement_slots = [
            item for item in args.get("visual_slots", []) if isinstance(item, dict)
        ]
        for slot in replacement_slots:
            slot["region_id"] = region_id
            if str(slot.get("component_id") or "") not in new_component_ids:
                return {"ok": False, "error": f"visual slot references unknown replacement component: {slot.get('id')}"}
        contract["visual_slots"] = [
            item for item in contract.get("visual_slots", [])
            if isinstance(item, dict) and str(item.get("region_id")) != region_id
        ] + replacement_slots

        replacement_relations = [
            item for item in args.get("semantic_relations", []) if isinstance(item, dict)
        ]
        for relation in replacement_relations:
            if str(relation.get("source") or "") not in all_component_ids or str(relation.get("target") or "") not in all_component_ids:
                return {"ok": False, "error": f"relation has unknown endpoint: {relation.get('id')}"}
        kept_relations = [
            item for item in contract.get("semantic_relations", [])
            if isinstance(item, dict)
            and str(item.get("source")) not in old_component_ids
            and str(item.get("target")) not in old_component_ids
        ]
        contract["semantic_relations"] = [*kept_relations, *replacement_relations]

        layout = contract.get("layout_system") or {}
        for key in ("alignment_groups", "scale_groups"):
            cleaned = []
            for group in layout.get(key, []) or []:
                if not isinstance(group, dict):
                    continue
                group = dict(group)
                group["component_ids"] = [
                    value for value in group.get("component_ids", [])
                    if str(value) in all_component_ids
                ]
                if group["component_ids"]:
                    cleaned.append(group)
            layout[key] = cleaned
        contract["layout_system"] = layout

        scene["components"] = [
            item for item in scene.get("components", [])
            if isinstance(item, dict) and str(item.get("region_id")) != region_id
        ] + json.loads(json.dumps(components))
        scene["elements"] = [
            item for item in scene.get("elements", [])
            if isinstance(item, dict) and str(item.get("region_id")) != region_id
        ] + elements

        old_contract = state.contract
        old_scene = state.scene
        if "visual_asset_identity_updates" in args or "remove_visual_asset_identity_ids" in args:
            from scientific_fig_agent.automation.repair_asset_transaction import scoped_identity_update
            contract["_identity_scope_original_slots"] = deepcopy(old_contract.get("visual_slots", []))
            try:
                contract = scoped_identity_update(contract, region_id,
                    args.get("visual_asset_identity_updates"), args.get("remove_visual_asset_identity_ids"))
            except ValueError as exc:
                return {"ok": False, "error_code": "scoped_visual_identity_update_invalid", "error": str(exc)}
        provenance = self.input_payload.get("source_first_provenance") or {}
        representation_errors = validate_visual_representation_contract(
            contract,
            prompt_derived_source=str(provenance.get("input_mode") or "") == "prompt",
        )
        if representation_errors:
            return {
                "ok": False,
                "error": "replacement representation ledger is invalid",
                "error_code": "replacement_representation_ledger_invalid",
                "errors": representation_errors[:40],
                "detail": representation_errors[:40],
            }
        validation = self.backend._save_contract({"contract": contract})
        if validation.get("ok") is not True:
            state.contract = old_contract
            (self.run_dir / "figure_contract.json").write_text(
                json.dumps(old_contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            return {"ok": False, "error": "replacement contract is invalid", "detail": validation}
        normalized = self.backend._normalize_scene(scene)
        errors = self.backend._validate_scene(normalized)
        if errors:
            state.contract = old_contract
            state.scene = old_scene
            (self.run_dir / "figure_contract.json").write_text(
                json.dumps(old_contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            return {"ok": False, "error": "replacement SceneSpec is invalid", "errors": errors[:40]}
        state.scene = normalized
        state.revision += 1
        self.backend._invalidate_render_state()
        (self.run_dir / "scene.json").write_text(
            json.dumps(normalized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return {
            "ok": True,
            "revision": state.revision,
            "region_id": region_id,
            "components": sorted(new_component_ids),
            "elements": len(elements),
        }

    def _tool_defs(self) -> dict[str, ToolDef]:
        definitions = super()._tool_defs()
        obj = self._object_schema
        bbox = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
        visual_slot_schema = obj({
            "id": {"type": "string"},
            "region_id": {"type": "string"},
            "component_id": {"type": "string"},
            "concept": {"type": "string"},
            "category": {"type": "string", "enum": sorted(VISUAL_SLOT_CATEGORIES)},
            "strategy": {"type": "string", "enum": sorted(VISUAL_SLOT_STRATEGIES)},
            "read_unit": {"type": "string", "enum": sorted(VISUAL_READ_UNITS)},
            "encoding_mode": {"type": "string", "enum": sorted(VISUAL_ENCODING_MODES)},
            "human_authoring_route": {"type": "string", "enum": sorted(HUMAN_AUTHORING_ROUTES)},
            "primitive_feasibility": {"type": "string", "enum": sorted(PRIMITIVE_FEASIBILITY)},
            "internal_parts_individually_editable": {"type": "boolean"},
            "bbox": bbox,
            "family_key": {"type": ["string", "null"]},
            "variant_key": {"type": ["string", "null"]},
            "family_style_cues": {"type": ["string", "null"]},
            "asset_identity_ref": {"type": ["string", "null"],
                "description": "Optional explicit visual_asset_identities reference; placement concept/crop stay source-specific."},
            "decision_basis": {"type": "string"},
            "reference_crop_bbox": {
                "description": "[x,y,width,height] in ORIGINAL source-image pixels, or all four values normalized [0,1]. This is not scene-canvas/proxy pixels. Source dimensions are in SOURCE COORDINATE FRAME. Locked after save_contract; no implicit scaling.",
                "type": ["array", "null"], "items": {"type": "number"},
                "minItems": 4, "maxItems": 4,
            },
        }, [
            "id", "region_id", "component_id", "concept", "category",
            "strategy", "read_unit", "encoding_mode", "human_authoring_route", "primitive_feasibility",
            "internal_parts_individually_editable", "bbox",
            "family_key", "variant_key", "family_style_cues", "decision_basis", "reference_crop_bbox",
        ])
        save_tool = definitions["save_contract"]
        save_schema = json.loads(json.dumps(save_tool.schema))
        contract_schema = save_schema["properties"]["contract"]
        contract_schema["properties"]["visual_asset_identities"] = declaration_schema()
        contract_schema["properties"]["visual_slots"] = {
            "type": "array",
            "items": visual_slot_schema,
            "description": (
                "Per-slot renderer decisions. Use an empty list only when the figure contains no meaningful "
                "local visual beyond text, native boxes, connectors, charts, matrices, or simple symbols."
            ),
        }
        contract_schema["properties"]["representation_summary"] = {
            "type": "string",
            "minLength": 1,
            "description": "Why the chosen native/chart/icon/crop mix preserves identity and editability.",
        }
        for required in ("visual_slots", "representation_summary"):
            if required not in contract_schema["required"]:
                contract_schema["required"].append(required)
        definitions["save_contract"] = ToolDef(
            save_tool.name,
            save_tool.description
            + " Before assembly, explicitly route each meaningful local visual through visual_slots. Classify by "
            "human authoring provenance and reading granularity: if a paper author would not reasonably construct it "
            "from regular PowerPoint/Figma/draw.io shapes, route a whole-token schematic through the icon asset path; "
            "use chart code instead when exact internal values/topology are evidence.",
            save_schema,
            self._save_contract_with_representation_audit,
            save_tool.read_only,
        )
        if getattr(self, "_contract_edit_mode", "replace_only") == "draft_patch_v1":
            definitions["inspect_contract_draft"] = ToolDef(
                "inspect_contract_draft",
                "Inspect the rejected initial contract draft and current validation errors. With no paths, "
                "returns failing visual slots or named layout fields and registry IDs, not the entire contract. Use specific JSON "
                "Pointers for other fields. Error previews are incomplete: use validation_error_index for all failing "
                "paths and next_error_offset to page full diagnostics. This draft is not an accepted contract.",
                obj({"base_draft_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                     "paths": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
                     "error_offset": {"type": "integer", "minimum": 0,
                                      "description": "Offset for the full validation error list, from next_error_offset; independent of field paging."}}),
                self._inspect_contract_draft, True)
            definitions["patch_contract"] = ToolDef(
                "patch_contract",
                "Repair an initial contract draft using its exact base_draft_sha256. Explicit JSON Pointer "
                "add/replace/remove operations preserve all unmentioned fields. Array indices refer to this "
                "exact draft; use /- only for an add. Do not resend the full contract to change a few slots. "
                "The resulting complete contract must still pass every existing validation before acceptance.",
                obj({"base_draft_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                     "operations": {"type": "array", "minItems": 1, "maxItems": 32,
                        "items": obj({"op": {"type": "string", "enum": ["add", "replace", "remove"]},
                            "path": {"type": "string", "maxLength": 240},
                            "value": {"type": ["string", "number", "boolean", "object", "array", "null"]}},
                            ["op", "path"]) }}, ["base_draft_sha256", "operations"]),
                self._patch_contract)
        generate_tool = definitions["generate_icon"]
        generate_schema = obj({
            "asset_id": {"type": "string"},
            "visual_slot_id": {"type": "string"},
            "family_key": {"type": "string"},
            "variant_key": {"type": "string"},
            "concept": {"type": "string"},
            "style_cues": {"type": "string"},
            "reference_crop_bbox": {
                "description": "[x,y,width,height] in ORIGINAL source-image pixels, or all four values normalized [0,1]. This is not scene-canvas/proxy pixels. Source dimensions are in SOURCE COORDINATE FRAME. Locked after save_contract; no implicit scaling.",
                "type": ["array", "null"], "items": {"type": "number"},
                "minItems": 4, "maxItems": 4,
            },
        }, ["asset_id", "visual_slot_id", "family_key", "variant_key", "concept"])
        if self._automatic_assets_enabled():
            generate_schema["properties"]["intent"] = {"type": "string", "enum": ["reuse_or_generate", "replace"],
                "description": "Default reuse_or_generate realizes the exact saved route once. replace is explicitly unsupported and makes no paid call."}
        definitions["generate_icon"] = ToolDef(
            "generate_icon",
            "Reuse the exact approved family/variant asset when available; otherwise generate one missing no-text "
            "local academic icon candidate. family_key defines shared visual grammar and variant_key defines the "
            "semantic member. The candidate enters the shared pool only after source-conditioned local review."
            + (" Automatic route dispatch is enabled: unchanged calls return receipts, and explicit replace is rejected, "
               "never silently fulfilled by the same cached image." if self._automatic_assets_enabled() else ""),
            generate_schema,
            self._generate_or_reuse_icon,
            generate_tool.read_only,
        )
        for crop_name in ("extract_source_crop", "extract_source_crops"):
            if crop_name not in definitions:
                continue
            tool = definitions[crop_name]
            schema = json.loads(json.dumps(tool.schema))
            if crop_name == "extract_source_crop":
                bbox_schema = schema["properties"]["source_bbox"]
                schema["properties"]["visual_slot_id"] = {
                    "type": "string",
                    "description": "Exact source_crop visual slot ID from the saved representation ledger.",
                }
                if "visual_slot_id" not in schema["required"]:
                    schema["required"].append("visual_slot_id")
            else:
                item_schema = schema["properties"]["crops"]["items"]
                bbox_schema = item_schema["properties"]["source_bbox"]
                item_schema["properties"]["visual_slot_id"] = {
                    "type": "string",
                    "description": "Exact source_crop visual slot ID from the saved representation ledger.",
                }
                if "visual_slot_id" not in item_schema["required"]:
                    item_schema["required"].append("visual_slot_id")
            bbox_schema["description"] = (
                "Exactly [x, y, width, height] in source-image pixels; the third and fourth numbers are sizes, "
                "not x2/y2 coordinates. Require x+width<=source width and y+height<=source height."
            )
            definitions[crop_name] = ToolDef(
                tool.name,
                tool.description
                + " Coordinates are [x,y,width,height], never [x1,y1,x2,y2].",
                schema,
                tool.handler,
                tool.read_only,
            )
        rebuild_schema = definitions["rebuild_components"].schema
        element_schema = (
            rebuild_schema["properties"]["components"]["items"]["properties"]["elements"]["items"]
        )
        binding_properties = {
            "visual_slot_id": {
                "type": ["string", "null"],
                "description": (
                    "For every image2_icon or source_crop decision, the exact visual slot ID. "
                    "Leave null for elements that are not ledger-backed raster assets."
                ),
            },
            "asset_id": {
                "type": ["string", "null"],
                "description": (
                    "Exact asset_id returned by generate_icon or extract_source_crop for visual_slot_id."
                ),
            },
        }
        element_schemas = [
            element_schema,
            definitions["write_scene"].schema["properties"]["scene"]["properties"]["elements"]["items"],
            definitions["patch_scene"].schema["properties"]["ops"]["items"]["properties"]["value"],
        ]
        for schema in element_schemas:
            schema.setdefault("properties", {}).update(json.loads(json.dumps(binding_properties)))
            schema["description"] = str(schema.get("description") or "") + (
                " A raster-backed visual slot is valid only when an image element carries both visual_slot_id and "
                "asset_id and src exactly matches the audited run-local asset; text/emoji/primitives cannot substitute."
            )
        write_tool = definitions["write_scene"]
        definitions["write_scene"] = ToolDef(
            write_tool.name,
            write_tool.description
            + " Bind every source_crop/image2_icon ledger slot to one exact image element using visual_slot_id, "
            "asset_id, and the returned scene_src; the runtime rejects substitutions.",
            write_tool.schema,
            self._write_scene_with_slot_bindings,
            write_tool.read_only,
        )
        from scientific_fig_agent.automation.evolution_engineering import from_env
        if from_env() is not None or self._automatic_assets_enabled():
            definitions['inspect_scene_draft'] = ToolDef('inspect_scene_draft',
                'Inspect the durable rejected SceneSpec and its validation errors; not a delivered artifact.',
                obj({'base_draft_sha256': {'type': 'string'},
                     'element_ids': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 12},
                     'section': {'type': 'string', 'enum': ['elements', 'components', 'regions']},
                     'cursor': {'type': 'integer', 'minimum': 0}}),
                self._inspect_scene_draft, True)
            definitions['patch_scene_draft'] = ToolDef('patch_scene_draft',
                'Before the first scene commit, patch named existing element fields and/or explicitly replace regions/components '
                'metadata arrays. Update affected element references in the same transaction. Unmentioned elements '
                'are preserved; original full slot/scene validation is mandatory.',
                obj({'base_draft_sha256': {'type': 'string'}, 'edits': {'type': 'array', 'minItems': 0, 'maxItems': 32,
                     'items': obj({'id': {'type': 'string'}, 'fields': {'type': 'object', 'additionalProperties': True}},
                                  ['id', 'fields'])}, 'metadata_updates': {'type': 'object', 'additionalProperties': False,
                     'properties': {'regions': {'type': 'array', 'minItems': 1, 'maxItems': 256, 'items': {'type': 'object'}},
                                    'components': {'type': 'array', 'minItems': 1, 'maxItems': 256, 'items': {'type': 'object'}}}}},
                    ['base_draft_sha256']), self._patch_scene_draft)
            definitions['resolve_visual_slots'] = ToolDef('resolve_visual_slots',
                'Resolve 1-8 saved visual slot IDs through their declared icon/crop/native tools. '
                'Reuse existing assets; no route change. Do not repeat keys/concepts/crop coordinates.',
                obj({'visual_slot_ids': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 8}},
                    ['visual_slot_ids']), self._resolve_visual_slots)
        if self._automatic_assets_enabled():
            pending = self._pending_visual_slot_ids()
            definitions['resolve_visual_slots'] = ToolDef('resolve_visual_slots',
                'Execute only unattempted accepted asset routes. Existing asset paths are already supplied; '
                'there is no reuse decision. Attempted or failed routes and explicit replacement are rejected.',
                obj({'visual_slot_ids': {'type': 'array', 'items': {'type': 'string', 'enum': pending}, 'minItems': 1, 'maxItems': 8},
                     'intent': {'type': 'string', 'enum': ['reuse_or_generate', 'replace']}},
                    ['visual_slot_ids']), self._resolve_pending_visual_slots)
        component_schema = obj({
            "id": {"type": "string"},
            "region_id": {"type": "string"},
            "parent_component_id": {"type": ["string", "null"]},
            "type": {"type": "string"},
            "bbox": bbox,
            "importance": {"type": "string", "enum": ["primary", "secondary", "supporting"]},
            "render_strategy": {"type": "string", "enum": ["native", "image2_icon", "uploaded_photo", "hybrid"]},
        }, ["id", "region_id", "parent_component_id", "type", "bbox", "importance", "render_strategy"])
        relation_schema = obj({
            "id": {"type": "string"},
            "source": {"type": "string"},
            "target": {"type": "string"},
            "type": {"type": "string"},
            "label": {"type": "string"},
            "arrow": {"type": "boolean"},
        }, ["id", "source", "target", "type", "arrow"])
        definitions["replace_region_assembly"] = ToolDef(
            "replace_region_assembly",
            "Use only for a critic-classified contract error. Atomically replace the second-level components, related "
            "semantic relations and editable elements of exactly one failing first-level region; all other regions stay locked.",
            obj({
                "region_id": {"type": "string"},
                "components": {"type": "array", "items": component_schema, "minItems": 1, "maxItems": 6},
                "visual_slots": {"type": "array", "items": visual_slot_schema},
                "semantic_relations": {"type": "array", "items": relation_schema},
                "elements": {"type": "array", "items": element_schema, "minItems": 1},
                "visual_asset_identity_updates": declaration_schema(),
                "remove_visual_asset_identity_ids": {"type": "array", "maxItems": 64,
                    "uniqueItems": True, "items": {"type": "string"},
                    "description": "Explicitly retire shared-image declarations no longer used by rerouted slots. "
                        "Every old/new member must be in this same critic-named region; cross-region edits are refused."},
            }, ["region_id", "components", "visual_slots", "semantic_relations", "elements"]),
            self._replace_region_assembly,
        )
        definitions["repair_visual_assets"] = ToolDef("repair_visual_assets",
            "Regenerate only existing image2_icon assets inside current critic-named failing components. "
            "Keep the exact contract route, scientific identity, family and model routing. Include every shared "
            "placement. New versioned files never overwrite old pixels. One completed transaction costs one "
            "normal model repair and forces new render plus current-revision critic; never accepts the result.",
            obj({"revision": {"type": "integer", "minimum": 0},
                 "visual_slot_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                     "maxItems": 8, "uniqueItems": True}}, ["revision", "visual_slot_ids"]),
            self._repair_visual_assets)

        definitions['read_repair_context'] = ToolDef('read_repair_context',
            'Read the next unseen bounded page of critic issues, diagnostics and exact scene/contract fields. '
            'Call up to four times in one assistant turn; each call advances. Pages survive restarts; '
            'concatenate JSON fragments. Unavailable once complete.',
            obj({}, []), self._read_repair_context, False)
        definitions['read_repair_state'] = ToolDef('read_repair_state',
            'Mandatory after a rejected element ID: read consecutive bounded JSON pages of the current '
            'revision, exact legal IDs, full target scene atoms and contract. Concatenate fragments until '
            'complete=true, then replan the targeted mutation. Call up to four times in ONE assistant turn; '
            'the runtime executes these calls sequentially and each advances the durable cursor. '
            'This never guesses/matches IDs or clears '
            'the rejection limit. Unavailable unless a rejected-ID refresh is pending.',
            obj({}, []), self._read_repair_state, False)
        definitions['report_repair_blocked'] = ToolDef('report_repair_blocked',
            'Stop repair with an explicit unresolved reason; preserve draft, never mark accepted.',
            obj({'reason': {'type': 'string', 'enum': ['unsupported_action', 'conflicting_constraints',
                 'insufficient_evidence', 'budget_insufficient']},
                 'detail': {'type': 'string', 'minLength': 20}}, ['reason', 'detail']),
            self._report_repair_blocked, False)
        for name in self.MUTATING_REPAIR_TOOLS:
            if name in definitions:
                tool = definitions[name]
                definitions[name] = ToolDef(
                    tool.name,
                    tool.description + " This is charged against the single V10 model-repair budget.",
                    tool.schema,
                    self._tracked_repair_handler(name, self._bounded_handler(name, tool.handler)),
                    tool.read_only,
                )
        return definitions

    def _metadata_containment_proposal(self) -> dict[str, Any]:
        """Prepare only invisible parent bboxes; preserve every visible atom."""
        state = self.backend.state
        original = state.scene or {}
        repaired, actions = repair_component_metadata_containment(original, padding=0.0)
        repaired, diagnostic_actions = expand_diagnostic_component_metadata(repaired, state.diagnostics or {})
        actions.extend(diagnostic_actions)
        if repaired == original:
            return {'ok': True, 'changed': False, 'scene': original, 'actions': []}
        normalized = self.backend._normalize_scene(repaired)
        def without_parent_boxes(scene):
            value = deepcopy(scene)
            for collection in ('regions', 'components'):
                for row in value.get(collection, []):
                    if isinstance(row, dict):
                        row.pop('bbox', None)
            return value
        if without_parent_boxes(normalized) != without_parent_boxes(original):
            return {'ok': False, 'changed': False, 'error_code': 'metadata_prepare_changed_non_bbox_fields',
                    'error': 'Metadata preparation may change only region/component bboxes.'}
        errors = self.backend._validate_scene(normalized)
        if errors:
            return {'ok': False, 'changed': False, 'error_code': 'metadata_prepare_validation_failed',
                    'errors': errors[:40]}
        return {'ok': True, 'changed': normalized != original, 'scene': normalized, 'actions': actions}

    def _prepare_metadata_for_critic(self) -> dict[str, Any]:
        """Reach a bounded bbox-only fixed point before spending a critic pass.

        Expanding diagnostic region metadata may make previously excluded child
        extents eligible on the next pass. A single pass was therefore not a
        fixed point and made export discover another unreviewed metadata edit.
        """
        state = self.backend.state
        record = {"schema": "precritic-metadata-containment/v2", "model_calls_added": 0,
                  "revision_before": state.revision, "changed": False, "actions": [], "rounds": [], "ok": False}
        seen = {draft_digest(state.scene or {})}
        for index in range(5):
            proposal = self._metadata_containment_proposal()
            if proposal.get("ok") is not True:
                record.update({key: value for key, value in proposal.items() if key != "scene"})
                break
            if not proposal.get("changed"):
                record.update(ok=True, fixed_point=True, revision_after=state.revision)
                break
            if index == 4:
                record.update(error_code="metadata_prepare_fixed_point_not_reached", fixed_point=False)
                break
            signature = draft_digest(proposal["scene"])
            if signature in seen:
                record.update(error_code="metadata_prepare_cycle", fixed_point=False)
                break
            seen.add(signature)
            state.scene = proposal["scene"]
            state.revision += 1
            self.backend._invalidate_render_state()
            (self.run_dir / "scene.json").write_text(
                json.dumps(state.scene, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            render = self.backend._render_scene({})
            diagnostics = self._adaptive_diagnostics({}) if render.get("ok") is True else {}
            item = {"round": index + 1, "revision": state.revision, "actions": proposal.get("actions", []),
                    "render": render, "diagnostics_ok": diagnostics.get("ok") is True}
            record["rounds"].append(item)
            record["actions"].extend(proposal.get("actions", []))
            record.update(changed=True, revision_after=state.revision)
            diagnostic_path = self.run_dir / "diagnostics.json"
            if (render.get("ok") is not True or diagnostics.get("ok") is not True
                    or not diagnostic_path.is_file() or state.diagnostics_revision != state.revision):
                record.update(error_code="metadata_prepare_diagnostics_not_current")
                break
            shutil.copy2(diagnostic_path, self.run_dir / "candidates" /
                         f"revision_{state.revision:03d}" / "diagnostics.json")
            save_state = getattr(state, "save_state", None)
            if callable(save_state):
                save_state()
        (self.run_dir / "precritic_metadata_v10.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with (self.run_dir / "precritic_metadata_events_v10.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def _metadata_review_stop(self, result, *, phase):
        return {'status': 'failed', 'reason': 'metadata_requires_new_quality_review',
                'failure_class': 'final_revision_unreviewed', 'phase': phase, 'result': result,
                'operation_complete': False, 'execution_status': 'review_required',
                'requires_new_quality_review': True, 'automatic_recovery_pending': False,
                'strict_acceptance': {**self._strict_verdict(), 'accepted': False}}

    def _source_critic(self) -> dict[str, Any]:
        state = self.backend.state
        if self.critic_passes >= self.MAX_CRITIC_PASSES:
            return {
                "ok": False,
                "error": "bounded critic budget already consumed; export the best executable candidate",
                "critic_passes": self.critic_passes,
            }
        if not state.preview or not state.contract:
            return {"ok": False, "error": "render and Assembly Contract are required"}
        preparation = self._prepare_metadata_for_critic()
        if preparation.get('ok') is not True:
            return {'ok': False, 'requires_new_quality_review': True,
                    'error_code': 'precritic_metadata_prepare_failed', 'preparation': preparation}
        if not rasterization_matches(self.run_dir / "final.svg", state.preview):
            return {"ok": False, "error": "critic_preview_does_not_match_svg"}
        candidate_manifest = self.run_dir / "candidates" / f"revision_{state.revision:03d}" / "candidate_artifacts.json"
        # A paid review must describe an already durable rendered candidate.
        manifest = validate_candidate_assets(self.run_dir, candidate_manifest.parent)
        for name in ('scene.json', 'figure_contract.json', 'final.svg', 'final.png'):
            if hashlib.sha256((self.run_dir/name).read_bytes()).hexdigest() != manifest['files'][name]['sha256']:
                raise CandidateArtifactError('Current critic input differs from durable candidate: ' + name)
        regions = [
            {key: item.get(key) for key in ("id", "label", "role", "bbox")}
            for item in state.contract.get("regions", []) if isinstance(item, dict)
        ]
        components = [
            {key: item.get(key) for key in ("id", "region_id", "type", "bbox")}
            for item in state.contract.get("components", []) if isinstance(item, dict)
        ]
        prompt = (
            "ASSEMBLY CONTRACT REGIONS:\n" + json.dumps(regions, ensure_ascii=False)
            + "\nASSEMBLY CONTRACT COMPONENTS:\n" + json.dumps(components, ensure_ascii=False)
            + "\nVISUAL SLOT REPRESENTATION LEDGER:\n"
            + json.dumps(state.contract.get("visual_slots") or [], ensure_ascii=False)
            + "\nASSERTED SHARED VISUAL IDENTITIES (operator/model assertions, not verified facts; "
              "check scientific identity, appearance and each original placement concept/crop against the source):\n"
            + json.dumps(state.contract.get("visual_asset_identities") or [], ensure_ascii=False)
            + "\nRUN-LOCAL ICON CANDIDATES:\n"
            + json.dumps(self._load_icon_candidates(), ensure_ascii=False)
            + "\nSEMANTIC RELATIONS:\n" + json.dumps(state.contract.get("semantic_relations") or [], ensure_ascii=False)
            + "\nDETERMINISTIC HARD ERRORS:\n" + json.dumps([
                item for item in (state.diagnostics or {}).get("issues", [])
                if isinstance(item, dict) and item.get("severity") == "error"
            ], ensure_ascii=False)
            + "\nThis is critic pass " + str(self.critic_passes + 1)
            + ". The source image is authoritative for geometry, topology, and style."
        )
        prompt += sketch_handoff_guidance(self.input_payload)
        semantic = self._semantic_authority()
        if semantic:
            prompt += (
                "\nPROMPT-DERIVED SEMANTIC AUTHORITY (content accuracy/completeness only; never redesign geometry):\n"
                + semantic
            )
        images: list[tuple[str, Path]] = []
        source = self._source_observation_path()
        if source and source.is_file():
            images.append((self._source_observation_label(), source))
        images.append(("CURRENT RASTERIZED EDITABLE SVG", state.preview))
        montage = self.backend._region_montage()
        if montage and montage.is_file():
            images.append(("SOURCE VERSUS CURRENT BY FIRST-LEVEL REGION", montage))
        icon_sheet = self._icon_audit_sheet()
        if icon_sheet and icon_sheet.is_file():
            images.append(("RUN-GENERATED ICON CANDIDATES: LARGE AND 48 PX PREVIEWS", icon_sheet))
        report = self.backend._new_review_session(SOURCE_FIRST_CRITIC_SYSTEM).ask(
            prompt,
            self._prepare_provider_images(images),
            stage=f"v10.source_first_critic_r{state.revision}",
        )
        valid_regions = {str(item.get("id")) for item in state.contract.get("regions", []) if isinstance(item, dict)}
        normalized_failures = []
        for item in report.get("failing_regions", []) or []:
            if not isinstance(item, dict) or str(item.get("region_id") or "") not in valid_regions:
                continue
            entry = dict(item)
            entry["failure_level"] = (
                str(entry.get("failure_level") or "scene")
                if str(entry.get("failure_level") or "scene") in {"scene", "contract"}
                else "scene"
            )
            entry["failure_types"] = [str(value) for value in entry.get("failure_types", [])]
            normalized_failures.append(entry)
        named = {str(item.get("region_id")) for item in normalized_failures}
        component_regions = {
            str(item.get("id")): str(item.get("region_id"))
            for item in state.contract.get("components", []) if isinstance(item, dict)
        }
        for issue in (state.diagnostics or {}).get("issues", []):
            if not isinstance(issue, dict) or issue.get("severity") != "error":
                continue
            region_id = str(
                issue.get("region_id")
                or component_regions.get(str(issue.get("component_id") or ""))
                or ""
            )
            if not region_id or region_id in named:
                continue
            normalized_failures.append({
                "region_id": region_id,
                "severity": "blocking",
                "failure_level": "scene",
                "failure_types": ["deterministic_geometry"],
                "evidence": f"Executable diagnostic: {issue.get('code')}",
                "repair_scope": "Repair only the named region/component while preserving source topology.",
                "provenance": "deterministic_reconciliation",
            })
            named.add(region_id)
        report["failing_regions"] = normalized_failures
        if normalized_failures:
            report["accepted"] = False
        report["_revision"] = state.revision
        report["svg_sha256"] = hashlib.sha256((self.run_dir / "final.svg").read_bytes()).hexdigest()
        report["png_sha256"] = hashlib.sha256(state.preview.read_bytes()).hexdigest()
        report["render_fingerprint"] = self._file_fingerprint(state.preview)
        report["review_mode"] = "single_source_conditioned_visual_semantic_acceptance"
        report["critic_pass"] = self.critic_passes + 1
        validate_candidate_assets(self.run_dir, candidate_manifest.parent)
        report["candidate_artifacts_sha256"] = hashlib.sha256(candidate_manifest.read_bytes()).hexdigest()
        report["diagnostics_sha256"] = hashlib.sha256((candidate_manifest.parent / "diagnostics.json").read_bytes()).hexdigest()
        report["icon_pool_feedback"] = self._update_icon_pool_from_critic(report)
        state.critic_reports.append(report)
        self._budget["critic_passes"] = self.critic_passes + 1
        self._save_budget()
        path = self.run_dir / f"source_critic_r{state.revision}.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        legacy_path = self.run_dir / f"visual_critic_r{state.revision}.json"
        legacy_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        candidate = self.run_dir / "candidates" / f"revision_{state.revision:03d}"
        candidate.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, candidate / "source_critic.json")
        shutil.copy2(path, candidate / "visual_critic.json")
        contract_path = self.run_dir / "figure_contract.json"
        if contract_path.is_file():
            shutil.copy2(contract_path, candidate / "figure_contract.json")
        score = float(report.get("score") or 0)
        diagnostics_passed = bool(state.diagnostics and state.diagnostics.get("passed") is True)
        # A visually preferred candidate is not durable if it cannot satisfy
        # executable geometry/export requirements.  This prevents rollback to
        # a high-scoring but non-exportable revision.
        if diagnostics_passed and (state.best_revision is None or score >= state.best_score):
            state.best_revision = state.revision
            state.best_score = score
            (self.run_dir / "best_candidate.json").write_text(
                json.dumps({
                    "revision": state.revision,
                    "score": score,
                    "accepted": report.get("accepted"),
                    "diagnostics_passed": True,
                    "selection_basis": "executable_then_source_conditioned_critic",
                }, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return {"ok": True, "report": report}

    def _best_exportable_candidate(self) -> dict[str, Any] | None:
        """Choose durable best lexicographically: executable first, then critic score."""
        candidates: list[dict[str, Any]] = []
        for directory in sorted((self.run_dir / "candidates").glob("revision_*")):
            try:
                revision = int(directory.name.rsplit("_", 1)[1])
                diagnostics = json.loads((directory / "diagnostics.json").read_text(encoding="utf-8"))
                critic_path = directory / "source_critic.json"
                if not critic_path.is_file():
                    critic_path = directory / "visual_critic.json"
                critic = json.loads(critic_path.read_text(encoding="utf-8"))
                validate_candidate_assets(self.run_dir, directory, critic=critic, allow_legacy=True)
                candidate_scene = json.loads((directory / "scene.json").read_text(encoding="utf-8"))
                prepared, _ = repair_component_metadata_containment(candidate_scene, padding=0.0)
                prepared, _ = expand_diagnostic_component_metadata(prepared, diagnostics)
                if prepared != candidate_scene:
                    # A higher-scoring historical render is not exportable if
                    # export would require another unreviewed metadata edit.
                    # Keep its files and score; select only mechanically stable
                    # reviewed candidates under the unchanged ranking policy.
                    continue
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if diagnostics.get("passed") is not True:
                continue
            if not all((directory / name).is_file() for name in ("scene.json", "final.svg", "final.png")):
                continue
            candidates.append({
                "revision": revision,
                "score": float(critic.get("score") or 0),
                "accepted": bool(critic.get("accepted") is True),
            })
        if not candidates:
            return None
        return max(candidates, key=lambda item: (item["score"], item["revision"]))

    def _best_deterministically_repairable_candidate(self) -> dict[str, Any] | None:
        """Choose a high-scoring candidate with only safe last-mile errors."""
        candidates: list[dict[str, Any]] = []
        for directory in sorted((self.run_dir / "candidates").glob("revision_*")):
            try:
                revision = int(directory.name.rsplit("_", 1)[1])
                diagnostics = json.loads((directory / "diagnostics.json").read_text(encoding="utf-8"))
                critic_path = directory / "source_critic.json"
                if not critic_path.is_file():
                    critic_path = directory / "visual_critic.json"
                critic = json.loads(critic_path.read_text(encoding="utf-8"))
                validate_candidate_assets(self.run_dir, directory, critic=critic, allow_legacy=True)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            errors = [
                item for item in diagnostics.get("issues", [])
                if isinstance(item, dict) and item.get("severity") == "error"
            ]
            safe_codes = {"text_text_overlap", "element_escapes_component"}
            if not errors or any(item.get("code") not in safe_codes for item in errors):
                continue
            if not all((directory / name).is_file() for name in ("scene.json", "final.svg", "final.png")):
                continue
            candidates.append({
                "revision": revision,
                "score": float(critic.get("score") or 0),
                "accepted": bool(critic.get("accepted") is True),
                "repairable_errors": len(errors),
            })
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda item: (item["score"], -item["repairable_errors"], item["revision"]),
        )

    def _deterministic_last_mile(self, selected: dict[str, Any]) -> dict[str, Any]:
        state = self.backend.state
        before = state.diagnostics or {}
        repaired, actions = remove_exact_duplicate_text(state.scene or {}, before)
        repaired, text_actions = compact_diagnostic_text_overlaps(repaired, before)
        actions.extend(text_actions)
        # Zero padding is sufficient for the executable containment invariant
        # and avoids rejecting children that legitimately sit at a region edge.
        repaired, containment_actions = repair_component_metadata_containment(repaired, padding=0.0)
        actions.extend({"action": "expand_component_metadata_containment", **item}
                       for item in containment_actions)
        repaired, diagnostic_containment_actions = expand_diagnostic_component_metadata(repaired, before)
        actions.extend(diagnostic_containment_actions)
        result: dict[str, Any] = {
            "schema": "source_first_deterministic_last_mile/v1",
            "selected_candidate": selected,
            "model_calls_added": 0,
            "actions": actions,
            "passed": False,
        }
        if not actions:
            result["reason"] = "no_safe_deterministic_action"
        else:
            normalized = self.backend._normalize_scene(repaired)
            validation = self.backend._validate_scene(normalized)
            if validation:
                result["reason"] = "canonical_scene_validation_failed"
                result["validation_errors"] = validation[:40]
            else:
                state.scene = normalized
                state.revision += 1
                self.backend._invalidate_render_state()
                (self.run_dir / "scene.json").write_text(
                    json.dumps(normalized, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                render = self.backend._render_scene({})
                # Preserve the inherited distinction between executable
                # invariants and soft composition preferences.
                diagnostics = self._adaptive_diagnostics({}) if render.get("ok") is True else {}
                result.update({
                    "revision": state.revision,
                    "render": render,
                    "diagnostics_summary": diagnostics.get("summary"),
                    "passed": diagnostics.get("passed") is True,
                })
                # This is a new render, not a new model review. Keep the prior
                # critic's revision and dependency attestation immutable.
                result["reviewed_revision"] = (state.critic_reports[-1].get("_revision")
                                               if state.critic_reports else None)
                result["requires_new_quality_review"] = True
        (self.run_dir / "deterministic_last_mile_v10.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return result

    def _synchronize_restored_contract(self, selected: dict[str, Any], *, scene_draft_store=None) -> dict[str, Any]:
        """Restore the contract paired with a candidate, including old snapshots.

        New candidates store their exact contract.  Earlier runs did not, so
        the compatibility path reconciles component IDs from the restored
        scene while preserving current region metadata and every still-valid
        semantic relation.  This is needed after a later contract-level repair
        has changed the live contract.
        """
        state = self.backend.state
        scene_draft_store = scene_draft_store or self._scene_draft_store()
        scene_draft_store.summary()
        revision = int(selected["revision"])
        directory = self.run_dir / "candidates" / f"revision_{revision:03d}"
        exact = directory / "figure_contract.json"
        if exact.is_file():
            contract = json.loads(exact.read_text(encoding="utf-8"))
            mode = "exact_candidate_contract"
        else:
            contract = json.loads(json.dumps(state.contract or {}))
            existing = {
                str(item.get("id")): item
                for item in contract.get("components", [])
                if isinstance(item, dict)
            }
            components = []
            for raw in (state.scene or {}).get("components", []):
                if not isinstance(raw, dict) or not raw.get("id"):
                    continue
                item = json.loads(json.dumps(existing.get(str(raw["id"])) or raw))
                item.setdefault("parent_component_id", None)
                item.setdefault("importance", "primary")
                item.setdefault("render_strategy", "native")
                components.append(item)
            contract["components"] = components
            valid_ids = {str(item.get("id")) for item in components}
            contract["semantic_relations"] = [
                item for item in contract.get("semantic_relations", [])
                if isinstance(item, dict)
                and str(item.get("source")) in valid_ids
                and str(item.get("target")) in valid_ids
            ]
            layout = contract.get("layout_system") or {}
            for key in ("alignment_groups", "scale_groups"):
                for group in layout.get(key, []) or []:
                    if isinstance(group, dict):
                        group["component_ids"] = [
                            value for value in group.get("component_ids", [])
                            if str(value) in valid_ids
                        ]
            density = layout.get("component_density_targets")
            if isinstance(density, dict):
                layout["component_density_targets"] = {
                    key: value for key, value in density.items() if str(key) in valid_ids
                }
            contract["layout_system"] = layout
            mode = "backward_compatible_component_reconciliation"
        state.contract = contract
        (self.run_dir / "figure_contract.json").write_text(
            json.dumps(contract, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        retirement = scene_draft_store.retire(contract, scene=state.scene,
            revision=state.revision, reason='candidate_restore')
        record = {"revision": revision, "mode": mode, "components": len(contract.get("components", [])),
                  "scene_draft_retirement": retirement}
        (self.run_dir / "restored_contract_v10.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return record

    def _snapshot_first_render(self) -> None:
        if self.first_render_dir.exists():
            return
        if not rasterization_matches(self.run_dir / "final.svg", self.run_dir / "final.png"):
            return
        # Publish the complete pair and its byte attestation together. A crash
        # halfway through copying must not make an incomplete snapshot appear
        # permanent, and delivery must not have to rerender its retained PNG.
        staged = Path(tempfile.mkdtemp(prefix=".first-render-", dir=self.run_dir))
        try:
            for name in ("final.svg", "final.png", "final.raster.json", "scene.json",
                         "figure_contract.json", "diagnostics.json"):
                source = self.run_dir / name
                if source.is_file():
                    shutil.copy2(source, staged / name)
            (staged / "manifest.json").write_text(
                json.dumps({
                    "revision": self.backend.state.revision,
                    "model_calls": model_call_count(self.run_dir),
                    "time": datetime.now(timezone.utc).isoformat(),
                    "delivery_guarantee": "first successful render retained",
                }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            staged.rename(self.first_render_dir)
        finally:
            if staged.exists():
                shutil.rmtree(staged)

    def _strict_verdict(self) -> dict[str, Any]:
        state = self.backend.state
        latest = state.critic_reports[-1] if state.critic_reports else {}
        diagnostics_passed = bool(state.diagnostics and state.diagnostics.get("passed") is True)
        svg, png = self.run_dir / "final.svg", self.run_dir / "final.png"
        content_bound = bool(rasterization_matches(svg, png)
            and latest.get("svg_sha256") == hashlib.sha256(svg.read_bytes()).hexdigest()
            and latest.get("png_sha256") == hashlib.sha256(png.read_bytes()).hexdigest())
        candidate_binding_error = None
        try:
            validate_candidate_assets(self.run_dir, self.run_dir / "candidates" / f"revision_{int(latest.get('_revision', state.revision)):03d}",
                                      critic=latest, allow_legacy=False)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            candidate_binding_error = str(exc)
        accepted = bool(
            latest.get("accepted") is True
            and int(latest.get("_revision", -1)) == state.revision
            and diagnostics_passed
            and getattr(state, "diagnostics_revision", None) == state.revision
            and content_bound and candidate_binding_error is None
        )
        return {
            "accepted": accepted,
            "critic_score": latest.get("score"),
            "critic_passes": self.critic_passes,
            "model_repairs_used": self.model_repairs_used,
            "diagnostics_passed": diagnostics_passed,
            "critic_artifact_hashes_match": content_bound,
            "critic_revision_matches_delivery": int(latest.get("_revision", -1)) == state.revision,
            "candidate_dependency_binding_valid": candidate_binding_error is None,
            "candidate_dependency_binding_error": candidate_binding_error,
            "svg_sha256": latest.get("svg_sha256"),
            "png_sha256": latest.get("png_sha256"),
            "remaining_issues": latest.get("failing_regions") or [],
            "repair_blocker": (self._repair_execution_blocker() or
                               (self._repair_progress().data["blocked"]
                                if (self.run_dir / "repair_progress.json").exists() else None)),
        }

    def _run_automatic_phase(self):  # type: ignore[override]
        phase = self._phase()
        started = time.perf_counter()
        if phase == "assets_and_build":
            return self._prepare_visual_assets_automatically()
        if phase == "render":
            ran, terminal = super()._run_automatic_phase()
            self._snapshot_first_render()
            return ran, terminal
        if phase == "visual_review":
            result = self._source_critic()
            self.backend.last_extra_images = []
            self._append_automatic_event(phase, result, time.perf_counter() - started)
            if result.get("ok") is not True:
                if result.get('requires_new_quality_review'):
                    return True, self._metadata_review_stop(result, phase=phase)
                return True, {
                    "status": "complete" if (self.run_dir / "final.svg").is_file() else "retry_queued",
                    "reason": "merged_source_critic_failed",
                    "phase": phase,
                    "result": result,
                }
            if self._phase() == "local_repair":
                self._rotate_context("single bounded source-conditioned repair")
            return True, None
        if phase == "export":
            # A permitted repair may regress. Export the durable source-scored
            # best rather than the final attempted revision.  Executable
            # diagnostics are a hard prerequisite before critic score.
            state = self.backend.state
            exportable = self._best_exportable_candidate()
            repairable = None if exportable is not None else self._best_deterministically_repairable_candidate()
            selected = exportable or repairable
            if selected is not None:
                state.best_revision = int(selected["revision"])
                state.best_score = float(selected["score"])
            if selected is not None and int(selected["revision"]) != state.revision:
                scene_draft_store = self._scene_draft_store()
                scene_draft_store.summary()
                rollback = self.backend._restore_best_candidate()
                if rollback.get("restored") is not True:
                    self._append_automatic_event(phase, rollback, time.perf_counter() - started)
                    return True, {"status":"complete" if (self.run_dir/"final.svg").is_file() else "retry_queued",
                        "reason":"candidate_restore_failed","failure_class":"render_or_export","result":rollback}
                contract_restore = self._synchronize_restored_contract(selected,
                    scene_draft_store=scene_draft_store)
                (self.run_dir / "bounded_best_restore_v10.json").write_text(
                    json.dumps({
                        **rollback,
                        "contract_restore": contract_restore,
                        "selection_policy": (
                            "diagnostics_passed_then_source_critic_score"
                            if exportable is not None
                            else "safe_deterministic_repairability_then_source_critic_score"
                        ),
                        "selected": selected,
                    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            if selected is not None:
                directory = self.run_dir / "candidates" / f"revision_{int(selected['revision']):03d}"
                critic_path = directory / "source_critic.json"
                if not critic_path.is_file(): critic_path = directory / "visual_critic.json"
                critic = json.loads(critic_path.read_text())
                manifest = validate_candidate_assets(self.run_dir, directory, critic=critic, allow_legacy=True)
                previous_binding = getattr(self.backend, "_restored_export_binding", None) or {}
                if int(selected['revision']) == state.revision:
                    # Working assets can change before a new scene is committed.
                    # Export the selected render's dependencies even in this same-revision case.
                    payload, _ = candidate_restore_payload(self.run_dir, directory, critic=critic)
                    assets = {self.run_dir.resolve()/row['run_relative_path']:
                        payload[self.run_dir.resolve()/row['run_relative_path']] for row in manifest['assets']}
                    changed = {path:raw for path,raw in assets.items() if not path.is_file() or path.read_bytes()!=raw}
                    if changed:
                        previous_binding['transaction'] = restore_candidate_assets(self.run_dir, changed)
                self.backend._restored_export_binding = {**previous_binding,
                    "source_revision":int(selected['revision']),"current_revision":state.revision,
                    "reviewed_selection":repairable is None,
                    "candidate_manifest_path":str(directory/"candidate_artifacts.json"),
                    "candidate_manifest_sha256":hashlib.sha256((directory/"candidate_artifacts.json").read_bytes()).hexdigest(),
                    "selected_critic_path":str(critic_path),"selected_critic_sha256":hashlib.sha256(critic_path.read_bytes()).hexdigest(),
                    "svg_sha256":manifest['files']['final.svg']['sha256'],"png_sha256":manifest['files']['final.png']['sha256']}
            metadata_check = self._metadata_containment_proposal()
            if metadata_check.get('ok') is not True or metadata_check.get('changed'):
                evidence = {key: value for key, value in metadata_check.items() if key != 'scene'}
                evidence['requires_new_quality_review'] = True
                self._append_automatic_event(phase, evidence, time.perf_counter() - started)
                return True, self._metadata_review_stop(evidence, phase=phase)
            if repairable is not None:
                saved_binding = getattr(self.backend, "_restored_export_binding", None)
                self._deterministic_last_mile(repairable)
                self.backend._restored_export_binding = saved_binding
            result = self.backend._export_outputs({})
            self.backend.last_extra_images = []
            self._append_automatic_event(phase, result, time.perf_counter() - started)
            if result.get("ok") is not True:
                return True, {
                    "status": "complete" if (self.run_dir / "final.svg").is_file() else "retry_queued",
                    "reason": result.get("reason") or "editable_export_failed",
                    "phase": phase,
                    "result": result,
                    # Preserve byte-bound issues even when native SVG exists
                    # but the stricter export gate declines publication.
                    "strict_acceptance": self._strict_verdict(),
                    "quality_status": "review_recommended",
                }
            return True, None
        if phase == "finish":
            verdict = self._strict_verdict()
            state = self.backend.state
            state.acceptance = {
                **verdict,
                "_revision": state.revision,
                "review_mode": "merged_source_critic_v10",
            }
            (self.run_dir / "acceptance.json").write_text(
                json.dumps(state.acceptance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            result = {
                "ok": True,
                "status": "complete",
                "run_dir": str(self.run_dir),
                "svg": str(self.run_dir / "final.svg"),
                "png": str(self.run_dir / "final.png"),
                "pptx": str(self.run_dir / "final.pptx"),
                "strict_acceptance": verdict,
                "quality_status": "accepted" if verdict["accepted"] else "review_recommended",
                "artifact_status": "editable_ready",
                "controller_turns": self.turn,
                "automatic_steps": self._automatic_step_count,
                "profile": self.profile,
            }
            self._append_automatic_event(phase, result, time.perf_counter() - started)
            return True, result
        return False, None

    def _stop_for_execution_guard(self, reason: str, model_turn: int) -> dict[str, Any]:
        internal = super()._stop_for_execution_guard(reason, model_turn)
        if not substantive_editable_svg(self.run_dir / "final.svg"):
            return internal
        return {
            **internal,
            "status": "complete",
            "artifact_status": "editable_ready",
            "quality_status": "review_recommended",
            "strict_acceptance": self._strict_verdict(),
            "internal_stop_reason": reason,
        }

    def _failure_report(self, result: dict[str, Any]) -> dict[str, Any]:
        svg = (self.run_dir / "final.svg").is_file()
        png = (self.run_dir / "final.png").is_file()
        pptx = (self.run_dir / "final.pptx").is_file()
        reason = str(result.get("reason") or result.get("internal_stop_reason") or "")
        if not svg and "sketch" in reason:
            failure_class = "source_preflight_provider"
        elif not svg and self.backend.state.scene is None:
            failure_class = "assembly_planning_or_provider"
        elif not svg or "export_failed" in reason:
            failure_class = "render_or_export"
        elif result.get("artifact_status") == "editable_draft" or result.get("quality_status") == "fallback_draft":
            failure_class = "fallback_artifact_review_required"
        elif result.get("quality_status") == "review_recommended":
            failure_class = "strict_acceptance_not_reached"
        else:
            failure_class = "none"
        fallback = bool(
            result.get("quality_status") == "fallback_draft"
            or result.get("artifact_status") == "editable_draft"
            or result.get("fallback_artifact")
        )
        report = {
            "schema": "scientific_figure_outcome/v10",
            "public_generation_success": bool(svg and not fallback),
            "strict_quality_accepted": bool((result.get("strict_acceptance") or {}).get("accepted")),
            "failure_class": failure_class,
            "artifact_state": {
                "svg": svg,
                "png": png,
                "pptx": pptx,
                "editable": bool(svg and native_editable_svg(self.run_dir / "final.svg")),
                "fallback": fallback,
            },
            "repair_budget": self._budget,
            "model_calls": model_call_count(self.run_dir),
            "result_status": result.get("status"),
            "internal_reason": reason or None,
            "automatic_recovery_pending": bool(result.get("pending_repair_checkpoint") or
                (fallback and not (result.get("budget_stop") or result.get("request_window_exhaustion")))),
        }
        if result.get("controller_transport_failure") or result.get("controller_transport_diagnostic_failure"):
            report.update(operation_complete=False, execution_status="interrupted",
                unresolved_local_repair=True, automatic_recovery_pending=False,
                failure_class=result.get("failure_class") or "transport_evidence_failure")
        if result.get("repair_blocker"):
            report.update(public_generation_success=False, operation_complete=False,
                execution_status="blocked", unresolved_local_repair=True,
                automatic_recovery_pending=False, failure_class="repair_execution_failed",
                repair_blocker=deepcopy(result["repair_blocker"]))
        if result.get('requires_new_quality_review'):
            report.update(public_generation_success=False, operation_complete=False,
                execution_status='review_required', automatic_recovery_pending=False,
                failure_class='final_revision_unreviewed', requires_new_quality_review=True)
        if result.get("image_refusal_failure"):
            report.update(public_generation_success=False, operation_complete=False,
                execution_status="failed", automatic_recovery_pending=False,
                strict_quality_accepted=False, failure_class="image_response_refused",
                image_refusal_failure=deepcopy(result["image_refusal_failure"]))
        if result.get("image_execution_failure"):
            report.update(public_generation_success=False, operation_complete=False,
                execution_status="interrupted", automatic_recovery_pending=False,
                failure_class="image_execution_uncertain",
                image_execution_failure=deepcopy(result["image_execution_failure"]))
        if result.get('stream_recovery_failure'):
            report.update(public_generation_success=False, operation_complete=False,
                execution_status='interrupted', automatic_recovery_pending=False,
                failure_class='stream_recovery_failed',
                stream_recovery_failure=deepcopy(result['stream_recovery_failure']))
        if result.get('local_harness_failure'):
            report.update(public_generation_success=False, operation_complete=False,
                execution_status='failed', automatic_recovery_pending=False,
                strict_quality_accepted=False, failure_class='local_harness_error',
                local_harness_failure=deepcopy(result['local_harness_failure']))
        if result.get('controller_tool_protocol_failure'):
            report.update(public_generation_success=False, operation_complete=False,
                execution_status='failed', automatic_recovery_pending=False,
                strict_quality_accepted=False, failure_class='controller_tool_protocol_exhausted',
                controller_tool_protocol_failure=deepcopy(result['controller_tool_protocol_failure']))
        if result.get('language_request_failure'):
            report.update(public_generation_success=False, operation_complete=False,
                execution_status='interrupted', automatic_recovery_pending=False,
                strict_quality_accepted=False, failure_class='language_request_replay_failed',
                language_request_failure=deepcopy(result['language_request_failure']))
        (self.run_dir / "run_outcome_v10.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return report

    def _pending_local_repair_checkpoint(self, result: dict[str, Any]) -> dict[str, Any] | None:
        """Attest actual permitted work at a per-launch controller checkpoint."""
        from scientific_fig_agent.automation.evolution_runtime import active_policy, policy_hash
        policy = active_policy()
        self._pending_checkpoint_error = None
        if (not policy or result.get("status") != "incomplete_but_resumable"
                or result.get("phase") != "local_repair" or result.get("reason")
                or result.get("budget_stop") or result.get("request_window_exhaustion")
                or result.get("fallback_artifact") or self._phase() != "local_repair"
                or not self._model_repair_allowed()):
            return None
        verdict = self._strict_verdict()
        if verdict.get("accepted"):
            return None
        resume = local_repair_resume_evidence(self.run_dir)
        if resume is None or not substantive_editable_svg(self.run_dir / "final.svg"):
            # Actual permitted work exists, but a new process cannot safely
            # restore it. Do not collapse invalid evidence into no pending work.
            self._pending_checkpoint_error = {"reason": "invalid_checkpoint_evidence",
                "underlying_status": result["status"], "phase": "local_repair",
                "repair_allowed": True, "automatic_recovery_pending": False}
            return None
        record = {"schema": "scifig-pending-local-repair-checkpoint/v1",
                  "revision": MANUAL_CHECKPOINT_CONTINUATION_REVISION, "pending": True,
                  "underlying_status": result["status"], "phase": "local_repair",
                  "controller_turns": result.get("controller_turns"), "repair_allowed": True,
                  "strict_quality_accepted": False, "policy_sha256": policy_hash(policy),
                  "model_repairs_used": self.model_repairs_used, "max_model_repairs": self.MAX_MODEL_REPAIRS,
                  "critic_passes": self.critic_passes, "max_critic_passes": self.MAX_CRITIC_PASSES,
                  "model_calls": model_call_count(self.run_dir),
                  "resume_evidence": {key: value for key, value in resume.items() if key != "checkpoint_files"},
                  "checkpoint_files": resume["checkpoint_files"]}
        record["checkpoint_sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return record

    def run(self) -> dict[str, Any]:
        from scientific_fig_agent.api.internal_json_transport import InternalJSONCaseBudgetStop, InternalJSONOutputError, InternalJSONLocalLimitError
        from scientific_fig_agent.automation.sol_figure_agent_v3 import ControllerTransportFailure
        recovery_failure = None
        try:
            try:
                previous_protocol_stop = self._controller_tool_protocol_stop()
                if previous_protocol_stop is not None:
                    result = {'status': 'failed', 'reason': 'controller_tool_protocol_exhausted',
                        'failure_class': 'controller_tool_protocol_exhausted',
                        'controller_tool_protocol_failure': previous_protocol_stop,
                        'operation_complete': False, 'execution_status': 'failed',
                        'automatic_recovery_pending': False, 'run_dir': str(self.run_dir)}
                else:
                    result = super().run()
            except Exception as exc:
                if getattr(exc, '_scifig_stream_recovery_child_failure', False):
                    recovery_failure = {'error_type': type(exc).__name__,
                        'output_failure': getattr(exc, '_scifig_output_failure', None),
                        'detail': str(exc), 'automatic_recovery_pending': False}
                raise
        except ImageResponseRefused as exc:
            failure = deepcopy(getattr(exc, "_scifig_image_failure", None) or {
                "failure_class": "image_response_refused", "provider_refusal": None,
                "operation_complete": False, "execution_outcome": "failed", "automatic_retry_eligible": False})
            result = {"status": "failed", "reason": "image_response_refused",
                "failure_class": "image_response_refused", "image_refusal_failure": failure,
                "operation_complete": False, "execution_status": "failed",
                "public_generation_success": False, "automatic_recovery_pending": False,
                "run_dir": str(self.run_dir)}
        except ImageExecutionUncertain as exc:
            failure = image_execution_failure(exc)
            result = {"status": "failed", "reason": "image_execution_uncertain",
                "failure_class": "image_execution_uncertain", "image_execution_failure": failure,
                "phase": failure.get("phase") or "asset_preparation", "operation_complete": False,
                "execution_status": "interrupted", "automatic_recovery_pending": False,
                "run_dir": str(self.run_dir)}
        except ControllerTransportFailure as exc:
            result = {"status": "failed", "reason": "controller_transport_failed",
                "failure_class": "transport_interrupted", "controller_transport_failure": exc.evidence,
                "execution_status": "interrupted", "operation_complete": False,
                "unresolved_local_repair": True, "automatic_recovery_pending": False,
                "phase": exc.evidence["phase"], "detail": str(exc), "run_dir": str(self.run_dir)}
        except InternalJSONCaseBudgetStop as exc:
            result = {
                "status": "budget_exhausted", "reason": "case_request_budget_reserved",
                "failure_class": "request_budget_exhausted", "budget_stop": exc.to_record(),
                "detail": str(exc), "automatic_recovery_pending": False,
                "run_dir": str(self.run_dir),
            }
        except InternalJSONLocalLimitError as exc:
            window = getattr(exc, "_scifig_case_window_exhausted", None)
            if window is not None:
                result = {"status": "budget_exhausted", "reason": "case_request_window_exhausted",
                    "failure_class": "request_budget_exhausted", "request_window_exhaustion": window,
                    "detail": str(exc), "automatic_recovery_pending": False, "run_dir": str(self.run_dir)}
            else:
                request_limit = internal_request_limit_failure(exc)
                result = {"status": "retry_queued", "reason": "internal_request_limit_failed",
                    "failure_class": exc._scifig_output_failure,
                    "request_limit_failure": request_limit,
                    "detail": f"{type(exc).__name__}: {exc}", "run_dir": str(self.run_dir)}
        except InternalJSONOutputError as exc:
            # Preserve the existing retry/launch path and paid receipt. A known
            # model output failure is not an unhandled implementation exception.
            result = {
                "status": "retry_queued", "reason": "model_output_failed",
                "failure_class": exc._scifig_output_failure,
                "model_output_failure": getattr(exc, "_scifig_output_evidence", None),
                "detail": f"{type(exc).__name__}: {exc}", "run_dir": str(self.run_dir),
            }
            if exc._scifig_output_failure == 'controller_tool_protocol_exhausted':
                evidence = deepcopy(getattr(exc, '_scifig_output_evidence', None) or {})
                evidence['reason'] = 'controller_tool_protocol_exhausted'
                # Tool-protocol recovery already spent its bounded feedback
                # turns. A real retained SVG must not make that interruption
                # look like a normally completed exported workflow.
                result.update(status='failed', reason='controller_tool_protocol_exhausted',
                    controller_tool_protocol_failure=evidence, operation_complete=False,
                    execution_status='failed', public_generation_success=False,
                    automatic_recovery_pending=False)
                stop = self.run_dir / 'controller_tool_protocol_stop.json'
                if not stop.exists():
                    staged = stop.with_suffix('.tmp')
                    staged.write_text(json.dumps({'schema': 'scifig-controller-tool-protocol-stop/v1',
                        'revision': getattr(self.backend.state, 'revision', None),
                        'evidence': evidence}, ensure_ascii=False, indent=2) + '\n')
                    staged.replace(stop)
        except CandidateArtifactError as exc:
            result = {"status":"retry_queued","reason":"candidate_artifact_error","failure_class":"render_or_export",
                      "detail":str(exc),"run_dir":str(self.run_dir)}
        except Exception as exc:  # pragma: no cover - defensive outer boundary
            result = {
                "status": "failed",
                "reason": "unhandled_harness_exception",
                "failure_class": "local_harness_error",
                "operation_complete": False, "execution_status": "failed",
                "public_generation_success": False, "automatic_recovery_pending": False,
                "local_harness_failure": {"error_type": type(exc).__name__},
                "detail": f"{type(exc).__name__}: {exc}",
                "run_dir": str(self.run_dir),
            }
            replay_failure = getattr(exc, '_scifig_request_replay_exhausted', None)
            if isinstance(replay_failure, dict):
                # SDK HTTP/account/connection exceptions can escape without a
                # specialized transport wrapper. The bounded request owner
                # already classified their two failed sends; preserve that
                # provider failure instead of calling it an implementation bug.
                result.pop('local_harness_failure', None)
                result.update(reason='language_request_replay_failed',
                    failure_class='language_request_replay_failed', execution_status='interrupted',
                    language_request_failure={**deepcopy(replay_failure), 'error_type': type(exc).__name__})
            diagnostic_error = getattr(exc, "_scifig_controller_transport_evidence_error", None)
            if diagnostic_error:
                result.pop('local_harness_failure', None)
                result.pop('language_request_failure', None)
                result.update(status="failed", reason="controller_transport_evidence_failed",
                    controller_transport_diagnostic_failure=diagnostic_error, failure_class="transport_evidence_failure", execution_status="interrupted",
                    operation_complete=False, unresolved_local_repair=True, automatic_recovery_pending=False)
        recovery_stopped = recovery_failure is not None
        if recovery_stopped:
            # A replacement stream's provider failure is already typed by its
            # journal; a defensive outer catch must not relabel it as a local bug.
            result.pop('local_harness_failure', None)
            result.pop('language_request_failure', None)
            result.update(status='failed', reason='stream_recovery_failed',
                failure_class='stream_recovery_failed', stream_recovery_failure=recovery_failure,
                operation_complete=False, public_generation_success=False, execution_status='interrupted',
                automatic_recovery_pending=False)
        transport_stopped = bool(result.get("controller_transport_failure") or result.get("controller_transport_diagnostic_failure"))
        image_stopped = bool(result.get("image_execution_failure"))
        image_refused = bool(result.get("image_refusal_failure"))
        local_stopped = bool(result.get('local_harness_failure'))
        language_stopped = bool(result.get('language_request_failure'))
        protocol_stopped = bool(result.get('controller_tool_protocol_failure') is not None)
        # The controller can stop immediately after saving a complete scene.
        # Finish that deterministic render in this invocation before deciding
        # whether model work needs a resume. Never substitute another drawing.
        if not substantive_editable_svg(self.run_dir / "final.svg") and self.backend.state.scene:
            try:
                rendered = self.backend._render_scene({})
                result["mechanical_render_recovery"] = rendered
            except Exception as exc:
                result["mechanical_render_error"] = f"{type(exc).__name__}: {exc}"
                if (result.get("budget_stop") or result.get("request_window_exhaustion") or transport_stopped):
                    # Exhausted model time cannot conceal a real local renderer
                    # failure. Keep both causes; no extra model launch is useful.
                    result.update(status="failed", reason="mechanical_render_failed",
                        failure_class="render_or_export", detail=result["mechanical_render_error"])
        if (not substantive_editable_svg(self.run_dir / "final.svg") and not transport_stopped
                and not image_stopped and not image_refused and not recovery_stopped and not local_stopped and not language_stopped
                and not protocol_stopped):
            fallback = write_native_svg_fallback(
                self.run_dir,
                getattr(self, "input_payload", None),
                reason=str(result.get("reason") or "downstream harness did not produce an editable SVG"),
            )
            result = {
                **result,
                # A placeholder never counts as a successful generation. Only
                # a case with a remaining request window may queue model work.
                "status": result.get("status") if (result.get("budget_stop") or result.get("request_window_exhaustion")) else "retry_queued",
                "artifact_status": "editable_draft",
                "quality_status": "fallback_draft",
                "strict_acceptance": {
                    "accepted": False,
                    "reasons": [
                        ("case request budget exhausted without a native SVG; temporary fallback is not a delivery"
                         if (result.get("budget_stop") or result.get("request_window_exhaustion")) else
                         "normal downstream path did not produce a native SVG; temporary fallback emitted and automatic recovery queued"),
                    ],
                },
                "fallback_artifact": fallback,
            }
        pending_repair = self._pending_local_repair_checkpoint(result)
        checkpoint_error = self._pending_checkpoint_error
        if checkpoint_error:
            result.update(reason="invalid_checkpoint_evidence", checkpoint_continuation_error=checkpoint_error,
                          artifact_status="editable_ready", quality_status="review_recommended",
                          strict_acceptance=self._strict_verdict(), automatic_recovery_pending=False)
        if pending_repair:
            result.update(pending_repair_checkpoint=pending_repair, reason="controller_turn_checkpoint",
                          artifact_status="editable_ready", quality_status="review_recommended",
                          strict_acceptance=self._strict_verdict(), automatic_recovery_pending=True)
        if (
            result.get("status") != "complete"
            and not transport_stopped
            and not image_stopped
            and not image_refused
            and not recovery_stopped
            and not local_stopped
            and not language_stopped
            and not protocol_stopped
            and not pending_repair and not checkpoint_error
            and (self.run_dir / "final.svg").is_file()
            and result.get("quality_status") != "fallback_draft"
            and not result.get("fallback_artifact")
            and not result.get('requires_new_quality_review')
        ):
            result = {
                **result,
                "status": "complete",
                "artifact_status": "editable_ready",
                "quality_status": "review_recommended",
                "strict_acceptance": self._strict_verdict(),
            }
        result["harness_version"] = "v10-source-first-bounded"
        if transport_stopped:
            result["strict_acceptance"] = {**self._strict_verdict(), "accepted": False}
            result.update(operation_complete=False, execution_status="interrupted",
                          unresolved_local_repair=True, automatic_recovery_pending=False)
        if image_refused:
            result.update(status="failed", strict_acceptance={**self._strict_verdict(), "accepted": False},
                          operation_complete=False, execution_status="failed", public_generation_success=False,
                          automatic_recovery_pending=False)
        if image_stopped:
            result.update(status="failed", strict_acceptance={**self._strict_verdict(), "accepted": False},
                          operation_complete=False, execution_status="interrupted",
                          automatic_recovery_pending=False)
        if recovery_stopped:
            result.update(status='failed', strict_acceptance={**self._strict_verdict(), 'accepted': False},
                          operation_complete=False, execution_status='interrupted',
                          automatic_recovery_pending=False)
        if protocol_stopped:
            result.update(status='failed', reason='controller_tool_protocol_exhausted',
                strict_acceptance={**self._strict_verdict(), 'accepted': False},
                failure_class='controller_tool_protocol_exhausted', operation_complete=False,
                execution_status='failed', public_generation_success=False,
                automatic_recovery_pending=False)
        repair_blocker = (self._repair_execution_blocker() or
                          (self._repair_progress().data.get('blocked')
                           if (self.run_dir / 'repair_progress.json').exists() else None))
        if repair_blocker:
            result.update(status="failed", reason="repair_rejection_limit_reached",
                failure_class="repair_execution_failed", operation_complete=False,
                execution_status="blocked", unresolved_local_repair=True,
                automatic_recovery_pending=False, repair_blocker=deepcopy(repair_blocker),
                strict_acceptance={**self._strict_verdict(), "accepted": False})
        delivery = package_best_available(self.run_dir, result)
        strict = result.get("strict_acceptance") or self._strict_verdict()
        if delivery.get("public_status") == "ready" and not bool(strict.get("accepted")):
            fallback = result.get("artifact_status") == "editable_draft" or bool(result.get("fallback_artifact"))
            delivery["quality_status"] = "fallback_draft" if fallback else "review_recommended"
            delivery["user_message"] = (
                "原生可编辑 SVG 保底草稿已生成；严格来源一致性检查未完成，正式发表前请快速复核。"
                if fallback
                else "原生可编辑 SVG 初稿已生成；严格来源一致性检查仍有局部建议，正式发表前请快速复核。"
            )
            (self.run_dir / "delivery.json").write_text(
                json.dumps(delivery, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        if transport_stopped:
            delivery.update(reason=result.get("reason"), execution_status="interrupted",
                operation_complete=False, unresolved_local_repair=True,
                strict_quality_accepted=False, automatic_recovery_pending=False,
                user_message="请求传输中断，修复流程未完成；保留实际已有图稿供查看和评分，未自动重试该请求。")
            (self.run_dir / "delivery.json").write_text(json.dumps(delivery, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if image_refused:
            delivery.update(reason="image_response_refused", failure_class="image_response_refused",
                image_refusal_failure=deepcopy(result["image_refusal_failure"]), execution_status="failed",
                operation_complete=False, public_generation_success=False, strict_quality_accepted=False,
                automatic_recovery_pending=False,
                user_message="图像模型明确拒绝了当前请求；保留已有真实素材或图稿，未换 key 或模型重试。")
            (self.run_dir / "delivery.json").write_text(
                json.dumps(delivery, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if image_stopped:
            delivery.update(reason=result["reason"], failure_class="image_execution_uncertain",
                image_execution_failure=deepcopy(result["image_execution_failure"]),
                execution_status="interrupted", operation_complete=False,
                public_generation_success=False, strict_quality_accepted=False,
                automatic_recovery_pending=False,
                user_message="图像请求响应未完成，执行及费用未知；保留已有素材或图稿，未自动重试。")
            (self.run_dir / "delivery.json").write_text(
                json.dumps(delivery, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if recovery_stopped:
            delivery.update(reason=result['reason'], failure_class='stream_recovery_failed',
                stream_recovery_failure=recovery_failure, execution_status='interrupted',
                operation_complete=False, public_generation_success=False,
                strict_quality_accepted=False, automatic_recovery_pending=False,
                user_message='断流后的当前步骤续接未完成；保留已完成步骤及真实图稿，未继续重试或重启流程。')
            (self.run_dir / 'delivery.json').write_text(
                json.dumps(delivery, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if local_stopped:
            delivery.update(reason=result['reason'], failure_class='local_harness_error',
                local_harness_failure=deepcopy(result['local_harness_failure']),
                operation_complete=False, execution_status='failed',
                public_generation_success=False, strict_quality_accepted=False,
                automatic_recovery_pending=False,
                user_message='本地生成流程发生程序错误；保留已有真实图稿供诊断，流程未完成。')
            (self.run_dir / 'delivery.json').write_text(
                json.dumps(delivery, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if language_stopped:
            delivery.update(reason=result['reason'], failure_class='language_request_replay_failed',
                language_request_failure=deepcopy(result['language_request_failure']),
                operation_complete=False, execution_status='interrupted',
                public_generation_success=False, strict_quality_accepted=False,
                automatic_recovery_pending=False,
                user_message='同一语言步骤的两个 API 请求均未成功完成；保留已完成工作和真实图稿，流程未完成，没有继续重试或重启。')
            (self.run_dir / 'delivery.json').write_text(
                json.dumps(delivery, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if protocol_stopped:
            delivery.update(reason=result['reason'], failure_class='controller_tool_protocol_exhausted',
                controller_tool_protocol_failure=deepcopy(result['controller_tool_protocol_failure']),
                operation_complete=False, execution_status='failed', public_generation_success=False,
                strict_quality_accepted=False, automatic_recovery_pending=False,
                user_message='工具响应经有界反馈后仍无效；保留实际已有图稿，流程未正常完成。')
            (self.run_dir / 'delivery.json').write_text(
                json.dumps(delivery, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if result.get('requires_new_quality_review'):
            delivery.update(reason=result['reason'], operation_complete=False,
                execution_status='review_required', requires_new_quality_review=True,
                failure_class='final_revision_unreviewed', public_generation_success=False,
                strict_quality_accepted=False,
                automatic_recovery_pending=False,
                user_message='候选仍需元数据整理后的质量复验；保留已有图稿，生成流程未完成。')
            (self.run_dir / 'delivery.json').write_text(
                json.dumps(delivery, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if repair_blocker:
            delivery.update(reason=result['reason'], operation_complete=False,
                execution_status="blocked", public_generation_success=False,
                strict_quality_accepted=False, automatic_recovery_pending=False,
                repair_blocker=deepcopy(repair_blocker),
                user_message="修复因连续无效操作或明确阻碍而停止；保留已有图稿供查看，生成流程未完成。")
            (self.run_dir / "delivery.json").write_text(json.dumps(delivery, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        result["delivery"] = delivery
        result["outcome"] = self._failure_report(result)
        (self.run_dir / "v10_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return result


def valid_source_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            if min(image.size) < 2:
                return False
            image.verify()
        return True
    except (OSError, ValueError):
        return False


def recover_best_source_candidate(output: Path, *, reason: str) -> dict[str, Any] | None:
    """Promote the best durable prompt-sketch candidate to an I2SVG source.

    A strict sketch gate is a quality signal, not a reason to replace a useful
    generated composition with a generic fallback diagram.  When the bounded
    gate has exhausted its correction paths, continue from its selected/best
    candidate and preserve the rejection as auditable provenance.
    """
    preflight = output / "sketch_preflight"
    failure_path = preflight / "sketch_gate_failure_v6.json"
    selection_path = preflight / "sketch_selection_v6.json"

    def read_optional(path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    failure = read_optional(failure_path)
    if failure.get("automatic_recovery_allowed") is False:
        return None
    selection = failure.get("selection") if isinstance(failure.get("selection"), dict) else {}
    if not selection:
        report = read_optional(selection_path)
        selection = report.get("selection") if isinstance(report.get("selection"), dict) else report
    candidates: list[Path] = [Path(str(raw)) for raw in failure.get("candidates") or []]
    if not candidates:
        candidates = sorted(preflight.glob("sketch_candidate_*.png"))
    if not candidates:
        return None
    try:
        selected_index = int(selection.get("selected_index", 0))
    except (TypeError, ValueError):
        selected_index = 0
    selected_index = max(0, min(selected_index, len(candidates) - 1))
    # Validate content, not extension/file existence. Keep the original index
    # mapping so a missing candidate zero cannot change the gate's choice one.
    valid = [(i, path) for i, path in enumerate(candidates) if valid_source_image(path)]
    if not valid:
        return None
    selected_index, source = next(((i, path) for i, path in valid if i == selected_index), valid[0])
    selected = preflight / "selected_sketch.png"
    if source.resolve() != selected.resolve():
        shutil.copy2(source, selected)
    record = {
        "schema": "best_available_source_recovery/v10",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "source_gate_accepted": False,
        "policy": "bounded_gate_exhausted_then_best_candidate_to_i2svg",
        "selected_index": selected_index,
        "source_candidate": str(source),
        "selected_source": str(selected),
        "selection": selection,
        "visible_source_changed": False,
        "additional_image_generation_calls": 0,
    }
    (preflight / "best_available_source_recovery_v10.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return record


def archive_fallback_before_resume(output: Path) -> dict[str, Any] | None:
    """Keep a fallback for audit but prevent it from masquerading as resumed work."""
    result_path = output / "v10_result.json"
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(result, dict) or not (
        result.get("quality_status") == "fallback_draft" or result.get("fallback_artifact")
    ):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = output / "fallback_history" / stamp
    archive.mkdir(parents=True, exist_ok=True)
    moved: list[str] = []
    for name in ("final.svg", "final.png", "final.pptx", "native_svg_fallback.json"):
        source = output / name
        if source.is_file():
            destination = archive / name
            shutil.move(str(source), str(destination))
            moved.append(name)
    record = {
        "schema": "fallback_resume_archive/v10",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "archive": str(archive),
        "moved": moved,
        "previous_reason": result.get("reason"),
        "previous_quality_status": result.get("quality_status"),
    }
    (archive / "archive_record.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the source-first bounded scientific-figure harness V10")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--sketch", type=Path)
    parser.add_argument("--reference", action="append", default=[], type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-turns", type=int, default=14)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--controller-model", default="gpt-5.6-sol")
    parser.add_argument("--strong-model", default="gpt-5.6-sol")
    parser.add_argument("--image-model", default="gpt-image-2")
    parser.add_argument("--image-fallback-model", action="append", default=[])
    parser.add_argument("--strict-image-backend", action="store_true")
    parser.add_argument(
        "--prompt-semantic-authority",
        action="store_true",
        help=(
            "Ablation only: reintroduce the original prompt as downstream semantic authority. "
            "The product default treats an accepted prompt-derived sketch exactly like I2SVG."
        ),
    )
    parser.add_argument("--max-runtime-minutes", type=float, default=30)
    parser.add_argument("--max-model-calls", type=int, default=24)
    parser.add_argument("--max-resumes", type=int, default=1)
    args = parser.parse_args()

    original_payload = json.loads(args.input.resolve().read_text(encoding="utf-8"))
    limits = ExecutionLimits(max_model_calls=args.max_model_calls, max_resumes=args.max_resumes)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output.resolve() if args.output else ROOT / "runs" / f"{stamp}_source_first_bounded_v10"
    output.mkdir(parents=True, exist_ok=True)
    resume_guard = claim_resume(output, resume=args.resume, max_resumes=args.max_resumes)
    if not resume_guard["allowed"]:
        # Claim before archiving: a denied resume must never erase an existing
        # real product or replace its accepted result with a safety template.
        if substantive_editable_svg(output / "final.svg"):
            existing = json.loads((output / "v10_result.json").read_text()) if (output / "v10_result.json").is_file() else {}
            print(json.dumps({**existing, "resume_denied": resume_guard}, ensure_ascii=False))
            return
        fallback = write_native_svg_fallback(
            output,
            original_payload,
            reason=f"execution guard: {resume_guard['reason']}",
        )
        result = {
            "status": "stopped_by_execution_guard",
            "reason": resume_guard["reason"],
            "run_dir": str(output),
            "artifact_status": "editable_draft",
            "quality_status": "fallback_draft",
            "strict_acceptance": {
                "accepted": False,
                "reasons": ["execution guard stopped model work before strict acceptance"],
            },
            "fallback_artifact": fallback,
        }
        result["delivery"] = package_best_available(output, result)
        result["delivery"]["quality_status"] = "fallback_draft"
        result["delivery"]["user_message"] = (
            "原生可编辑 SVG 保底草稿已生成；执行上限已触发，严格验收未运行。"
        )
        (output / "delivery.json").write_text(
            json.dumps(result["delivery"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (output / "run_outcome_v10.json").write_text(
            json.dumps({
                "schema": "scientific_figure_outcome/v10",
                "public_generation_success": False,
                "strict_quality_accepted": False,
                "failure_class": "execution_guard_before_harness",
                "artifact_state": {
                    "svg": Path(fallback.get("svg", "")).is_file(),
                    "png": bool(fallback.get("png")),
                    "pptx": False,
                    "editable": bool(fallback.get("native_editable")),
                    "fallback": True,
                },
                "result_status": result["status"],
                "internal_reason": result["reason"],
            }, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (output / "v10_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    fallback_resume_archive = archive_fallback_before_resume(output) if args.resume else None

    source = args.sketch.resolve() if args.sketch else None
    source_recovery: dict[str, Any] | None = None
    if source is None and str(original_payload.get("input_mode") or "prompt") == "prompt":
        durable = output / "sketch_preflight" / "selected_sketch.png"
        if args.resume and valid_source_image(durable):
            source = durable
        elif args.resume and (source_recovery := recover_best_source_candidate(output, reason="resume_from_durable_source")):
            source = Path(source_recovery["selected_source"])
        else:
            fallbacks = list(args.image_fallback_model)
            if not fallbacks and not args.strict_image_backend:
                fallbacks = ["gemini-3.1-flash-image-preview"]
            try:
                source = select_prompt_sketch(
                    payload=original_payload,
                    output_dir=output / "sketch_preflight",
                    controller_model=args.controller_model,
                    strong_model=args.strong_model,
                    image_model=args.image_model,
                    fallback_image_models=fallbacks,
                    allow_vector_fallback=not args.strict_image_backend,
                )
            except Exception as exc:
                if isinstance(exc, ContentContractPlanningError) and not getattr(exc, '_scifig_stream_recovery_child_failure', False):
                    result = {
                        "status": "failed", "reason": "content_planning_failed", "phase": "preflight_content",
                        "failure_class": str(exc.failure_class), "recovery_record": str(exc.receipt_path),
                        "run_dir": str(output), "artifacts": {}, "automatic_recovery_pending": False,
                        "public_generation_success": False, "strict_quality_accepted": False,
                    }
                    (output / "v10_result.json").write_text(
                        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    (output / "run_outcome_v10.json").write_text(
                        json.dumps({"schema": "scientific_figure_outcome/v10", **result},
                                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    print(json.dumps(result, indent=2, ensure_ascii=False))
                    return
                classification = source_preflight_failure(exc)
                reason = classification["reason"]
                failure_path = output / "sketch_preflight" / "sketch_gate_failure_v6.json"
                try:
                    failure = json.loads(failure_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    failure = {}
                if (failure.get("automatic_recovery_allowed") is False
                        or classification.get("image_execution_failure")
                        or classification.get('stream_recovery_failure')):
                    result = {
                        "status": "failed", **classification,
                        "run_dir": str(output), "artifacts": {},
                        "failure_record": str(failure_path),
                        "automatic_recovery_pending": False,
                        "public_generation_success": False, "strict_quality_accepted": False,
                    }
                    for name in ("v10_result.json", "run_outcome_v10.json"):
                        (output / name).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
                    print(json.dumps(result, indent=2, ensure_ascii=False))
                    return
                source_recovery = recover_best_source_candidate(
                    output,
                    reason=f"{reason}: {classification['detail']}",
                )
                if source_recovery is not None:
                    source = Path(source_recovery["selected_source"])
                    # Continue immediately as source-conditioned I2SVG.  The
                    # gate verdict remains in the recovery record and is not
                    # silently rewritten as an acceptance.
                    pass
                else:
                    fallback_payload = dict(original_payload)
                    contract_path = output / "sketch_preflight" / "scientific_content_contract.json"
                    if contract_path.is_file():
                        try:
                            contract = json.loads(contract_path.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            contract = None
                        if isinstance(contract, dict):
                            fallback_payload["_scientific_content_contract"] = contract
                    fallback = write_native_svg_fallback(
                        output,
                        fallback_payload,
                        reason=f"{reason}: {classification['detail']}",
                    )
                    result = {
                        "status": "retry_queued",
                        **classification,
                        "run_dir": str(output),
                        "phase": "source_preflight_native_svg_fallback",
                        "artifact_status": "editable_draft",
                        "quality_status": "fallback_draft",
                        "strict_acceptance": {
                            "accepted": False,
                            "reasons": [
                                "source sketch did not reach strict acceptance; temporary native SVG fallback emitted",
                            ],
                        },
                        "fallback_artifact": fallback,
                    }
                    result["delivery"] = package_best_available(output, result)
                    result["delivery"]["quality_status"] = "fallback_draft"
                    result["delivery"]["user_message"] = (
                        "已保留原生可编辑临时草稿；系统将自动恢复草图阶段并继续生成。"
                    )
                    (output / "delivery.json").write_text(
                        json.dumps(result["delivery"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    (output / "run_outcome_v10.json").write_text(
                        json.dumps({
                            "schema": "scientific_figure_outcome/v10",
                            "public_generation_success": False,
                            "strict_quality_accepted": False,
                            "failure_class": classification["failure_class"],
                            "artifact_state": {
                                "svg": Path(fallback.get("svg", "")).is_file(),
                                "png": bool(fallback.get("png")),
                                "pptx": False,
                                "editable": bool(fallback.get("native_editable")),
                                "fallback": True,
                            },
                            "result_status": result["status"],
                            "internal_reason": result["reason"],
                            "automatic_recovery_pending": True,
                        }, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    (output / "v10_result.json").write_text(
                        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    print(json.dumps(result, indent=2, ensure_ascii=False))
                    return
    if source is None or not source.is_file():
        raise FileNotFoundError("an authoritative source image is required after input normalization")

    selection_path = output / 'sketch_preflight' / 'sketch_selection_v6.json'
    if str(original_payload.get('input_mode') or 'prompt') == 'prompt' and selection_path.is_file():
        selection = json.loads(selection_path.read_text())
        if selection.get('selected_sha256') == hashlib.sha256(source.read_bytes()).hexdigest():
            original_payload = {**original_payload, '_sketch_svg_handoff': selection.get('svg_handoff')}
    payload = source_normalized_payload(
        original_payload,
        source,
        prompt_semantic_authority=args.prompt_semantic_authority,
    )
    (output / "source_normalized_input_v10.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    result = SourceFirstBoundedFigureHarness(
        input_payload=payload,
        sketch=source,
        references=[path.resolve() for path in args.reference],
        run_dir=output,
        max_turns=args.max_turns,
        resume=args.resume,
        profile="quality",
        controller_model=args.controller_model,
        strong_model=args.strong_model,
        image_model=args.image_model,
        max_runtime_minutes=max(1.0, float(args.max_runtime_minutes or limits.runtime_minutes(payload))),
        max_model_calls=args.max_model_calls,
    ).run()
    if source_recovery is not None or fallback_resume_archive is not None:
        if source_recovery is not None:
            result["source_recovery"] = source_recovery
        if fallback_resume_archive is not None:
            result["fallback_resume_archive"] = fallback_resume_archive
        (output / "v10_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
