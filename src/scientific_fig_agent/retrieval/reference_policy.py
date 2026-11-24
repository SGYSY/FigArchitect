from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


POLICY_VERSION = "scientific_reference_admission/v2"

BLOCKED_SOURCE_KINDS = {
    "ai_generated_sketch",
    "benchmark_input",
    "benchmark_target",
    "run_artifact",
    "temporary_candidate",
}

LONG_TERM_LAYERS = {
    "semantic",
    "structure",
    "topology",
    "style",
    "region",
    "component",
    "asset",
}


@dataclass(frozen=True)
class ReferenceAdmission:
    accepted: bool
    reasons: tuple[str, ...]
    memory_layers: tuple[str, ...]
    policy_version: str = POLICY_VERSION

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["reasons"] = list(self.reasons)
        value["memory_layers"] = list(self.memory_layers)
        return value


def normalize_memory_layers(item: dict[str, Any]) -> tuple[str, ...]:
    explicit = item.get("memory_layers") or []
    roles = item.get("retrieval_roles") or []
    layers = {str(value).strip().lower() for value in [*explicit, *roles] if str(value).strip()}
    if "structure" in layers:
        layers.add("topology")
    if "region" in layers:
        layers.add("component")
    # Backfill the small hand-curated seed pool, which predates explicit roles.
    if item.get("structure_description"):
        layers.update({"structure", "topology"})
    if item.get("style_description"):
        layers.add("style")
    if item.get("asset_description"):
        layers.update({"asset", "component"})
    if item.get("caption"):
        layers.add("semantic")
    return tuple(sorted(layers & LONG_TERM_LAYERS))


def evaluate_reference_admission(
    item: dict[str, Any],
    *,
    permit_legacy: bool = True,
    allow_verified_generated: bool = False,
) -> ReferenceAdmission:
    """Return whether an item may influence long-term retrieval.

    Generated sketches remain useful inside their own run, but are explicitly
    excluded from the evolving pool.  Legacy hand-curated references are kept
    retrievable until their provenance is backfilled, unless they carry a
    benchmark/run-artifact signal.
    """
    reasons: list[str] = []
    source_kind = str(item.get("source_kind") or "").strip().lower()
    split = str(item.get("split") or "").strip().lower()
    status = str(item.get("status") or "").strip().lower()
    layers = normalize_memory_layers(item)

    if source_kind in BLOCKED_SOURCE_KINDS:
        reasons.append(f"blocked_source_kind:{source_kind}")
    if split in {"benchmark", "test", "holdout"}:
        reasons.append(f"blocked_split:{split}")
    if item.get("ephemeral") is True:
        reasons.append("ephemeral_run_memory")
    verified_generated = bool(
        allow_verified_generated
        and source_kind == "verified_model_generated_reference"
        and status == "approved"
        and item.get("user_consented_for_retrieval") is True
        and str(item.get("quality_gate") or "").startswith("strict_source_conditioned_acceptance")
        and split not in {"benchmark", "test", "holdout"}
    )
    if item.get("generated_by_model") and source_kind not in {
        "licensed_dataset", "human_curated_publication",
    } and not verified_generated:
        reasons.append("unreviewed_model_generated_material")
    if item.get("user_consented_for_retrieval") is False:
        reasons.append("retrieval_consent_not_granted")
    if str(item.get("rights_status") or "").lower() in {"denied", "restricted", "unknown_blocked"}:
        reasons.append("rights_status_blocks_retrieval")
    if status and status != "approved":
        reasons.append(f"status_not_approved:{status}")
    if not layers:
        reasons.append("no_retrieval_memory_layer")

    has_provenance = bool(source_kind or item.get("source_collection") or item.get("source_path"))
    if not has_provenance and not permit_legacy:
        reasons.append("missing_provenance")

    accepted = not reasons
    if permit_legacy and not source_kind and not status and layers:
        # The four original curated seed references predate provenance fields.
        # They are allowed, but the decision remains visible to callers.
        accepted = not any(reason.startswith("blocked_") for reason in reasons)
        reasons = [reason for reason in reasons if reason != "missing_provenance"]
        if accepted:
            reasons.append("legacy_curated_allowlist")
    return ReferenceAdmission(accepted, tuple(reasons), layers)


def annotate_reference(
    item: dict[str, Any],
    *,
    source_kind: str,
    rights_status: str,
    user_consented: bool,
) -> dict[str, Any]:
    annotated = dict(item)
    annotated["source_kind"] = source_kind
    annotated["rights_status"] = rights_status
    annotated["user_consented_for_retrieval"] = bool(user_consented)
    annotated["memory_layers"] = list(normalize_memory_layers(annotated))
    decision = evaluate_reference_admission(annotated)
    annotated["admission_policy"] = decision.to_dict()
    if not decision.accepted and annotated.get("status") == "approved":
        annotated["status"] = "candidate"
    return annotated
