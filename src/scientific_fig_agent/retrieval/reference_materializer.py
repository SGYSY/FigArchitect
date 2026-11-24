from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from scientific_fig_agent.api.gemini_client import GeminiVLMClient
from scientific_fig_agent.core.io import write_json


class ReferenceMaterializer:
    """Select and copy visible structure/style references into a run."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root

    def materialize(
        self,
        retrieved: dict[str, Any],
        run_dir: Path,
        *,
        description: str = "",
        intent: dict[str, Any] | None = None,
        vlm_client: GeminiVLMClient | None = None,
    ) -> dict[str, Any]:
        structure_candidates = retrieved.get("figure", [])
        style_candidates = retrieved.get("style", [])
        target_family = self._visual_genre(intent or {})
        compatible_structure_candidates = [
            candidate for candidate in structure_candidates
            if self._structure_role_compatible(target_family, candidate)
        ]
        compatible_style_candidates = [
            candidate for candidate in style_candidates
            if self._style_role_compatible(target_family, candidate)
        ]
        if compatible_structure_candidates:
            structure_candidates = compatible_structure_candidates
        # Style transfer is not genre-free.  A polished dataset montage,
        # benchmark score sheet, result chart, or photo/prose comparison can
        # still force a method diagram toward an AI-poster visual language.
        # Fall back to the broader list only when the pool has no compatible
        # entry, preserving service for genuinely novel figure genres.
        if compatible_style_candidates:
            style_candidates = compatible_style_candidates
        structure = self._first_existing(structure_candidates)
        style = self._first_existing(style_candidates)
        selection_method = "lexical_retrieval"
        reasons: dict[str, str] = {}
        transfer_specs: dict[str, dict[str, Any]] = {}
        if vlm_client and vlm_client.enabled:
            try:
                decision = vlm_client.select_references(
                    description,
                    intent or {},
                    structure_candidates,
                    style_candidates,
                    self.project_root,
                )
                structure = self._by_id(
                    structure_candidates,
                    decision.get("structure_reference_id"),
                ) or structure
                style = self._by_id(
                    style_candidates,
                    decision.get("style_reference_id"),
                ) or style
                reasons = {
                    "structure_reference": str(decision.get("structure_reason", "")),
                    "style_reference": str(decision.get("style_reason", "")),
                }
                for role in ("structure", "style"):
                    value = decision.get(f"{role}_transfer_spec")
                    if isinstance(value, dict):
                        transfer_specs[role] = value
                selection_method = "gemini_visual_rerank"
            except (RuntimeError, ValueError, KeyError) as exc:
                # Optional reranking may fall back on a provider failure, not
                # on a violated frozen experiment/model/experience condition.
                from scientific_fig_agent.automation.evolution_runtime import PolicyError
                if isinstance(exc, PolicyError):
                    raise
                pass
        structure_entry = self._copy_reference(
            structure,
            run_dir,
            "structure_reference",
            reasons.get("structure_reference", ""),
        )
        style_entry = self._copy_reference(
            style,
            run_dir,
            "style_reference",
            reasons.get("style_reference", ""),
        )
        if structure_entry and transfer_specs.get("structure"):
            structure_entry["transfer_spec"] = transfer_specs["structure"]
            structure_entry["delivery_to_sketch_generator"] = "role_safe_topology_parameters"
        if style_entry and transfer_specs.get("style"):
            style_entry["transfer_spec"] = transfer_specs["style"]
            style_entry["delivery_to_sketch_generator"] = "nonsemantic_style_board"
        manifest = {
            "selection_method": selection_method,
            "target_visual_genre": target_family,
            "candidate_audit": {
                "structure_total": len(retrieved.get("figure", [])),
                "structure_role_compatible": len(structure_candidates),
                "style_total": len(retrieved.get("style", [])),
                "style_role_compatible": len(style_candidates),
            },
            "conditioning_policy": {
                "version": "nonsemantic-reference-conditioning/v1",
                "semantic_authority": "scientific_content_contract",
                "structure_delivery": "role_safe_topology_parameters" if structure_entry else "none",
                "style_delivery": "nonsemantic_style_board" if style_entry else "none",
                "raw_scientific_panels_model_eligible": False,
            },
            "structure_reference": structure_entry,
            "style_reference": style_entry,
        }
        write_json(run_dir / "reference_selection.json", manifest)
        return manifest

    @staticmethod
    def _visual_genre(value: dict[str, Any]) -> str | None:
        text = " ".join(
            str(value.get(key) or "")
            for key in ("figure_class", "figure_type", "intent_type", "global_narrative")
        ).lower().replace("_", "-")
        families = {
            "diagram": (
                "method", "pipeline", "workflow", "architecture", "mechanism",
                "framework", "system", "protocol", "roadmap", "process", "agent",
            ),
            "data": ("dataset", "data-overview", "benchmark-sheet", "example-grid"),
            "chart": ("result", "plot", "chart", "heatmap", "curve", "bar-chart"),
            "illustration": ("illustration", "biological", "anatom", "spatial"),
        }
        for family, cues in families.items():
            if any(cue in text for cue in cues):
                return family
        return None

    @classmethod
    def _style_role_compatible(
        cls,
        target_family: str | None,
        candidate: dict[str, Any],
    ) -> bool:
        if target_family is None:
            return True
        candidate_family = cls._visual_genre(candidate)
        # Unknown metadata is not rejected here; the visual reranker still has
        # a chance to inspect it.  Known cross-genre references are excluded.
        return candidate_family in {None, target_family}

    @classmethod
    def _structure_role_compatible(
        cls,
        target_family: str | None,
        candidate: dict[str, Any],
    ) -> bool:
        if target_family is None:
            return True
        candidate_family = cls._visual_genre(candidate)
        # Whole-figure topology is also genre dependent: a dataset montage or
        # result plot is not a valid layout template for an algorithm diagram.
        return candidate_family in {None, target_family}

    def _first_existing(self, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        for candidate in candidates:
            path = self._resolve(candidate.get("image_path"))
            if path and path.is_file():
                return candidate
        return None

    def _copy_reference(
        self,
        reference: dict[str, Any] | None,
        run_dir: Path,
        stem: str,
        selection_reason: str,
    ) -> dict[str, Any] | None:
        if not reference:
            return None
        source = self._resolve(reference.get("image_path"))
        if source is None:
            return None
        filename = f"{stem}{source.suffix.lower()}"
        shutil.copy2(source, run_dir / filename)
        return {
            "id": reference.get("id"),
            "source_collection": reference.get("source_collection"),
            "source_kind": reference.get("source_kind", "legacy_curated"),
            "rights_status": reference.get("rights_status", reference.get("license_status")),
            "memory_layers": reference.get("active_memory_layers", reference.get("memory_layers", [])),
            "admission_policy_version": reference.get("admission_policy_version"),
            "filename": filename,
            "source_path": str(source),
            "retrieval_score": reference.get("retrieval_score", 0),
            "figure_type": reference.get("figure_type"),
            "caption": reference.get("caption"),
            "structure_description": reference.get("structure_description"),
            "style_description": reference.get("style_description"),
            "density_profile": reference.get("density_profile"),
            "narrative_pattern": reference.get("narrative_pattern"),
            "semantic_richness_score": reference.get("semantic_richness_score"),
            "selection_reason": selection_reason,
        }

    @staticmethod
    def _by_id(
        candidates: list[dict[str, Any]],
        reference_id: Any,
    ) -> dict[str, Any] | None:
        return next(
            (candidate for candidate in candidates if candidate.get("id") == reference_id),
            None,
        )

    def _resolve(self, value: Any) -> Path | None:
        if not value:
            return None
        path = Path(str(value))
        return path if path.is_absolute() else self.project_root / path
