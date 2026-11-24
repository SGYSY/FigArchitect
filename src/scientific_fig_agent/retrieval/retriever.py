from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from scientific_fig_agent.core.io import read_json
from scientific_fig_agent.retrieval.reference_policy import evaluate_reference_admission
from scientific_fig_agent.generation.academic_icon_pool import isolated_icon_pool_enabled


class ReferenceRetriever:
    """Hierarchical retrieval API; replace `_rank` with CLIP/VLM/vector retrieval later."""

    def __init__(
        self,
        reference_pool_path: str | Path,
        skill_pool_path: str | Path | None = None,
        *,
        allow_verified_generated: bool = False,
    ) -> None:
        reference_path = Path(reference_pool_path).resolve()
        self.project_root = reference_path.parent.parent
        empty_references = os.environ.get("SCIFIG_REFERENCE_POOL_EMPTY") == "1"
        self.items: list[dict[str, Any]] = [] if empty_references else read_json(reference_path)
        self.allow_verified_generated = bool(allow_verified_generated)
        skill_path = Path(skill_pool_path) if skill_pool_path else None
        self.skills: list[dict[str, Any]] = read_json(skill_path) if not empty_references and skill_path and skill_path.exists() else []

    @staticmethod
    def _tokens(text: str) -> set[str]:
        normalized = text.lower().replace("_", " ").replace("-", " ")
        return set(re.findall(r"[a-zA-Z]{2,}", normalized))

    @staticmethod
    def _query_class(query: str) -> str | None:
        surface = query.lower().replace("_", "-")
        cues = {
            "continuous_mechanism": (
                "continuous-mechanism", "mechanism", "receptor", "ligand", "membrane", "pathway",
            ),
            "experimental_workflow": (
                "experimental-workflow", "wet-lab", "wet lab", "staining", "microscopy", "sequencing", "assay",
            ),
            "technical_roadmap": (
                "technical-roadmap", "roadmap", "aim 1", "quality gate", "milestone", "translation",
            ),
            "system_architecture": (
                "system-architecture", "architecture", "agent", "router", "planner", "controller",
                "algorithm module", "machine learning", "llm", "language model", "neural network",
                "encoder", "decoder", "classifier", "representation learning", "contrastive learning",
            ),
            "process_workflow": (
                "process-workflow", "dataset construction", "filtering", "deduplication", "annotation pipeline",
                "computational pipeline", "ordered stages", "step-by-step", "candidate generation",
                "verification", "selection", "preprocessing", "postprocessing",
            ),
        }
        for figure_class in cues:
            if figure_class.replace("_", "-") in surface:
                return figure_class
        scored = {
            figure_class: sum(cue in surface for cue in class_cues)
            for figure_class, class_cues in cues.items()
        }
        winner = max(scored, key=scored.get)
        return winner if scored[winner] > 0 else None

    def _rank(
        self,
        query: str,
        fields: tuple[str, ...],
        top_k: int,
        *,
        retrieval_role: str | None = None,
    ) -> list[dict[str, Any]]:
        query_tokens = self._tokens(query)
        query_class = self._query_class(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in self.items:
            admission = evaluate_reference_admission(
                item,
                allow_verified_generated=self.allow_verified_generated,
            )
            if not admission.accepted:
                continue
            roles = item.get("retrieval_roles", [])
            if retrieval_role and roles and retrieval_role not in roles:
                continue
            image_path = item.get("image_path")
            if image_path and not self._resolve_image_path(str(image_path)).is_file():
                continue
            document = " ".join(self._stringify(item.get(field, "")) for field in fields)
            score = float(len(query_tokens & self._tokens(document)))
            figure_class = str(item.get("figure_class", item.get("figure_type", "")))
            if self._tokens(figure_class) & query_tokens:
                score += 1.5
            if query_class and figure_class == query_class:
                score += 8.0
            score += 0.25 * float(item.get("visual_quality_score", 0) or 0)
            score += 0.10 * float(item.get("classification_confidence", 0) or 0)
            score += 0.20 * float(item.get("semantic_richness_score", 0) or 0)
            density_profile = str(item.get("density_profile", ""))
            if density_profile and density_profile in query.lower():
                score += 0.75
            scored.append((score, {
                **item,
                "active_memory_layers": list(admission.memory_layers),
                "admission_policy_version": admission.policy_version,
            }))
        ranked = sorted(scored, key=lambda pair: (-pair[0], pair[1]["id"]))[:top_k]
        return [{**item, "retrieval_score": round(score, 3)} for score, item in ranked]

    def _resolve_image_path(self, image_path: str) -> Path:
        path = Path(image_path)
        return path if path.is_absolute() else self.project_root / path

    def retrieve_structure(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return self._rank(
            query,
            (
                "figure_class", "figure_type", "topology", "structure_description",
                "narrative_pattern", "density_profile", "domain", "caption", "keywords",
            ),
            top_k,
            retrieval_role="structure",
        )

    def retrieve_style(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return self._rank(
            query,
            (
                "style_description", "style_tags", "density_profile",
                "semantic_richness_score", "caption", "domain",
            ),
            top_k,
            retrieval_role="style",
        )

    def retrieve_assets(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return self._rank(
            query,
            ("asset_description", "caption", "keywords"),
            top_k,
            retrieval_role="asset",
        )

    def retrieve_figure(self, intent: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve whole-figure narrative/layout/topology references."""
        query = self._intent_query(intent)
        return self.retrieve_structure(query, top_k)

    def retrieve_region(self, intent: dict[str, Any], top_k: int = 3) -> dict[str, list[dict[str, Any]]]:
        """Retrieve local module references keyed by processing stage or concept."""
        stages = intent.get("processing_stages") or intent.get("key_entities") or ["method"]
        region_refs: dict[str, list[dict[str, Any]]] = {}
        for stage in stages:
            query = f"{stage} {self._intent_query(intent)}"
            region_refs[str(stage)] = self._rank(
                query,
                ("figure_class", "figure_type", "domain", "structure_description", "asset_description", "caption", "keywords"),
                top_k,
                retrieval_role="region",
            )
        return region_refs

    def retrieve_asset_pool(self, intent: dict[str, Any], top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve concrete editable components/icons used inside regions."""
        if isolated_icon_pool_enabled():
            # Keep figure/style/structure retrieval intact. Only the legacy icon
            # seed channel is disabled; exact generated reuse happens downstream.
            return []
        query = " ".join(str(item) for item in intent.get("visualizable_concepts", [])) or self._intent_query(intent)
        return self._rank(
            query,
            ("asset_description", "caption", "figure_type", "keywords"),
            top_k,
            retrieval_role="asset",
        )

    def retrieve_style_references(self, intent: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve style tokens that apply across figure, region, and element levels."""
        query = self._intent_query(intent)
        return self.retrieve_style(query, top_k)

    def retrieve_skills(self, intent: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
        query_tokens = self._tokens(self._intent_query(intent))
        scored: list[tuple[int, str, dict[str, Any]]] = []
        for skill in self.skills:
            document = " ".join([
                str(skill.get("name", "")),
                str(skill.get("description", "")),
                " ".join(str(item) for item in skill.get("triggers", [])),
                " ".join(str(item) for item in skill.get("capabilities", [])),
            ])
            score = len(query_tokens & self._tokens(document))
            scored.append((score, str(skill.get("name", "")), skill))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            {
                **skill,
                "instructions": self._skill_instructions(skill.get("skill_path")),
                "retrieval_score": score,
            }
            for score, _, skill in scored[:top_k]
        ]

    def retrieve_hierarchical(self, intent: dict[str, Any], top_k: int = 3) -> dict[str, Any]:
        return {
            "figure": self.retrieve_figure(intent, top_k),
            "region": self.retrieve_region(intent, top_k),
            "asset": self.retrieve_asset_pool(intent, max(top_k, 5)),
            "style": self.retrieve_style_references(intent, top_k),
            "skill": self.retrieve_skills(intent, top_k),
        }

    @staticmethod
    def _intent_query(intent: dict[str, Any]) -> str:
        parts = [
            intent.get("figure_description", ""),
            intent.get("figure_class", ""),
            intent.get("figure_type", ""),
            intent.get("intent_type", ""),
            intent.get("global_narrative", ""),
            intent.get("key_entities", []),
            intent.get("processing_stages", []),
            intent.get("visualizable_concepts", []),
        ]
        return " ".join(ReferenceRetriever._stringify(part) for part in parts if part)

    @staticmethod
    def _stringify(value: Any) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple, set)):
            return " ".join(ReferenceRetriever._stringify(item) for item in value)
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        return str(value)

    @staticmethod
    def _skill_instructions(skill_path: Any) -> str:
        if not skill_path:
            return ""
        path = Path(str(skill_path))
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")[:6000]
