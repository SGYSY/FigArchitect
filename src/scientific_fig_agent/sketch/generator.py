from __future__ import annotations

import base64
import html
import json
import shutil
import time
from pathlib import Path
from typing import Any

from PIL import Image

from scientific_fig_agent.api.client import OpenAICompatibleClient
from scientific_fig_agent.api.gemini_client import GeminiVLMClient
from scientific_fig_agent.sketch.reference_conditioning import (
    VERSION as REFERENCE_CONDITIONING_VERSION,
    condition_paths,
    prepare_reference_conditioning,
    project_references,
    safe_executable_style,
)


class SketchGenerator:
    def __init__(
        self,
        client: OpenAICompatibleClient | None = None,
        api_enabled: bool = False,
        vlm_client: GeminiVLMClient | None = None,
        image_enabled: bool = True,
        vlm_layout_enabled: bool = True,
        require_image: bool = False,
    ) -> None:
        self.client = client
        self.api_enabled = api_enabled
        self.vlm_client = vlm_client
        self.image_enabled = image_enabled
        self.vlm_layout_enabled = vlm_layout_enabled
        self.require_image = require_image

    def generate_sketch(
        self,
        figure_description: str,
        structure_references: list[dict[str, Any]] | dict[str, Any],
        style_references: list[dict[str, Any]] | None,
        output_dir: Path,
        candidate_index: int,
        intent: dict[str, Any] | None = None,
        preloaded_image_path: Path | None = None,
        layout_mode: str = "legacy",
    ) -> dict[str, Any]:
        """Generate a sketch; legacy callers also receive an executable layout."""
        if layout_mode not in {"legacy", "raster_source_only"}:
            raise ValueError("Unknown sketch layout mode")
        compact_intent = self._compact_visual_intent(intent)
        image_path: Path | None = None
        image_error: RuntimeError | None = None
        prompt_path: Path | None = None
        reused_image_path: Path | None = None
        if preloaded_image_path and preloaded_image_path.is_file():
            # A retrieved panel cannot be relabelled as a generated/task sketch.
            # Legitimate user-supplied sketches remain supported separately.
            preload = preloaded_image_path.resolve()
            selected = structure_references.get("selected_references", {}) if isinstance(structure_references, dict) else {}
            for item in selected.values() if isinstance(selected, dict) else []:
                if not isinstance(item, dict): continue
                filename = item.get("filename")
                candidates = [output_dir / filename] if isinstance(filename, str) and Path(filename).name == filename else []
                if isinstance(item.get("source_path"), str): candidates.append(Path(item["source_path"]))
                if any(path.resolve() == preload or (path.is_file() and path.read_bytes() == preload.read_bytes()) for path in candidates):
                    raise ValueError("A retrieved reference panel cannot be preloaded as the task sketch")
        conditioning = prepare_reference_conditioning(structure_references, output_dir)
        model_references = conditioning["model_references"]
        reference_paths = conditioning["image_paths"]
        style_spec = compact_intent.get("style_spec")
        if isinstance(style_spec, dict) and style_spec.get("authority") == "paper_conservative":
            reference_paths = []
            model_references["selected_references"].pop("style_reference", None)
        reference_paths = self._model_reference_paths(reference_paths, output_dir)
        if self.api_enabled and self.client and self.client.enabled:
            if self.image_enabled:
                image_path = output_dir / f"sketch_candidate_{candidate_index}.png"
                prompt = self._image_prompt(
                    figure_description,
                    model_references,
                    [],
                    compact_intent,
                    candidate_index,
                )
                prompt_path = output_dir / f"sketch_prompt_{candidate_index}.txt"
                prompt_path.write_text(prompt, encoding="utf-8")
                if preloaded_image_path and preloaded_image_path.is_file():
                    shutil.copy2(preloaded_image_path, image_path)
                    reused_image_path = preloaded_image_path
                else:
                    requested_sizes = (
                        ["1536x1024", "1024x1024"]
                        if self.require_image and getattr(self.client, "image_size_affects_request", True)
                        else ["1536x1024"]
                    )
                    for attempt, requested_size in enumerate(requested_sizes):
                        try:
                            self.client.generate_image(
                                prompt,
                                image_path,
                                size=requested_size,
                                reference_paths=reference_paths,
                            )
                            break
                        except RuntimeError as exc:
                            image_error = exc
                            # The chat route ignores size, so its one bounded
                            # client policy must not be repeated here. Even a
                            # real size change cannot replay uncertain work.
                            if (getattr(exc, "_scifig_dispatch_attempted", None) is False
                                    or getattr(exc, "_scifig_image_no_retry", False)
                                    or attempt + 1 >= len(requested_sizes)):
                                image_path = None
                                break
                            # Image2 capacity can disappear for a few seconds. Strict
                            # benchmark runs wait for the same requested provider
                            # rather than silently changing the experimental input.
                            time.sleep(10 * (attempt + 1))
                if self.require_image and image_path is None:
                    failure_path = output_dir / f"sketch_failure_{candidate_index}.json"
                    failure_path.write_text(
                        json.dumps(
                            dict(getattr(self.client, "last_image_generation", {})),
                            indent=2,
                            ensure_ascii=False,
                        ) + "\n",
                        encoding="utf-8",
                    )
                    requested_model = self.client.image_model if self.client else "configured image model"
                    if image_error is not None and (
                        getattr(image_error, "_scifig_image_no_retry", False)
                        or getattr(image_error, "_scifig_dispatch_attempted", None) is False
                    ):
                        raise image_error
                    raise RuntimeError(
                        f"{requested_model} sketch generation is required for this run, "
                        "but the image service is unavailable."
                    )
            if image_path and layout_mode == "raster_source_only":
                # Source-first authoring consumes the selected raster and builds
                # its own editable contract. This post-image layout is not an
                # input to the image prompt, raster, or semantic sketch gate.
                layout = None
            elif (
                image_path
                and self.vlm_layout_enabled
                and self.vlm_client
                and self.vlm_client.enabled
            ):
                try:
                    layout = self.vlm_client.extract_layout(
                        image_path,
                        figure_description,
                        compact_intent,
                        chr(65 + candidate_index),
                    )
                    self._validate_layout(layout)
                except (RuntimeError, ValueError, KeyError):
                    layout = self._api_layout(
                        figure_description, model_references, [], compact_intent, candidate_index
                    )
            else:
                layout = self._api_layout(
                    figure_description, model_references, [], compact_intent, candidate_index
                )
        else:
            layout = self._mock_layout(figure_description, candidate_index, intent)
        if layout is not None:
            layout = self._sanitize_layout(layout)
        sketch_path = output_dir / f"sketch_candidate_{candidate_index}.svg"
        sketch_path.write_text(
            self._image_backed_svg(image_path) if image_path else self._sketch_svg(layout),
            encoding="utf-8",
        )
        result = {
            "candidate_id": chr(65 + candidate_index),
            "sketch_path": str(sketch_path),
            "layout_plan": layout,
            "sketch_source": (
                str(self.client.image_model)
                if image_path and self.client
                else "deterministic_svg"
            ),
            "layout_source": (
                self.vlm_client.model_name
                if image_path and self.vlm_client and self.vlm_client.enabled
                else "structured_planner"
            ),
            "reference_image_paths": [str(path) for path in reference_paths],
            "reference_conditioning_version": REFERENCE_CONDITIONING_VERSION,
            "reference_conditioning_manifest": str(conditioning["audit_manifest"]),
            "image_generation_method": (
                getattr(self.client, "last_image_generation", {}).get("method")
                if self.client
                else None
            ),
            "image_generation_details": (
                dict(getattr(self.client, "last_image_generation", {}))
                if self.client
                else {}
            ),
        }
        if layout is None:
            result.pop("layout_plan")
            result.update({
                "sketch_layout_mode": "raster_source_only",
                "layout_source": "skipped_raster_source_only",
                "layout_skipped": True,
                "layout_skip_reason": "source_first_reconstructs_selected_png",
            })
        if image_path:
            result["sketch_image_path"] = str(image_path)
        if reused_image_path:
            result["reused_sketch_image"] = str(reused_image_path)
        if prompt_path:
            result["prompt_path"] = str(prompt_path)
        return result

    @staticmethod
    def _compact_visual_intent(intent: dict[str, Any] | None) -> dict[str, Any]:
        """Remove raw source prose before the visual-planning stages.

        Long methodology text is consumed once by the intent parser. Repeating it in
        sketch and layout prompts causes the planner to expand every sentence into a
        region and defeats the region budget.
        """
        if not intent:
            return {}
        compact: dict[str, Any] = {}
        limits = {
            "key_entities": 18,
            "processing_stages": 12,
            "logical_relations": 24,
            "visualizable_concepts": 18,
            "necessary_examples": 8,
            "region_plan": 12,
            "design_constraints": 14,
        }
        for key in (
            "figure_class",
            "figure_type",
            "global_narrative",
            "visual_brief",
            "source_evidence",
            "visual_hierarchy",
            "connector_policy",
            "density_profile",
        ):
            value = intent.get(key)
            if value not in (None, "", [], {}):
                compact[key] = value[:1800] if isinstance(value, str) else value
        style_spec = intent.get("style_spec")
        if isinstance(style_spec, dict):
            compact["style_spec"] = safe_executable_style(style_spec)
        content_contract = intent.get("scientific_content_contract")
        if isinstance(content_contract, dict):
            list_limits = {
                "must_show_entities": 36,
                "must_show_operations": 30,
                "must_show_relations": 48,
                "parallel_or_branch_structure": 16,
                "required_equations_symbols_numbers": 24,
                "required_regions": 16,
                "terminal_outputs": 16,
                "logical_closure_checks": 24,
                "must_not_invent": 20,
            }
            compact_contract: dict[str, Any] = {
                "schema": str(content_contract.get("schema") or "scientific_sketch_content_contract/v1")[:100],
                "communicative_claim": str(content_contract.get("communicative_claim") or "")[:700],
            }
            for key, limit in list_limits.items():
                value = content_contract.get(key)
                if isinstance(value, list):
                    compact_contract[key] = value[:limit]
            visual_abstraction = content_contract.get("visual_abstraction")
            if isinstance(visual_abstraction, dict):
                compact_contract["visual_abstraction"] = {
                    key: (
                        value[:20]
                        if isinstance(value, list)
                        else str(value)[:700]
                    )
                    for key, value in visual_abstraction.items()
                    if key in {
                        "must_show_visual_claims", "group_or_abstract", "label_only",
                        "may_remain_implicit", "recommended_visual_groups",
                        "prohibited_expansion", "compression_rationale",
                    }
                }
            compact["scientific_content_contract"] = compact_contract
        for key, limit in limits.items():
            value = intent.get(key)
            if isinstance(value, list):
                compact[key] = [
                    item[:240] if isinstance(item, str) else item
                    for item in value[:limit]
                ]
            elif value not in (None, "", [], {}):
                compact[key] = value
        # Keep the complete correction diagnosis; do not let list/character caps
        # discard a source-grounded critical error on the one allowed redraw.
        if isinstance(intent.get("design_constraints"), list):
            compact["design_constraints"] = [
                item for item in compact.get("design_constraints", [])
                if not str(item).startswith(("CORRECT:", "Regenerate once"))
            ] + [item for item in intent["design_constraints"]
                 if str(item).startswith(("CORRECT:", "Regenerate once"))]
        caption = str(intent.get("caption", "")).strip()
        if caption:
            compact["caption"] = caption[:1200]
        if isinstance(compact.get("region_plan"), list):
            compact["region_plan"] = [
                {
                    key: (
                        [str(entry)[:100] for entry in value[:4]]
                        if key == "must_show" and isinstance(value, list)
                        else str(value)[:220]
                    )
                    for key, value in region.items()
                    if key in {"label", "purpose", "must_show", "priority", "preferred_layout"}
                }
                for region in compact["region_plan"]
                if isinstance(region, dict)
            ]
        if isinstance(compact.get("processing_stages"), list):
            compact["processing_stages"] = [
                {
                    "stage": str(stage.get("stage", ""))[:120],
                    "intent": str(stage.get("intent", ""))[:220],
                    "outputs": [str(item)[:100] for item in stage.get("outputs", [])[:3]],
                }
                for stage in compact["processing_stages"][:10]
                if isinstance(stage, dict)
            ]
        relations = compact.get("logical_relations")
        if isinstance(relations, dict):
            compact["logical_relations"] = {
                key: [
                    {
                        field: (
                            [str(item)[:90] for item in value[:5]]
                            if isinstance(value, list)
                            else str(value)[:180]
                        )
                        for field, value in relation.items()
                        if field in {"from", "to", "relation", "routing"}
                    }
                    for relation in relations.get(key, [])[:6]
                    if isinstance(relation, dict)
                ]
                for key in ("critical_visible_paths", "bus_or_shared_relations")
                if relations.get(key)
            }
        if isinstance(compact.get("visualizable_concepts"), list):
            compact["visualizable_concepts"] = [
                {
                    "concept": str(item.get("concept", ""))[:100],
                    "visual_form": str(item.get("visual_form", ""))[:180],
                }
                for item in compact["visualizable_concepts"][:10]
                if isinstance(item, dict)
            ]
        if isinstance(compact.get("necessary_examples"), list):
            compact["necessary_examples"] = [
                {
                    "category": str(item.get("category", ""))[:100],
                    "items": [str(value)[:100] for value in item.get("items", [])[:4]],
                }
                for item in compact["necessary_examples"][:5]
                if isinstance(item, dict)
            ]
        hierarchy = compact.get("visual_hierarchy")
        if isinstance(hierarchy, dict):
            compact["visual_hierarchy"] = {
                key: (
                    [str(item)[:100] for item in value[:8]]
                    if isinstance(value, list)
                    else str(value)[:220]
                )
                for key, value in hierarchy.items()
                if key in {
                    "top_level_count_target", "primary_focus", "secondary_focus",
                    "nesting_strategy", "emphasis_order",
                }
            }
        policy = compact.get("connector_policy")
        if isinstance(policy, dict):
            compact["connector_policy"] = {
                "critical_visible_connectors": [
                    {
                        key: str(value)[:140]
                        for key, value in edge.items()
                        if key in {"from", "to", "style", "label"}
                    }
                    for edge in policy.get("critical_visible_connectors", [])[:12]
                    if isinstance(edge, dict)
                ],
                "general_rules": [str(item)[:160] for item in policy.get("general_rules", [])[:6]],
                "loop_constraints": [str(item)[:160] for item in policy.get("loop_constraints", [])[:4]],
            }
        return compact

    @staticmethod
    def _compact_references(
        references: list[dict[str, Any]] | dict[str, Any],
        styles: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return project_references(references, styles)

    @staticmethod
    def _selected_reference_paths(
        references: list[dict[str, Any]] | dict[str, Any],
        output_dir: Path,
    ) -> list[Path]:
        return prepare_reference_conditioning(references, output_dir)["image_paths"]

    @staticmethod
    def _model_reference_paths(paths: list[Path], output_dir: Path) -> list[Path]:
        """Use mechanical specimens even for legacy direct reference callers."""
        return condition_paths(paths, output_dir)

    @staticmethod
    def _sanitize_layout(layout: dict[str, Any]) -> dict[str, Any]:
        """Adapt nested VLM descriptions to the renderer's flat region contract."""
        regions = [dict(region) for region in layout.get("regions", [])]
        sanitized: list[dict[str, Any]] = []
        for region in regions:
            role = str(region.get("role", "")).lower()
            label = str(region.get("label", ""))
            label_lower = label.lower()
            x, y, width, height = region["position"]
            if role in {"legend", "legend_bar"}:
                continue
            if role in {"group", "phase_group", "section_group"}:
                children = [
                    child
                    for child in regions
                    if child is not region
                    and child.get("position")
                    and child["position"][0] >= x
                    and child["position"][1] > y
                    and child["position"][0] + child["position"][2] <= x + width + 2
                    and child["position"][1] + child["position"][3] <= y + height + 2
                ]
                child_top = min((child["position"][1] for child in children), default=y + 42)
                header_height = max(28, min(42, child_top - y - 6))
                region["role"] = "header"
                region["position"] = [x, y, width, header_height]
                region["description"] = label
            elif role in {"dashboard_panel", "supporting_panel", "panel"}:
                if any(token in label_lower for token in ["composition", "category", "modality"]):
                    region["role"] = "chart_panel"
                elif any(token in label_lower for token in ["sample", "example"]):
                    region["role"] = "illustrative_panel"
                else:
                    region["role"] = "summary_panel"
            sanitized.append(region)
        valid_ids = {region["id"] for region in sanitized}
        connections = []
        for connection in layout.get("connections", []):
            if isinstance(connection, dict):
                source, target = connection.get("source"), connection.get("target")
            elif isinstance(connection, (list, tuple)) and len(connection) == 2:
                source, target = connection
            else:
                continue
            if source in valid_ids and target in valid_ids:
                connections.append([source, target])
        return {**layout, "regions": sanitized, "connections": connections}

    @staticmethod
    def _image_prompt(
        description: str,
        structures: list[dict[str, Any]] | dict[str, Any],
        styles: list[dict[str, Any]],
        intent: dict[str, Any] | None,
        candidate_index: int,
    ) -> str:
        intent = SketchGenerator._compact_visual_intent(intent)
        references = SketchGenerator._compact_references(structures, styles)
        selected_refs = references.get("selected_references", {}) if isinstance(references, dict) else {}
        intent_text = SketchGenerator._image_intent_text(intent or {}, max_chars=7200)
        reference_text = SketchGenerator._image_reference_text(selected_refs)
        has_style_reference = isinstance(selected_refs, dict) and isinstance(
            selected_refs.get("style_reference"), dict
        )
        has_structure_reference = isinstance(selected_refs, dict) and isinstance(
            selected_refs.get("structure_reference"), dict
        )
        style_policy = (
            "STYLE-ONLY conditioning uses bounded visual parameters and, when supplied, "
            "a mechanically drawn nonsemantic specimen: "
            "use its palette, strokes, arrowheads, corner treatment and type samples for presentation. "
            "Its swatch rows, generic shapes, Aa glyphs and line samples are not figure content, "
            "scientific objects, panel layout, or a topology to reproduce. The original scientific "
            "reference panel is withheld. Scientific content and all meaning-bearing connections "
            "come only from the Target and its scientific contract. "
            if has_style_reference else
            "Use a clean white background, flat academic vector style, dark navy outlines, cream, muted blue "
            "and teal, plus one restrained contrast color. "
        )
        executable_style = (intent or {}).get("style_spec")
        executable_style_text = ""
        if isinstance(executable_style, dict):
            if executable_style.get("authority") == "paper_conservative":
                style_policy = (
                    "The supplied style reference was judged incompatible with this scientific task. Do not copy its "
                    "layout, typography, palette, dashboard/card grammar, or decorative motifs. Use it only as weak "
                    "negative evidence; the executable StyleSpec below is the sole presentation authority. "
                )
            executable_style_text = (
                "Follow this executable StyleSpec for presentation; render all scientific labels legibly "
                "for later editable reconstruction: " + json.dumps(executable_style, ensure_ascii=False)[:1700] + ". "
                "Do not add an oversized title, repeated numbered dashboard cards, decorative badges, gradients, "
                "shadows, pastel proliferation, or excessive rounded containers unless StyleSpec explicitly allows it. "
            )
        structure_policy = (
            "The STRUCTURE-ONLY input consists of bounded layout parameters; all source pixels and "
            "scientific descriptions are withheld. These parameters are optional presentation hints, "
            "never authority to add or remove a source-required branch, entity, label or relation. "
            "The Target and scientific contract determine semantic hierarchy, flow and completeness. "
            if has_structure_reference else ""
        )
        prompt = (
            "Draw a complete, publication-quality scientific composition sketch on a wide landscape canvas. "
            "Use readable short labels, clear hierarchy, continuous directed connectors and balanced whitespace. "
            "Render identity-bearing scientific imagery recognizably: do not replace required portraits, "
            "specimens or comparison content with empty frames or generic image-placeholder icons. "
            "Schematic symbols are fine for abstract concepts. Illustrative examples must not masquerade as "
            "measured results; never invent numbers, outcomes, entities or edges.\n"
            f"{structure_policy}{style_policy}{executable_style_text}\n"
            f"Target: {description}\n"
            f"Reference roles: {reference_text}\n"
            f"Scientific intent:\n{intent_text}\n"
            "Follow the visual abstraction plan, not a one-box-per-fact checklist: show required claims, "
            "group supporting facts, and keep implicit facts off the canvas. Preserve required notation and "
            "relation direction. Add no supporting row unless required by the target; avoid a standalone legend "
            "or takeaway when local labels suffice. If and only if the Target explicitly requires feedback, "
            "draw its own channel. Render scientific labels only, never audit evidence, internal IDs or coordinates."
        )
        return prompt

    @staticmethod
    def _image_reference_text(selected_refs: Any) -> str:
        if not isinstance(selected_refs, dict):
            return "No explicit reference; use balanced academic composition."
        selected_refs = project_references({"selected_references":selected_refs})["selected_references"]
        parts = []
        for role in ("structure_reference", "style_reference"):
            item = selected_refs.get(role)
            if not isinstance(item, dict):
                continue
            parts.append(role+": "+json.dumps(item["transfer_spec"],ensure_ascii=False,sort_keys=True))
        return " | ".join(parts) or "No transferable reference parameters."

    @staticmethod
    def _content_contract_text(
        contract: Any,
        max_chars: int = 6000,
        *,
        include_truth_inventory: bool = False,
    ) -> str:
        """Render visual claims, optionally followed by the hidden truth audit.

        V2 separates knowing a fact from giving that fact its own visible mark.
        The image generator receives the abstraction plan only.  The sketch gate
        also receives the truth inventory so it can detect incorrect compression
        without rewarding literal transcription.
        """
        if not isinstance(contract, dict):
            return ""
        lines: list[str] = []
        claim = str(contract.get("communicative_claim") or "").strip()
        if claim:
            lines.append("Claim: " + claim[:500])

        def records(key: str, limit: int) -> list[dict[str, Any]]:
            value = contract.get(key)
            return [item for item in value[:limit] if isinstance(item, dict)] if isinstance(value, list) else []

        abstraction = contract.get("visual_abstraction")
        if isinstance(abstraction, dict):
            must_show = abstraction.get("must_show_visual_claims") or []
            if must_show:
                lines.append("MUST-SHOW VISUAL CLAIMS: " + "; ".join(
                    f"{str(item.get('claim') or '')} "
                    f"as {str(item.get('preferred_form') or 'compact visual encoding')[:120]}"
                    for item in must_show[:12] if isinstance(item, dict)
                ))
            grouped = abstraction.get("group_or_abstract") or []
            if grouped:
                lines.append("GROUP INTO COMPACT VISUALS: " + "; ".join(
                    f"{str(item.get('label') or '')[:100]} = {str(item.get('visual_form') or '')[:180]}"
                    for item in grouped[:16] if isinstance(item, dict)
                ))
            label_only = abstraction.get("label_only") or []
            if label_only:
                lines.append("LABEL-ONLY FACTS (no separate box): " + "; ".join(
                    str(item.get("label") or "")[:140]
                    for item in label_only[:16] if isinstance(item, dict)
                ))
            implicit = abstraction.get("may_remain_implicit") or []
            if implicit:
                lines.append("MAY REMAIN IMPLICIT: " + "; ".join(
                    str(item.get("reason") or item.get("members") or "")[:160]
                    for item in implicit[:16] if isinstance(item, dict)
                ))
            groups = abstraction.get("recommended_visual_groups") or []
            if groups:
                lines.append("Recommended visual groups (adapt count/density to references): " + "; ".join(
                    f"{str(item.get('label') or '')[:100]} [{str(item.get('purpose') or '')[:140]}]"
                    for item in groups[:10] if isinstance(item, dict)
                ))
            prohibited = abstraction.get("prohibited_expansion") or []
            if prohibited:
                lines.append("DO NOT EXPAND INTO SEPARATE PANELS: " + "; ".join(
                    str(item)[:150] for item in prohibited[:16]
                ))
            rationale = str(abstraction.get("compression_rationale") or "").strip()
            if rationale:
                lines.append("Compression rationale: " + rationale[:600])
            # These are scientific prohibitions, not audit metadata.
            forbidden = contract.get("must_not_invent") or []
            if forbidden:
                lines.insert(0, "Do not invent: " + "; ".join(str(item) for item in forbidden))
            if not include_truth_inventory:
                return "\n".join(lines)[:max_chars]
            lines.append(
                "SCIENTIFIC TRUTH AUDIT BELOW: use it to reject incorrect compression; "
                "do not require every item to be separately visible."
            )

        # Exact source notation is the easiest content to lose to prompt
        # truncation and the hardest for downstream I2SVG to reconstruct. Keep
        # it ahead of longer entity/relation inventories.
        symbols = records("required_equations_symbols_numbers", 24)
        if symbols:
            lines.append("Required exact symbols/dimensions: " + "; ".join(
                f"{str(item.get('value') or '')[:100]} [{str(item.get('role') or '')[:100]}]"
                for item in symbols
            ))
        branches = records("parallel_or_branch_structure", 12)
        if branches:
            lines.append("Required parallel/branch topology: " + "; ".join(
                f"split {str(item.get('split_from') or '')[:60]} into "
                f"{' || '.join(str(value)[:150] for value in (item.get('branches') or [])[:5])}; "
                f"outputs {','.join(str(value)[:60] for value in (item.get('merge_or_outputs') or [])[:5])}"
                for item in branches
            ))
        entities = records("must_show_entities", 28)
        if entities:
            lines.append("Required modules/entities (short labels only): " + "; ".join(
                f"{str(item.get('id') or '')[:45]}={str(item.get('label') or '')[:90]}"
                + (f" [{str(item.get('role'))[:90]}]" if item.get("role") else "")
                for item in entities
            ))
        operations = records("must_show_operations", 24)
        if operations:
            lines.append("Required ordered operations: " + "; ".join(
                f"{str(item.get('label') or item.get('id') or '')[:100]}: "
                f"{','.join(str(value)[:45] for value in (item.get('inputs') or [])[:5])} -> "
                f"{','.join(str(value)[:45] for value in (item.get('outputs') or [])[:5])}"
                for item in operations
            ))
        relations = records("must_show_relations", 28)
        if relations:
            lines.append("Required directed relations: " + "; ".join(
                f"{str(item.get('from') or '')[:55]} -> {str(item.get('to') or '')[:55]} "
                f"({str(item.get('relation') or '')[:80]})"
                for item in relations
            ))
        regions = records("required_regions", 14)
        if regions:
            lines.append("Required narrative regions: " + "; ".join(
                f"{str(item.get('label') or '')[:100]} contains "
                f"{','.join(str(value)[:60] for value in (item.get('must_show') or [])[:10])}"
                for item in regions
            ))
        outputs = records("terminal_outputs", 14)
        if outputs:
            lines.append("Required terminal outputs: " + "; ".join(
                str(item.get("label") or item.get("id") or "")[:100] for item in outputs
            ))
        closure = contract.get("logical_closure_checks")
        if isinstance(closure, list) and closure:
            lines.append("Logical closure checks: " + "; ".join(str(item)[:150] for item in closure[:16]))
        forbidden = contract.get("must_not_invent")
        if isinstance(forbidden, list) and forbidden:
            lines.append("Do not invent: " + "; ".join(str(item)[:130] for item in forbidden[:12]))
        return "\n".join(lines)[:max_chars]

    @staticmethod
    def _image_intent_text(intent: dict[str, Any], max_chars: int = 6500) -> str:
        """Render a detailed but non-redundant visual brief for the image endpoint."""
        lines = [
            f"Class: {intent.get('figure_class') or intent.get('figure_type') or 'scientific figure'}",
            f"Narrative: {str(intent.get('global_narrative', ''))[:500]}",
            f"Visual brief: {str(intent.get('visual_brief', ''))[:900]}",
        ]
        contract_text = SketchGenerator._content_contract_text(
            intent.get("scientific_content_contract"), max_chars=6500
        )
        if contract_text:
            lines.append(
                "Authoritative scientific content contract (cover visually; do not transcribe audit evidence):\n"
                + contract_text
            )
        source_evidence = str(intent.get("source_evidence") or "").strip()
        if source_evidence and not contract_text:
            lines.append(
                "Grounded source evidence (truth grounding only; use the visual abstraction plan to decide what receives "
                "an independent visible mark, and never turn background prose into extra panels): "
                f"{source_evidence[:1600]}"
            )
        hierarchy = intent.get("visual_hierarchy")
        if hierarchy:
            lines.append(f"Hierarchy: {str(hierarchy)[:700]}")
        regions = intent.get("region_plan", [])
        if isinstance(regions, list) and regions:
            lines.append("Regions:")
            for region in regions[:10]:
                if not isinstance(region, dict):
                    continue
                must_show = ", ".join(str(item)[:80] for item in region.get("must_show", [])[:4])
                lines.append(
                    f"- {str(region.get('label', 'region'))[:100]}: "
                    f"{str(region.get('purpose', ''))[:180]}; show {must_show}; "
                    f"layout {str(region.get('preferred_layout', ''))[:140]}"
                )
        stages = intent.get("processing_stages", [])
        if isinstance(stages, list) and stages:
            lines.append("Stages:")
            for stage in stages[:10]:
                if not isinstance(stage, dict):
                    continue
                lines.append(
                    f"- {str(stage.get('stage', ''))[:100]}: "
                    f"{str(stage.get('intent', ''))[:160]}"
                )
        relations = intent.get("logical_relations", {})
        if isinstance(relations, dict):
            lines.append("Critical relations:")
            for key in ("critical_visible_paths", "bus_or_shared_relations"):
                for relation in relations.get(key, [])[:6]:
                    if not isinstance(relation, dict):
                        continue
                    lines.append(
                        f"- {str(relation.get('from', ''))[:130]} -> "
                        f"{str(relation.get('to', ''))[:160]}: "
                        f"{str(relation.get('relation', ''))[:160]}"
                    )
        concepts = intent.get("visualizable_concepts", [])
        if isinstance(concepts, list) and concepts:
            lines.append("Visual forms:")
            for item in concepts[:8]:
                if isinstance(item, dict):
                    lines.append(
                        f"- {str(item.get('concept', ''))[:90]} as "
                        f"{str(item.get('visual_form', ''))[:150]}"
                    )
        constraints = intent.get("design_constraints", [])
        if isinstance(constraints, list) and constraints:
            lines.append("Constraints: " + "; ".join(str(item)[:140] for item in constraints[:10]))
        corrections = [str(item) for item in intent.get("design_constraints", [])
                       if str(item).startswith(("CORRECT:", "Regenerate once"))]
        return "\n".join(corrections) + "\n" + "\n".join(lines)[:max_chars]

    @staticmethod
    def _image_backed_svg(image_path: Path) -> str:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            'width="1600" height="900" viewBox="0 0 1600 900">'
            '<rect width="1600" height="900" fill="#ffffff"/>'
            f'<image x="0" y="0" width="1600" height="900" preserveAspectRatio="xMidYMid meet" '
            f'xlink:href="data:image/png;base64,{encoded}"/>'
            "</svg>"
        )

    def _api_layout(
        self,
        description: str,
        structures: list[dict[str, Any]] | dict[str, Any],
        styles: list[dict[str, Any]],
        intent: dict[str, Any] | None,
        candidate_index: int,
    ) -> dict[str, Any]:
        intent = SketchGenerator._compact_visual_intent(intent)
        references = SketchGenerator._compact_references(structures, styles)
        variants = [
            "Use a clean compact left-to-right narrative. Add no supporting row unless the brief explicitly requires one.",
            "Use a grouped modular composition with asymmetric whitespace, but do not invent feedback paths or supporting panels.",
        ]
        prompt = (
            "Create a figure-level plan for hierarchical heterogeneous scientific figure generation.\n"
            f"Candidate: {chr(65 + candidate_index)}. {variants[candidate_index % len(variants)]}\n"
            "Description: " + description + "\n"
            "Scientific intent: " + str(intent or {}) + "\n"
            "Hierarchical references: " + str(references) + "\n"
            "Return JSON only with figure_type, narrative, regions (id, role, description, label, "
            "position [x,y,w,h]), connections (pairs of ids), constraints, and style (color, layout, density). "
            "This is only the Figure Level: define global story, topology, reading order, region boxes, "
            "and global constraints. Use 2-7 first-level narrative regions as a revisable prior; let explicit "
            "source evidence determine the exact count. Group subordinate steps inside a parent region instead "
            "of turning every detail into a new "
            "region. Primary regions must receive visibly more area than supporting regions. Use the central "
            "75-85% of the canvas with balanced whitespace; avoid isolated islands and large unused bands. "
            "Scientific intent.scientific_content_contract contains a complete truth inventory plus a selective "
            "visual_abstraction plan. Only must_show_visual_claims require independent visible encoding; compress "
            "group_or_abstract members, keep label_only facts inside existing modules, and do not create panels for "
            "may_remain_implicit facts. source_evidence is secondary grounding. "
            "Connections must represent only critical visible paths; merge repeated fan-in/fan-out through "
            "shared buses. Add a separate feedback channel only when the Target explicitly requires feedback; "
            "otherwise omit it. Do not invent supporting panels, evidence rows, or dashboards. Canvas is 1600x900."
        )
        layout = self.client.chat_json(
            "You are a scientific-figure Figure Level planner. Produce concise valid JSON only.",
            prompt,
        )
        self._validate_layout(layout)
        return layout

    @staticmethod
    def _mock_layout(description: str, candidate_index: int, intent: dict[str, Any] | None = None) -> dict[str, Any]:
        labels = ["Scientific Intent", "Hierarchical Retrieval", "Global Sketch", "FigureSpec", "Element Synthesis", "Semantic SVG"]
        roles = ["intent", "retrieval", "sketch", "specification", "generation", "output"]
        if candidate_index % 2:
            labels = ["Intent Parsing", "Figure/Region/Asset Retrieval", "Sketch Preference", "Region Routing", "Element Tools", "Editable Artifact"]
            roles = ["intent", "retrieval", "preference", "router", "generation", "output"]
        regions = []
        for index, (label, role) in enumerate(zip(labels, roles)):
            row_y = 275 if index < 3 else 545
            col_x = 100 + (index % 3) * 500
            regions.append({
                "id": f"region_{index + 1}",
                "role": role,
                "description": description if index == 0 else label,
                "label": label,
                "position": [col_x, row_y, 310, 160],
            })
        connections = [[f"region_{i}", f"region_{i + 1}"] for i in range(1, len(regions))]
        if candidate_index % 2:
            connections.append(["region_3", "region_1"])
            connections.append(["region_6", "region_4"])
        return {
            "figure_type": "hierarchical_heterogeneous_scientific_figure_generation",
            "narrative": (intent or {}).get("global_narrative", "Scientific figures are decomposed into regions and editable elements, then synthesized with heterogeneous tools."),
            "regions": regions,
            "connections": connections,
            "constraints": [
                "global topology must remain explicit",
                "region artifacts must keep local composition metadata",
                "text and connectors remain editable",
                "elements record generator and provenance",
            ],
            "style": {"color": "navy/blue/green/gold", "layout": "two-row hierarchical method diagram", "density": "medium", "variant": candidate_index},
        }

    @staticmethod
    def _validate_layout(layout: dict[str, Any]) -> None:
        if not isinstance(layout.get("regions"), list) or not layout["regions"]:
            raise ValueError("Layout plan must contain non-empty `regions`.")
        for region in layout["regions"]:
            if not {"id", "role", "description", "position"}.issubset(region):
                raise ValueError("Each layout region needs id, role, description and position.")

    @staticmethod
    def _sketch_svg(layout: dict[str, Any]) -> str:
        regions = layout["regions"]
        lookup = {region["id"]: region for region in regions}
        connectors = []
        for index, connection in enumerate(layout.get("connections", [])):
            source, target = connection
            if source not in lookup or target not in lookup:
                continue
            sx, sy, sw, sh = lookup[source]["position"]
            tx, ty, tw, th = lookup[target]["position"]
            if tx >= sx + sw:
                x1, y1 = sx + sw, sy + sh / 2
                x2, y2 = tx, ty + th / 2
                d = f"M {x1} {y1} C {(x1 + x2) / 2} {y1}, {(x1 + x2) / 2} {y2}, {x2} {y2}"
            else:
                x1, y1 = sx + sw / 2, sy + sh
                x2, y2 = tx + tw / 2, ty
                lane = min(850, max(y1, y2) + 36 + index * 4)
                d = f"M {x1} {y1} L {x1} {lane} L {x2} {lane} L {x2} {y2}"
            connectors.append(
                f'<path d="{d}" fill="none" stroke="#7B8794" stroke-width="2.2" '
                'marker-end="url(#sketch_arrow)" opacity="0.9"/>'
            )

        palette = {
            "header": "#F4F6F8",
            "input_group": "#E8F3F2",
            "processing_group": "#EDF2F8",
            "quality_gate": "#FFF3D1",
            "branching_split": "#FCEDE7",
            "output_group": "#E8F4EC",
            "summary_panel": "#F3F5F7",
            "chart_panel": "#EEF0FA",
            "illustrative_panel": "#F9F0E8",
            "feedback_path": "#FFF5D9",
        }
        boxes = []
        for region in layout["regions"]:
            x, y, w, h = region["position"]
            label = html.escape(region.get("label", region["role"].replace("_", " ").title()))
            fill = palette.get(region.get("role", ""), "#F5F7FA")
            font_size = max(12, min(20, int(w / max(5, len(label)) * 1.65)))
            words = label.split()
            lines: list[str] = []
            current: list[str] = []
            max_chars = max(8, int((w - 24) / (font_size * 0.55)))
            for word in words:
                candidate = " ".join([*current, word])
                if current and len(candidate) > max_chars:
                    lines.append(" ".join(current))
                    current = [word]
                else:
                    current.append(word)
            if current:
                lines.append(" ".join(current))
            lines = lines[:2]
            start_y = y + h / 2 - (len(lines) - 1) * font_size * 0.58
            text = "".join(
                f'<text x="{x + w / 2}" y="{start_y + line_index * font_size * 1.15}" '
                f'text-anchor="middle" font-family="Arial, sans-serif" font-size="{font_size}" '
                f'font-weight="700" fill="#24324A">{line}</text>'
                for line_index, line in enumerate(lines)
            )
            boxes.append(
                f'<g><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" '
                f'stroke="#728196" stroke-width="2"/>{text}</g>'
            )
        has_header = any(region.get("role") == "header" for region in regions)
        title = ""
        if not has_header:
            narrative = layout.get("narrative", {})
            title_text = narrative.get("title") if isinstance(narrative, dict) else ""
            if title_text:
                title = (
                    f'<text x="800" y="38" text-anchor="middle" font-family="Arial, sans-serif" '
                    f'font-size="24" font-weight="700" fill="#24324A">{html.escape(str(title_text))}</text>'
                )
        return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">
  <defs><marker id="sketch_arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#7B8794"/></marker></defs>
  <rect width="1600" height="900" fill="#ffffff"/>
  {title}
  {''.join(connectors)}
  {''.join(boxes)}
</svg>'''
