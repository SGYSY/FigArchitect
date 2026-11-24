from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any


class GeminiVLMClient:
    """Small optional Gemini SDK adapter for image-grounded JSON decisions."""

    def __init__(
        self,
        model_name: str = "gemini-3.6-flash",
        provider: str = "openai_compatible",
        base_url: str = "",
        timeout: int = 90,
        policy_phase: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.policy_phase = policy_phase

    @property
    def enabled(self) -> bool:
        if self.provider == "openai_compatible":
            if not os.environ.get("SCIFIG_API_KEY"):
                return False
            try:
                import openai  # type: ignore
            except ImportError:
                return False
            return True
        if not os.environ.get("GEMINI_API_KEY"):
            return False
        try:
            import google.generativeai  # type: ignore
        except ImportError:
            return False
        return True

    def generate_json(
        self,
        prompt: str,
        images: list[tuple[str, Path]],
    ) -> dict[str, Any]:
        if self.provider == "openai_compatible":
            return self._generate_proxy_json(prompt, images)
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        try:
            import google.generativeai as genai  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install google-generativeai to enable Gemini VLM.") from exc

        genai.configure(api_key=key)
        model = genai.GenerativeModel(self.model_name)
        content: list[Any] = [prompt]
        for label, path in images:
            mime_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            content.extend([label, {"mime_type": mime_type, "data": path.read_bytes()}])
        response = model.generate_content(
            content,
            generation_config={"temperature": 0.1, "response_mime_type": "application/json"},
        )
        return self._parse_json(response.text)

    def _generate_proxy_json(
        self,
        prompt: str,
        images: list[tuple[str, Path]],
    ) -> dict[str, Any]:
        key = os.environ.get("SCIFIG_API_KEY")
        if not key:
            raise RuntimeError("SCIFIG_API_KEY is not configured.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install openai to enable the compatible Gemini route.") from exc
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for label, path in images:
            media_type, image_bytes = self._bounded_image_bytes(path)
            encoded = base64.b64encode(image_bytes).decode("ascii")
            content.extend([
                {"type": "text", "text": label},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{encoded}"},
                },
            ])
        client = OpenAI(
            base_url=self.base_url,
            api_key=key,
            timeout=self.timeout,
            # VLM calls in this adapter are optional decision stages with
            # deterministic fallbacks. Avoid multiplying one timeout into
            # three opaque retries.
            max_retries=0,
        )
        request = {"model": self.model_name,
                   "messages": [{"role": "user", "content": content}], "temperature": 0.1}
        response = None
        response_complete = False
        error = None
        observation = None
        started = time.monotonic()
        from scientific_fig_agent.api.request_replay import bounded_replay_enabled
        if self.policy_phase and bounded_replay_enabled():
            from scientific_fig_agent.automation.evolution_runtime import apply_request_policy
            from scientific_fig_agent.automation.evolution_phase_experience import observed_json_request
            apply_request_policy(request, self.policy_phase)
            # The shared observer reserves/finalizes every physical attempt.
            # Returning here avoids this legacy adapter adding the same bill.
            _response, parsed = observed_json_request(client, request, self.policy_phase, self._parse_json,
                stage="reference_selection")
            return parsed
        try:
            if self.policy_phase:
                from scientific_fig_agent.automation.evolution_runtime import apply_request_policy
                apply_request_policy(request, self.policy_phase)
                from scientific_fig_agent.api.internal_json_transport import internal_json_completion
                response = internal_json_completion(client, request, phase=self.policy_phase)
            else:
                response = client.chat.completions.create(**request)
            response_complete = True
            parsed = self._parse_json(str(response.choices[0].message.content or ""))
            if self.policy_phase:
                from scientific_fig_agent.automation.evolution_phase_experience import record_phase_observation
                observation = record_phase_observation(request, self.policy_phase, stage="reference_selection", response=response, result=parsed)
            return parsed
        except Exception as exc:
            error = exc
            if response_complete:
                exc._scifig_json_parser_attempted = True
            if response is None:
                response = getattr(exc, "_scifig_partial_response", None)
            from scientific_fig_agent.automation.evolution_runtime import PolicyError
            if isinstance(exc, PolicyError):
                raise
            if self.policy_phase:
                from scientific_fig_agent.automation.evolution_phase_experience import record_phase_observation
                observation = record_phase_observation(request, self.policy_phase, stage="reference_selection", response=response, error=exc)
                if observation is not None:
                    exc._scifig_phase_request_id = observation["request_id"]
            if response_complete:
                # Preserve the old parse-error type; only transport errors were
                # wrapped before phase instrumentation was enabled. A partial
                # stream receipt (even chunks=0) is not a completed response.
                raise
            # The VLM route is optional in several stages (reference reranking,
            # icon review, and visual preference).  Normalize provider-specific
            # transport/status exceptions so those stages can use their
            # deterministic fallback instead of aborting the full figure run.
            wrapped = RuntimeError(f"Compatible VLM request failed: {exc}")
            for name in ("_scifig_partial_response", "_scifig_output_failure", "_scifig_dispatch_attempted",
                         "_scifig_phase_request_id", "_scifig_json_failure_evidence"):
                if hasattr(exc, name):
                    setattr(wrapped, name, getattr(exc, name))
            raise wrapped from exc
        finally:
            # Reference reranking previously had no ledger. This records only
            # the explicit internal policy route, never external judge calls.
            if self.policy_phase == "reference_selection" and os.environ.get("SCIFIG_HARNESS_RUN_DIR"):
                from scientific_fig_agent.automation.evolution_runtime import active_policy, provider_block_kind
                if active_policy() and getattr(error, "_scifig_dispatch_attempted", None) is not False:
                    from scientific_fig_agent.api.multimodel_client import UsageLedger
                    from scientific_fig_agent.automation.evolution_phase_experience import usage_is_known
                    raw = getattr(response, "usage", None)
                    usage = raw.model_dump() if hasattr(raw, "model_dump") else raw if isinstance(raw, dict) else {}
                    UsageLedger(Path(os.environ["SCIFIG_HARNESS_RUN_DIR"]) / "model_usage_reference.json").add({
                        "provider": "openai", "model": request["model"], "stage": "reference_selection",
                        "request_id": observation["request_id"] if observation is not None else None,
                        "response_id": getattr(response, "id", None),
                        "input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0),
                        "cache_read_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                        "usage_known": usage_is_known(usage),
                        "failed": error is not None, "latency_seconds": round(time.monotonic() - started, 3),
                        "failure_class": (getattr(error, "_scifig_output_failure", None)
                            or (provider_block_kind(error) if error is not None else None)),
                        "http_status": getattr(error, "status_code", None)})

    @staticmethod
    def _bounded_image_bytes(path: Path) -> tuple[str, bytes]:
        """Return a bounded observation image without modifying its source.

        Reference reranking can include a dozen publication-resolution figures.
        Encoding all originals may exceed gateway request limits even though a
        1600-pixel view contains enough information for visual selection.
        """
        raw = path.read_bytes()
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as image:
                if max(image.size) <= 1600 and len(raw) <= 3_000_000:
                    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
                    return mime, raw
                bounded = image.convert("RGB")
                bounded.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                bounded.save(buffer, format="JPEG", quality=86, optimize=True)
                return "image/jpeg", buffer.getvalue()
        except (ImportError, OSError, ValueError):
            mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            return mime, raw

    def extract_layout(
        self,
        image_path: Path,
        description: str,
        intent: dict[str, Any] | None,
        candidate_id: str,
    ) -> dict[str, Any]:
        return self.generate_json(
            (
                "Inspect this scientific-figure sketch and convert it into an executable layout plan. "
                f"It is candidate {candidate_id}. Preserve its visible grouping, reading order, "
                "relative geometry, feedback paths, and supporting panels. Use the supplied scientific "
                "description to repair unreadable image text. Consolidate subordinate details into their "
                "parent regions and keep 6-12 top-level regions. Primary regions must receive more area than "
                "supporting regions. If the image sketch contains accidental isolated islands, excessive empty "
                "bands, or tiny panels, repair those defects while preserving the intended topology. Use about "
                "75-85% of the usable canvas on an aligned grid. Canvas coordinates must be integers on "
                "a 1600x900 canvas. Return JSON only with: figure_type, narrative, regions "
                "(id, role, description, label, position [x,y,w,h]), connections (pairs of region IDs), "
                "constraints, and style (color, layout, density).\n"
                f"Description: {description}\nScientific intent: {intent or {}}"
            ),
            [(f"Candidate {candidate_id}", image_path)],
        )

    def rank_sketches(
        self,
        description: str,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        images = [
            (f"Candidate {candidate['candidate_id']}", Path(candidate["sketch_image_path"]))
            for candidate in candidates
        ]
        seen_references: set[str] = set()
        for candidate in candidates:
            for raw_path in candidate.get("reference_image_paths", []):
                path = Path(raw_path)
                if path.is_file() and str(path) not in seen_references:
                    seen_references.add(str(path))
                    images.append((f"Selected reference: {path.stem}", path))
        return self.generate_json(
            (
                "Compare these scientific-figure sketch candidates as a strict academic art director. "
                "Judge scientific faithfulness, explicit topology, reading order, hierarchy, whitespace, "
                "visual density, connector clarity, and suitability for later semantic SVG reconstruction. "
                "Explicitly check content coverage: every primary scientific stage, major input/output, "
                "branch, feedback or validation path requested by the target must have a visible role. "
                "Penalize candidates that collapse several meaningful stages into one generic icon, leave "
                "large unused regions, omit supporting evidence/examples, or achieve cleanliness by deleting "
                "content. Prefer controlled high information density with local hierarchy over sparse minimalism. "
                "Also judge whether each candidate uses the selected structure reference for organization "
                "and the selected style reference for visual language without copying their scientific content. "
                "Return JSON only as {\"winner\": \"A\", \"reason\": \"...\", "
                "\"scores\": {\"A\": 0.0, \"B\": 0.0}}.\n"
                f"Target description: {description}"
            ),
            images,
        )

    def select_references(
        self,
        description: str,
        intent: dict[str, Any],
        structure_candidates: list[dict[str, Any]],
        style_candidates: list[dict[str, Any]],
        project_root: Path,
    ) -> dict[str, Any]:
        """Visually rerank lexical candidates for two independent reference roles."""
        images: list[tuple[str, Path]] = []
        seen: set[str] = set()
        for role, candidates in (
            ("STRUCTURE CANDIDATE", structure_candidates),
            ("STYLE CANDIDATE", style_candidates),
        ):
            for candidate in candidates:
                raw_path = candidate.get("image_path")
                path = Path(str(raw_path)) if raw_path else None
                if path and not path.is_absolute():
                    path = project_root / path
                if not path or not path.is_file():
                    continue
                key = str(path.resolve())
                if key in seen:
                    continue
                seen.add(key)
                images.append((f"{role} ID={candidate.get('id')}", path))
        if not images:
            raise RuntimeError("No reference images are available for visual reranking.")
        return self.generate_json(
            (
                "Select two reference images for a new scientific figure. Evaluate the actual images, "
                "not only their labels. The structure reference should best match topology, grouping, "
                "panel proportions, reading order, narrative completeness, and workflow organization. "
                "Prefer a structure reference that demonstrates how to fit the target's expected number of "
                "stages, branches, evidence panels, outputs, and feedback paths without large dead space. "
                "If Scientific intent contains target_visual_budget, treat its complexity tier, soft group/lane "
                "limits, supporting-region policy, and text density as the target capacity. Do not infer desired "
                "density from source-document length, and do not choose a dense reference for a compact target "
                "merely because both discuss a complex scientific topic. "
                "The style reference should "
                "best match palette, line weights, icon language, visual density, whitespace, and the target's "
                "artifact genre. For a method/workflow/architecture figure, choose a diagram-dominant paper "
                "figure, not a dataset montage, benchmark or evaluation sheet, result plot, photograph/prose "
                "page, poster, or low-versus-high visual example, even if its colors look polished. Prefer the "
                "reference whose abstraction level and text-to-geometry ratio resemble a human-authored paper "
                "diagram. The two references may be different images. Do not select based on copied scientific "
                "content. Also distill only transferable properties from each selected image. The structure spec "
                "must describe geometry/topology without palette, typography, subject matter, or visible labels. "
                "The style spec must describe visual language without copying layout or scientific entities. "
                "Its forbidden motifs should include redundant legends, takeaway callouts, or explanatory footer strips "
                "when the selected paper style relies on direct local labels instead. "
                "Return JSON only as "
                "{\"structure_reference_id\":\"...\",\"structure_reason\":\"...\","
                "\"structure_transfer_spec\":{\"panel_grammar\":\"...\",\"reading_order\":\"...\","
                "\"area_ratios\":\"...\",\"branching_pattern\":\"...\",\"connector_routing\":\"...\","
                "\"density_and_whitespace\":\"...\"},"
                "\"style_reference_id\":\"...\",\"style_reason\":\"...\","
                "\"style_transfer_spec\":{\"background\":\"...\",\"palette\":\"...\","
                "\"line_and_border_language\":\"...\",\"typography\":\"...\","
                "\"icon_language\":\"...\",\"text_to_geometry_ratio\":\"...\","
                "\"forbidden_motifs\":[\"...\"]}}.\n"
                f"Target figure: {description}\nScientific intent: {intent}"
            ),
            images,
        )

    def extract_region_elements(
        self,
        image_path: Path,
        description: str,
        layout: dict[str, Any],
    ) -> dict[str, Any]:
        """Recover visible region-internal content from the selected sketch."""
        compact_regions = [
            {
                "id": region.get("id"),
                "role": region.get("role"),
                "label": region.get("label"),
                "position": region.get("position"),
            }
            for region in layout.get("regions", [])
        ]
        return self.generate_json(
            (
                "Inspect the selected scientific-figure sketch and decompose the visible content inside "
                "every supplied region. Recover meaningful submodules, short local labels, icon concepts, "
                "mini charts/cards, and local connections. Do not describe borders or the region title. "
                "Use only these element kinds when possible: document, image, web, table, chart, database, "
                "filter, check, split, human, model, tag, question, text, metric, card, arrow. Use custom "
                "only for a scientifically specific visual that cannot be represented by those primitives. "
                "Keep 3-8 elements per content region and labels under 28 characters. Connections must use "
                "element IDs from the same region. For each element, estimate its visible bounding box inside "
                "the region CONTENT AREA (below the region title) as normalized [x,y,width,height] values from "
                "0 to 1. Preserve parallel columns, nested groups, and relative scale from the sketch. Return JSON only as "
                "{\"regions\":[{\"region_id\":\"...\",\"composition\":\"vertical_list|grid|flow|chart|cards\","
                "\"elements\":[{\"id\":\"...\",\"kind\":\"...\",\"label\":\"...\",\"detail\":\"...\","
                "\"importance\":\"primary|secondary\",\"group\":\"...\",\"bbox\":[0.0,0.0,0.5,0.2]}],"
                "\"connections\":[{\"source\":\"...\",\"target\":\"...\",\"style\":\"solid|dashed\"}]}]}. "
                "Do not invent numeric measurements; use semantic labels when exact values are absent.\n"
                f"Target figure: {description}\nRegions: {json.dumps(compact_regions, ensure_ascii=False)}"
            ),
            [("Selected global sketch", image_path)],
        )

    def extract_single_region_scene(
        self,
        image_path: Path,
        description: str,
        region: dict[str, Any],
        figure_context: dict[str, Any],
    ) -> dict[str, Any]:
        """Analyze one region per call so local hierarchy is not lost in a global prompt."""
        return self.generate_json(
            (
                "Inspect only the named target region in this scientific-figure sketch. The full sketch is "
                "provided to preserve context, but do not analyze or duplicate neighboring regions. Decompose "
                "the target into meaningful modules, then describe each module's icon concept, primary text, "
                "optional secondary text, relative bounding box, group, and importance. A module is a local "
                "visual unit such as icon + title + detail, a mini chart, a scientific asset, or a decision gate. "
                "Do not include the region border or region title as modules. Preserve visible module count, "
                "relative scale, alignment, parallel structure, and local connector direction. Avoid generic "
                "three-circle diagrams and do not invent measurements. The supplied image is a crop of the "
                "target region, so estimate geometry directly from that crop. For every pictorial module also "
                "return visual_bbox: the tight normalized box around only the visible icon or scientific object, "
                "excluding its label, descriptive text, connector lines, card border, and neighboring objects. "
                "Use null for visual_bbox when the module is text-only, a chart/table that should remain native, "
                "or when a clean visual-only crop is not possible. Also identify its visual grammar: "
                "illustration_flow for free-standing scientific objects connected by arrows, single_illustration "
                "for one dominant visual, data_panel for charts/checklists, and card_grid only when internal "
                "visible cards really exist. Count visible internal containers; invisible semantic groups do not "
                "count. Return JSON only as "
                "{\"region_id\":\"...\",\"composition\":\"vertical_list|grid|flow|chart|cards\","
                "\"visual_mode\":\"illustration_flow|single_illustration|data_panel|card_grid\","
                "\"visible_container_count\":0,"
                "\"color_role\":\"default|input|process|validation|output|warning\","
                "\"modules\":[{\"id\":\"...\",\"kind\":\"document|image|web|table|chart|database|filter|"
                "check|split|human|model|tag|question|text|metric|card|arrow|custom\","
                "\"primary_text\":\"...\",\"secondary_text\":\"...\",\"importance\":\"primary|secondary\","
                "\"group\":\"...\",\"bbox\":[0.0,0.0,0.5,0.2],"
                "\"visual_bbox\":[0.05,0.05,0.18,0.18]|null}],"
                "\"connections\":[{\"source\":\"...\",\"target\":\"...\",\"kind\":\"local_flow|feedback|"
                "association\",\"style\":\"solid|dashed\"}]}. Use module IDs in connections. "
                "Keep text concise and recover unreadable image text from the scientific description.\n"
                f"Scientific figure: {description}\n"
                f"Figure context: {json.dumps(figure_context, ensure_ascii=False)}\n"
                f"Target region: {json.dumps(region, ensure_ascii=False)}"
            ),
            [(f"TARGET REGION CROP={region.get('id')}", image_path)],
        )

    def refine_complex_region_scene(
        self,
        image_path: Path,
        description: str,
        region: dict[str, Any],
        first_pass: dict[str, Any],
        figure_context: dict[str, Any],
    ) -> dict[str, Any]:
        """Second pass for dense regions whose first pass collapsed local scientific content."""
        return self.generate_json(
            (
                "Perform a second, more detailed analysis of the named target region. The first pass is too "
                "coarse for editable reconstruction. Preserve 2-4 top-level macro modules, but decompose every "
                "dense macro module into its visible submodules. For example, a modeling pipeline may contain "
                "alignment, shared representation, fusion, selection, ranking, and interpretation; a validation "
                "module may contain ROC, calibration, decision curve, external validation, and subgroup analysis; "
                "a quality-gate module may contain several named checks. Do not flatten these into a detail "
                "sentence. Do not invent scientific stages that are absent from the sketch or description. "
                "Return JSON only as {\"region_id\":\"...\",\"composition\":\"flow|grid|cards|vertical_list\","
                "\"visual_mode\":\"illustration_flow|single_illustration|data_panel|card_grid\","
                "\"visible_container_count\":0,"
                "\"color_role\":\"...\",\"modules\":[{\"id\":\"...\",\"kind\":\"...\","
                "\"primary_text\":\"...\",\"secondary_text\":\"\",\"importance\":\"primary|secondary\","
                "\"group\":\"...\",\"bbox\":[0,0,1,1],\"visual_bbox\":[0,0,1,1]|null,"
                "\"submodules\":[{\"id\":\"...\",\"kind\":\"...\","
                "\"primary_text\":\"...\",\"secondary_text\":\"...\"}]}],\"connections\":[{\"source\":\"...\","
                "\"target\":\"...\",\"kind\":\"local_flow|feedback|association\",\"style\":\"solid|dashed\"}]}. "
                "Use readable display text, never snake_case identifiers as primary_text. Keep each submodule "
                "label under 28 characters.\n"
                f"Scientific figure: {description}\n"
                f"Figure context: {json.dumps(figure_context, ensure_ascii=False)}\n"
                f"Target region: {json.dumps(region, ensure_ascii=False)}\n"
                f"First pass to refine: {json.dumps(first_pass, ensure_ascii=False)}"
            ),
            [(f"TARGET REGION CROP; REFINE REGION={region.get('id')}", image_path)],
        )

    def localize_region_visual_assets(
        self,
        image_path: Path,
        region: dict[str, Any],
        modules: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Dedicated second pass for tight icon-only boxes.

        Keeping this separate from semantic decomposition reduces the tendency
        to return the entire icon+label module as one visual box.
        """
        targets = [
            {
                "module_id": module.get("id"),
                "kind": module.get("kind"),
                "label": module.get("primary_text") or module.get("label"),
                "module_bbox": module.get("bbox"),
            }
            for module in modules
        ]
        return self.generate_json(
            (
                "Act only as a visual-object localizer for this one cropped scientific-figure region. "
                "The supplied module list is authoritative. For each module, decide whether there is one clean "
                "pictorial asset that can be cropped and reused independently. A clean asset may be an instrument, "
                "organism, molecule, person, robot, database symbol, document symbol, or other isolated icon. "
                "Its visual_bbox must tightly cover only that pictorial object. It must exclude every word, label, "
                "number, chart axis, table, connector, arrow, bracket, card border, region border, and neighboring "
                "object. Do not return the full module bbox. If the visual cannot be separated cleanly, return null "
                "and clean_isolated=false. Use normalized [x,y,width,height] coordinates relative to this exact "
                "crop. Return JSON only as {\"items\":[{\"module_id\":\"...\","
                "\"visual_bbox\":[0.1,0.2,0.2,0.3]|null,\"clean_isolated\":boolean,"
                "\"confidence\":0.0,\"reason\":\"...\"}]}. Return every module_id exactly once.\n"
                f"Region: {json.dumps(region, ensure_ascii=False)}\n"
                f"Modules: {json.dumps(targets, ensure_ascii=False)}"
            ),
            [(f"EXACT REGION CROP={region.get('id')}", image_path)],
        )

    def select_asset_candidate(
        self,
        concept: str,
        candidates: list[dict[str, Any]],
        project_root: Path,
        style_reference_path: Path | None = None,
    ) -> dict[str, Any]:
        images: list[tuple[str, Path]] = []
        for candidate in candidates:
            raw_path = candidate.get("path")
            path = Path(str(raw_path)) if raw_path else None
            if path and not path.is_absolute():
                path = project_root / path
            if path and path.is_file():
                images.append((f"ASSET ID={candidate.get('id')}", path))
        if style_reference_path and style_reference_path.is_file():
            images.append(("CURRENT STYLE REFERENCE", style_reference_path))
        if not images:
            raise RuntimeError("No visual asset candidates are available.")
        return self.generate_json(
            (
                "Choose an existing asset only if it accurately represents the requested concept and fits "
                "the current scientific figure's visual language. Judge the actual candidate images. Reject "
                "generic, semantically adjacent, overly detailed, or stylistically inconsistent assets. "
                "Return JSON only as {\"selected_asset_id\":\"asset-id-or-none\","
                "\"confidence\":0.0,\"reason\":\"...\"}. Use \"none\" when generation is preferable.\n"
                f"Requested concept: {concept}"
            ),
            images,
        )

    def review_icon_asset(
        self,
        concept: str,
        icon_path: Path,
        style_reference_path: Path | None = None,
    ) -> dict[str, Any]:
        images = [("GENERATED ICON", icon_path)]
        if style_reference_path and style_reference_path.is_file():
            images.append(("STYLE REFERENCE", style_reference_path))
        from PIL import Image

        alpha = Image.open(icon_path).convert("RGBA").getchannel("A")
        histogram = alpha.histogram()
        transparent_ratio = histogram[0] / max(1, sum(histogram))
        report = self.generate_json(
            (
                "Review this generated academic icon for admission to a reusable scientific-figure asset pool. "
                "The authoritative icon system is minimal cute academic vector art with a thick consistent dark "
                "navy outline, cream or warm-white base, muted blue/teal accents, rounded geometry, and transparent "
                "background. Do not reject a clean thick outline merely because the broader figure reference uses "
                "lighter borders; use the reference only for palette and overall academic restraint. "
                "Reject generic node graphs, three-circle placeholders, ambiguous symbols, text or letters, "
                "decorative frames, opaque backgrounds, excessive detail, style drift, and icons that become "
                "unrecognizable at 64 px. Judge semantic accuracy for the requested concept and family consistency "
                "with the style reference. Return JSON only as {\"approved\":boolean,\"quality_score\":0.0,"
                "\"semantic_score\":0.0,\"small_size_score\":0.0,\"style_score\":0.0,"
                "\"reason\":\"...\"}. Approval requires every component score >= 0.78 and "
                "quality_score >= 0.82. Use an absolute admission scale and the full 0-1 range: 0.90 means "
                "publication-ready, 0.82 means safely reusable without repair, 0.70 means usable only after "
                "repair, and below 0.60 means reject. Do not center, compress, or rank-normalize scores.\n"
                f"Deterministic alpha inspection reports {transparent_ratio:.1%} fully transparent pixels; "
                "do not report an opaque background when this value is above 20%.\n"
                f"Requested concept: {concept}"
            ),
            images,
        )
        for key in ("quality_score", "semantic_score", "small_size_score", "style_score"):
            report[key] = self._unit_score(report.get(key, 0))
        report["approved"] = bool(
            report.get("approved")
            and report["quality_score"] >= 0.82
            and min(
                report["semantic_score"],
                report["small_size_score"],
                report["style_score"],
            )
            >= 0.78
        )
        reason = str(report.get("reason", "")).lower()
        hard_failures = (
            "wrong concept", "semantically wrong", "ambiguous symbol", "generic placeholder",
            "contains text", "contains letters", "watermark", "cropped object",
        )
        report["transparent_ratio"] = round(transparent_ratio, 4)
        report["usable_run_local"] = bool(
            report["approved"]
            or (
                report["quality_score"] >= 0.68
                and report["semantic_score"] >= 0.65
                and report["small_size_score"] >= 0.60
                and report["style_score"] >= 0.64
                and transparent_ratio >= 0.20
                and not any(token in reason for token in hard_failures)
            )
        )
        return report

    def review_region_illustration(
        self,
        concept: str,
        illustration_path: Path,
        sketch_crop_path: Path | None = None,
        style_reference_path: Path | None = None,
    ) -> dict[str, Any]:
        images = [("GENERATED REGION ILLUSTRATION", illustration_path)]
        if sketch_crop_path and sketch_crop_path.is_file():
            images.append(("LOCAL SKETCH COMPOSITION", sketch_crop_path))
        if style_reference_path and style_reference_path.is_file():
            images.append(("STYLE REFERENCE", style_reference_path))
        report = self.generate_json(
            (
                "Review this generated scientific mini-scene for admission to a reusable region-illustration "
                "pool. It must accurately depict every requested scientific object, preserve the local sketch's "
                "object count and composition when supplied, and match the academic vector style reference. "
                "Reject wrong instruments or anatomy, missing or duplicated objects, generic placeholders, text, "
                "letters, numbers, labels, card frames, decorative backgrounds, watermarks, cropped objects, "
                "unexplained connector lines, and style drift. The asset should remain clear when placed inside a "
                "roughly 180 px workflow region. Return JSON only as {\"approved\":boolean,"
                "\"quality_score\":0.0,\"semantic_score\":0.0,\"composition_score\":0.0,"
                "\"style_score\":0.0,\"clean_asset_score\":0.0,\"reason\":\"...\"}. "
                "Use an absolute admission scale and the full 0-1 range: 0.90 means publication-ready, "
                "0.82 means safely reusable without repair, 0.70 means usable only after repair, and below "
                "0.60 means reject. Do not center, compress, or rank-normalize scores. Approval requires "
                "quality_score >= 0.82 and every component score >= 0.78.\n"
                f"Requested region concept: {concept}"
            ),
            images,
        )
        for key in (
            "quality_score",
            "semantic_score",
            "composition_score",
            "style_score",
            "clean_asset_score",
        ):
            report[key] = self._unit_score(report.get(key, 0))
        report["approved"] = bool(
            report.get("approved")
            and report["quality_score"] >= 0.82
            and min(
                report["semantic_score"],
                report["composition_score"],
                report["style_score"],
                report["clean_asset_score"],
            )
            >= 0.78
        )
        return report

    def review_icon_suite(
        self,
        sheet_path: Path,
        items: list[dict[str, Any]],
        style_reference_path: Path | None = None,
    ) -> dict[str, Any]:
        images = [("GENERATED ICON SUITE", sheet_path)]
        if style_reference_path and style_reference_path.is_file():
            images.append(("STYLE REFERENCE", style_reference_path))
        ordered_items = [
            {
                "family_key": item.get("family_key"),
                "concept": item.get("concept"),
                "cell": item.get("cell"),
            }
            for item in items
        ]
        report = self.generate_json(
            (
                "Review this generated sprite sheet as a family of reusable scientific-figure icons. "
                "The authoritative icon system is minimal cute academic vector art with a thick consistent dark "
                "navy outline, cream or warm-white base, muted blue/teal accents, rounded geometry, and transparent "
                "background. Do not reject clean thick outlines merely because the broader figure reference uses "
                "lighter borders; use that reference only for palette and academic restraint. "
                "The supplied item list gives the exact row and column semantics. Judge every occupied cell "
                "independently for semantic accuracy, recognizability at 64 px, clean isolation within its cell, "
                "and consistency with the style reference. Reject text, letters, numbers, generic placeholders, "
                "wrong chart geometry, cell-border spill, ambiguous symbols, opaque decorative backgrounds, or "
                "style drift. Return JSON only as {\"approved\":boolean,\"quality_score\":0.0,\"reason\":\"...\","
                "\"items\":[{\"family_key\":\"...\",\"approved\":boolean,\"quality_score\":0.0,"
                "\"semantic_score\":0.0,\"small_size_score\":0.0,\"style_score\":0.0,\"reason\":\"...\"}]}. "
                "An individual icon is approved only when quality_score >= 0.82 and every component score >= 0.78. "
                "Use an absolute admission scale and the full 0-1 range: 0.90 means publication-ready, 0.82 means "
                "safely reusable without repair, 0.70 means usable only after repair, and below 0.60 means reject. "
                "Do not center, compress, or rank-normalize scores. "
                f"Ordered cells: {json.dumps(ordered_items, ensure_ascii=False)}"
            ),
            images,
        )
        normalized_items = []
        for item in report.get("items", []):
            if not isinstance(item, dict):
                continue
            normalized = dict(item)
            for key in ("quality_score", "semantic_score", "small_size_score", "style_score"):
                normalized[key] = self._unit_score(normalized.get(key, 0))
            normalized["approved"] = bool(
                normalized.get("approved")
                and normalized["quality_score"] >= 0.82
                and min(
                    normalized["semantic_score"],
                    normalized["small_size_score"],
                    normalized["style_score"],
                )
                >= 0.78
            )
            normalized_items.append(normalized)
        report["items"] = normalized_items
        report["quality_score"] = self._unit_score(report.get("quality_score", 0))
        report["approved"] = bool(
            report.get("approved")
            and normalized_items
            and all(item["approved"] for item in normalized_items)
        )
        return report

    def review_sketch_crop_sheet(
        self,
        sheet_path: Path,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Approve only clean visual-only crops from the selected Image2 sketch."""
        return self.generate_json(
            (
                "Review this contact sheet of candidate crops extracted from a selected scientific-figure "
                "sketch. Each cell is labeled with a crop_id and its intended concept. Approve a crop only "
                "when it contains one isolated, recognizable scientific icon or compact illustration that can "
                "be embedded back into an editable SVG. Reject any crop containing readable words, labels, "
                "numbers, captions, arrows, connector lines, card or panel borders, large background areas, "
                "neighboring modules, multiple unrelated objects, clipped subjects, or an object too tiny to "
                "remain recognizable. Small intrinsic symbols inside a chart-like icon count as text and should "
                "be rejected because charts and tables must remain native SVG. Return one result for every "
                "supplied crop_id. JSON only as {\"items\":[{\"crop_id\":\"C01\","
                "\"approved\":boolean,\"contains_text\":boolean,\"contains_container\":boolean,"
                "\"multiple_unrelated_objects\":boolean,\"reason\":\"...\"}]}.\n"
                f"Items: {json.dumps(items, ensure_ascii=False)}"
            ),
            [("CANDIDATE SKETCH CROPS", sheet_path)],
        )

    def compare_sketch_to_final(
        self,
        sketch_path: Path,
        final_preview_path: Path,
        region_ids: list[str],
    ) -> dict[str, Any]:
        report = self.generate_json(
            (
                "Compare the selected scientific-figure sketch with the reconstructed final SVG preview. "
                "The final may simplify decoration, but it should preserve global topology, region-internal "
                "content, local grouping, icon semantics, information density, and visual hierarchy. Penalize "
                "empty regions, generic placeholders, missing submodules, tiny text, and style drift. Return "
                "Do not penalize editable placeholders such as ~N, ~%, [question], or [answer] when the user "
                "did not provide real values; generated sketch numbers and scientific examples are illustrative "
                "and must not be copied as factual data. "
                "JSON only as {\"overall_score\":0.0,\"structure_score\":0.0,\"content_score\":0.0,"
                "\"style_score\":0.0,\"summary\":\"...\",\"region_findings\":[{\"region_id\":\"...\","
                "\"score\":0.0,\"missing_or_changed\":[\"...\"]}],\"highest_priority_fixes\":[\"...\"]}. "
                f"Valid region IDs: {region_ids}"
            ),
            [
                ("SELECTED SKETCH", sketch_path),
                ("FINAL SVG PREVIEW", final_preview_path),
            ],
        )
        for key in ("overall_score", "structure_score", "content_score", "style_score"):
            report[key] = self._unit_score(report.get(key, 0))
        for finding in report.get("region_findings", []):
            if isinstance(finding, dict):
                finding["score"] = self._unit_score(finding.get("score", 0))
        return report

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Gemini response must be a JSON object.")
        return data

    @staticmethod
    def _unit_score(value: Any) -> float:
        try:
            score = float(value)
        except (TypeError, ValueError):
            return 0.0
        if score > 1:
            score /= 100
        return round(max(0.0, min(1.0, score)), 4)
