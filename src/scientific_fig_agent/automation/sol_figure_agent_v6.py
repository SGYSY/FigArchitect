from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from scientific_fig_agent.automation.adaptive_sketch_v6 import select_prompt_sketch
from scientific_fig_agent.automation.capability_memory import CapabilityMemory
from scientific_fig_agent.automation.execution_limits import (
    ExecutionLimits,
    claim_resume,
    model_call_count,
    select_v6_profile,
)
from scientific_fig_agent.automation.sol_figure_agent_v3 import ToolDef
from scientific_fig_agent.automation.sol_figure_agent_v5 import (
    CapabilityCompleteFigureHarness,
)


ROOT = Path(__file__).resolve().parents[1]


def source_bbox_in_pixels(bbox: Any, source_size: Any = None) -> list[float] | None:
    """Interpret local crop xywh consistently in pixels or normalized [0, 1]."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        values = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values) or min(values) < 0 or min(values[2:]) <= 0:
        return None
    if max(values) <= 1:
        try:
            width, height = [float(value) for value in source_size]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(value) and value > 0 for value in (width, height)):
            return None
        values = [value * scale for value, scale in zip(values, (width, height, width, height))]
    return values


V6_RUNTIME_GUIDANCE = r"""
V6 COST-AWARE RUNTIME
- Preserve every V5 scientific, editability, pixels-first and durable-best gate. Cost reduction may remove redundant
  dispatch turns, but it may not remove evidence or weaken final acceptance.
- The ordinary controller can be a balanced model. A strong controller is mandatory for a major/blocking local repair,
  repeated tool/schema failure, capability escalation, or recovery after final-acceptance failure.
- Rendering, deterministic diagnostics, export dispatch and gate dispatch are mechanical phases and run directly in the
  harness. Do not spend a model turn deciding whether an obligatory next phase should execute.
- Stop immediately after the current revision passes hard diagnostics, pixels-first review, editable export and final
  acceptance. Do not continue decorating an accepted candidate.
- For reference-image reconstruction, identity-bearing photographic observations or trajectory frames may be extracted
  as tightly bounded local source crops. Never crop cards, labels, plots, prose, arrows or whole regions; those remain
  native editable elements. Prefer a source photo crop over generating a semantically similar but identity-changing photo.
- Context compaction preserves the prompt, source, current render, contract, current failure and durable-best identity.
  Current artifacts remain authoritative after compaction.
"""


class CostAwareFigureHarness(CapabilityCompleteFigureHarness):
    """V6 adds cost-aware routing and mechanical phase execution without changing V5 outputs or gates."""

    PROFILES = {"quality", "balanced", "economy", "reference_hybrid"}
    AUTO_PHASES = {"render", "visual_review", "export", "acceptance", "finish"}

    def __init__(
        self,
        *,
        profile: str = "balanced",
        controller_model: str = "gpt-5.6-terra",
        strong_model: str = "gpt-5.6-sol",
        image_model: str = "gpt-image-2",
        max_runtime_minutes: float = 30.0,
        max_model_calls: int = 120,
        **kwargs: Any,
    ) -> None:
        if profile not in self.PROFILES:
            raise ValueError(f"unknown V6 profile: {profile}")
        super().__init__(image_model=image_model, **kwargs)
        registry_override = os.environ.get("SCIFIG_CAPABILITY_REGISTRY")
        if registry_override:
            self.capability_registry_path = Path(registry_override).resolve()
        else:
            # V5 is a frozen quality baseline; V6 learns into a separate store.
            self.capability_registry_path = ROOT / "data" / "capability_registry_v6.json"
        self.capability_use_path = self.run_dir / "capability_uses_v6.json"
        self.capability_memory = CapabilityMemory(
            self.capability_registry_path,
            self.capability_use_path,
        )
        self.profile = profile
        self.controller_model = controller_model
        self.strong_model = strong_model
        self.image_model = image_model
        self.max_runtime_minutes = max(1.0, float(max_runtime_minutes))
        self.max_model_calls = max(1, int(max_model_calls))
        self.backend.review_execution_guard = self._controller_recovery_guard
        self._execution_started = time.monotonic()
        self._controller_failure_streak = 0
        self._automatic_step_count = 0
        self._last_controller_model = strong_model

        # The backend owns the independent visual critic and final acceptance.
        # Keep those sessions strong even when the ordinary controller is cheap.
        self.backend.model = strong_model
        self.routing_path = self.run_dir / "model_routing_v6.json"
        self.automatic_events_path = self.run_dir / "automatic_events_v6.jsonl"
        self.source_crop_path = self.run_dir / "source_crops_v6.json"
        self._save_routing_manifest()

    def _save_routing_manifest(self) -> None:
        payload = {
            "schema": "scientific_figure_model_routing/v6",
            "profile": self.profile,
            "controller_model": self.controller_model,
            "strong_model": self.strong_model,
            "image_model": self.image_model,
            "strong_stages": ["pixels_first_visual_critic", "final_acceptance"],
            "balanced_escalation": [
                "reference_image_global_contract_and_initial_build",
                "major_or_blocking_local_repair",
                "two_consecutive_controller_tool_failures",
                "capability_resolution_or_composition",
                "repair_after_final_acceptance_failure",
            ],
            "reference_hybrid_policy": {
                "contract": "strong",
                "assets_and_initial_build": "controller",
                "major_or_blocking_repair": "strong",
                "pixels_first_visual_critic": "strong",
                "final_acceptance": "strong",
            },
            "automatic_phases": sorted(self.AUTO_PHASES),
            "execution_limits": {
                "max_runtime_minutes": self.max_runtime_minutes,
                "max_model_calls": self.max_model_calls,
                "price_cap": None,
            },
            "v5_preserved": True,
        }
        self.routing_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def _current_failure_requires_strong(self) -> bool:
        state = self.backend.state
        latest = state.critic_reports[-1] if state.critic_reports else None
        if state.acceptance and state.acceptance.get("accepted") is not True:
            return True
        if not isinstance(latest, dict):
            return False
        for item in latest.get("failing_regions", []):
            if not isinstance(item, dict):
                continue
            if str(item.get("severity") or "").lower() in {"major", "blocking"}:
                return True
            failures = " ".join(str(value).lower() for value in item.get("failure_types", []))
            if any(token in failures for token in ("topology", "connector", "rasterized_text", "missing_branch")):
                return True
        return False

    def _controller_model_for_phase(self) -> str:
        from scientific_fig_agent.automation.evolution_runtime import route_for_phase
        route = route_for_phase(self._phase(), failure_streak=self._controller_failure_streak,
                                major_repair=self._phase() == "local_repair" and self._current_failure_requires_strong())
        self._evolution_selected_route = route
        if route:
            return route["model"]
        if self.profile == "quality":
            return self.strong_model
        if self._controller_failure_streak >= 2:
            return self.strong_model
        phase = self._phase()
        # Reference reconstruction is globally constrained by source geometry,
        # hierarchy, z-order and topology. A weak initial contract cannot be
        # repaired economically once V5's passed-region locks are active, so
        # Balanced spends strong-model budget on the two irreversible global
        # planning stages and saves cost on all mechanical dispatch instead.
        if (
            self.profile == "balanced"
            and str(self.input_payload.get("input_mode") or "") == "reference_image"
            and phase in {"contract", "assets_and_build"}
        ):
            return self.strong_model
        # Experimental mixed route for reference reconstruction: the irreversible
        # hierarchy/geometry contract remains strong, while bounded source-slot
        # extraction and first SceneSpec assembly may be delegated. Any major or
        # topology-related critic failure still escalates through the generic
        # strong-repair condition above.
        if (
            self.profile == "reference_hybrid"
            and str(self.input_payload.get("input_mode") or "") == "reference_image"
            and phase == "contract"
        ):
            return self.strong_model
        if phase == "local_repair" and (
            self.profile == "balanced" or self._current_failure_requires_strong()
        ):
            return self.strong_model
        return self.controller_model

    def _request(self, tools: list[dict[str, Any]]):  # type: ignore[override]
        selected = self._controller_model_for_phase()
        previous = self.model
        self.model = selected
        self._last_controller_model = selected
        self.events.append(
            "controller_model_selected",
            {
                "phase": self._phase(),
                "profile": self.profile,
                "model": selected,
                "failure_streak": self._controller_failure_streak,
            },
        )
        try:
            return super()._request(tools)
        finally:
            self.model = previous

    def _resolve_capability(self, args: dict[str, Any]) -> dict[str, Any]:
        result = super()._resolve_capability(args)
        if result.get("ok") is not True:
            return result
        candidate = self.capability_memory.ensure_candidate(dict(result["registry_match"]))
        verified = candidate.get("memory_status") == "verified"
        result["registry_candidate"] = candidate
        result["registry_match"] = candidate if verified else None
        result["reuse_allowed"] = verified
        result["memory_rule"] = (
            "candidate -> provisional after successful composition -> verified after final acceptance"
        )
        return result

    def _compose_component(self, args: dict[str, Any]) -> dict[str, Any]:
        result = super()._compose_component(args)
        capability_id = str(args.get("capability_id") or "")
        if result.get("ok") is True and capability_id:
            operators = list((result.get("composition_evidence") or {}).get("used_operators") or [])
            self.capability_memory.mark_provisional(
                capability_id,
                run_dir=self.run_dir,
                revision=self.backend.state.revision,
                operators=operators,
            )
            result["capability_memory_status"] = "provisional_until_final_acceptance"
        return result

    def _acceptance_structured_evidence(self) -> dict[str, Any]:
        """Expose editable atoms that can be visually plausible yet semantically wrong."""
        scene = self.backend.state.scene or {}
        texts = []
        connectors = []
        for element in scene.get("elements", []):
            if not isinstance(element, dict):
                continue
            if element.get("type") == "text" and len(texts) < 260:
                texts.append({
                    "id": element.get("id"),
                    "text": element.get("text"),
                    "region_id": element.get("region_id"),
                    "component_id": element.get("component_id"),
                    "bbox": [
                        element.get("x"), element.get("y"), element.get("w"), element.get("h")
                    ],
                    "font_size": element.get("fontSize"),
                })
            elif element.get("type") == "connector" and len(connectors) < 180:
                descriptor = " ".join(
                    str(element.get(key) or "")
                    for key in ("id", "role", "semantic_concept", "layout_role")
                ).lower()
                connectors.append({
                    "id": element.get("id"),
                    "region_id": element.get("region_id"),
                    "component_id": element.get("component_id"),
                    "semantic_concept": element.get("semantic_concept"),
                    "points": element.get("points"),
                    "arrow": bool(element.get("arrow", True)),
                    "directional_name_without_arrow": (
                        not bool(element.get("arrow", True))
                        and any(token in descriptor for token in (
                            "flow", "transition", "feedback", "update", "sequence", "output", "input",
                        ))
                    ),
                })
        evidence = {
            "schema": "scientific_figure_acceptance_evidence/v6",
            "purpose": (
                "Audit exact native text and directed topology in addition to raster appearance; "
                "do not infer correctness from clean pixels alone."
            ),
            "native_text_inventory": texts,
            "native_connector_inventory": connectors,
            "review_instructions": [
                "Compare every important visible label against the user request and authoritative source; reject typos, truncated words, placeholder ellipses, or semantically incomplete badges.",
                "Compare source flow direction and arrowheads against connector arrow flags and visible endpoints; a line that replaces an intended arrow is a blocking topology defect.",
                "Inspect compound components for local text/icon/line crowding even when the parent region has free whitespace.",
                "Localize every defect to the smallest valid parent region for repair.",
            ],
        }
        (self.run_dir / "acceptance_evidence_v6.json").write_text(
            json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return evidence

    def _independent_acceptance(self, args: dict[str, Any]) -> dict[str, Any]:
        state = self.backend.state
        evidence = self._acceptance_structured_evidence()
        original_prompt = state.prompt
        state.prompt = (
            original_prompt
            + "\n\nAUTOMATIC V6 STRUCTURED ACCEPTANCE EVIDENCE (audit, not new user content):\n"
            + json.dumps(evidence, ensure_ascii=False)
        )
        try:
            result = super()._independent_acceptance(args)
        finally:
            state.prompt = original_prompt
        if result.get("accepted") is True and result.get("_revision") == state.revision:
            promoted = self.capability_memory.promote_accepted(
                run_dir=self.run_dir,
                revision=state.revision,
            )
            if promoted:
                result["promoted_capabilities"] = promoted
                (self.run_dir / "acceptance.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
        return result

    def _execute_calls(self, calls: list[Any], definitions: dict[str, Any]):  # type: ignore[override]
        messages, images = super()._execute_calls(calls, definitions)
        failed = False
        for item in messages:
            try:
                result = json.loads(str(item.get("content") or "{}"))
            except json.JSONDecodeError:
                continue
            if result.get("ok") is False:
                failed = True
                break
        self._controller_failure_streak = self._controller_failure_streak + 1 if failed else 0
        return messages, images

    def _extract_source_crop(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self.sketch or not self.sketch.is_file():
            return {"ok": False, "error": "an authoritative source sketch is required"}
        role = str(args.get("role") or "")
        if role not in {"uploaded_photo", "irreducible_scene"}:
            return {
                "ok": False,
                "error": "source crops are restricted to uploaded_photo or irreducible_scene slots",
            }
        evidence = str(args.get("evidence") or "").strip()
        if not evidence:
            return {"ok": False, "error": "source-identity evidence is required"}
        bbox = args.get("source_bbox")
        with Image.open(self.sketch) as source:
            pixel_bbox = source_bbox_in_pixels(bbox, source.size)
        if pixel_bbox is None:
            return {"ok": False, "error": "source_bbox must be finite [x,y,w,h] in source-image pixels or normalized [0,1] coordinates"}
        x, y, w, h = [int(round(value)) for value in pixel_bbox]
        if w < 16 or h < 16:
            return {"ok": False, "error": "source crop is too small"}
        asset_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(args.get("asset_id") or "source_crop"))[:80]
        asset_id = asset_id.strip("_") or "source_crop"
        asset_dir = self.run_dir / "assets"
        asset_dir.mkdir(exist_ok=True)
        destination = asset_dir / f"{asset_id}.png"
        with Image.open(self.sketch).convert("RGBA") as source:
            if x < 0 or y < 0 or x + w > source.width or y + h > source.height:
                return {
                    "ok": False,
                    "error": "source_bbox escapes the authoritative image",
                    "source_size": [source.width, source.height],
                }
            source.crop((x, y, x + w, y + h)).save(destination)
            source_size = [source.width, source.height]
        self.backend.state.selected_assets[asset_id] = destination
        records: list[dict[str, Any]] = []
        if self.source_crop_path.is_file():
            try:
                value = json.loads(self.source_crop_path.read_text(encoding="utf-8"))
                if isinstance(value, list):
                    records = value
            except (OSError, json.JSONDecodeError):
                records = []
        record = {
            "asset_id": asset_id,
            "scene_src": f"assets/{destination.name}",
            "source_bbox": [x, y, w, h],
            "source_size": source_size,
            "role": role,
            "evidence": evidence,
            "policy": "local_identity_crop_only; native text/charts/connectors remain outside",
        }
        records.append(record)
        self.source_crop_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        self.backend.last_extra_images = [(f"EXTRACTED LOCAL SOURCE SLOT {asset_id}", destination)]
        return {"ok": True, **record}

    def _extract_source_crops(self, args: dict[str, Any]) -> dict[str, Any]:
        """Extract several independent source slots in one controller turn.

        This is intentionally a batch wrapper around the same restrictive
        single-crop policy.  It lowers dispatch cost without broadening what
        may be rasterized or allowing a whole reference region to slip into
        the editable reconstruction.
        """
        crops = args.get("crops")
        if not isinstance(crops, list) or not crops:
            return {"ok": False, "error": "crops must contain at least one local source slot"}
        if len(crops) > 16:
            return {"ok": False, "error": "at most 16 local source slots may be extracted per batch"}
        results: list[dict[str, Any]] = []
        previews: list[tuple[str, Path]] = []
        for crop in crops:
            if not isinstance(crop, dict):
                results.append({"ok": False, "error": "each crop must be an object"})
                continue
            result = self._extract_source_crop(crop)
            results.append(result)
            if result.get("ok") is True:
                path = self.run_dir / str(result["scene_src"])
                previews.append((f"EXTRACTED LOCAL SOURCE SLOT {result['asset_id']}", path))
        self.backend.last_extra_images = previews
        failures = [item for item in results if item.get("ok") is not True]
        return {
            "ok": not failures,
            "requested": len(crops),
            "extracted": len(results) - len(failures),
            "failed": len(failures),
            "results": results,
        }

    def _tool_defs(self) -> dict[str, ToolDef]:
        definitions = super()._tool_defs()
        obj = self._object_schema
        definitions["extract_source_crop"] = ToolDef(
            "extract_source_crop",
            "Extract one tightly bounded identity-bearing photo or irreducible scene from the authoritative reference. "
            "Never use for text, charts, arrows, cards, labels, or a whole region.",
            obj({
                "asset_id": {"type": "string"},
                "source_bbox": {
                    "type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                    "description": "[x,y,w,h] in source-image pixels, or all four values normalized to [0,1].",
                },
                "role": {"type": "string", "enum": ["uploaded_photo", "irreducible_scene"]},
                "evidence": {"type": "string"},
            }, ["asset_id", "source_bbox", "role", "evidence"]),
            self._extract_source_crop,
        )
        crop_schema = {
            "type": "object",
            "properties": {
                "asset_id": {"type": "string"},
                "source_bbox": {
                    "type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                    "description": "[x,y,w,h] in source-image pixels, or all four values normalized to [0,1].",
                },
                "role": {"type": "string", "enum": ["uploaded_photo", "irreducible_scene"]},
                "evidence": {"type": "string"},
            },
            "required": ["asset_id", "source_bbox", "role", "evidence"],
            "additionalProperties": False,
        }
        definitions["extract_source_crops"] = ToolDef(
            "extract_source_crops",
            "Batch-extract independent, tightly bounded identity-bearing photo or irreducible-scene slots from the "
            "authoritative reference. Each bbox must exclude native text, charts, arrows, labels, cards, and region frames.",
            obj({
                "crops": {
                    "type": "array", "items": crop_schema, "minItems": 1, "maxItems": 16,
                },
            }, ["crops"]),
            self._extract_source_crops,
        )
        return definitions

    def _available_names(self) -> list[str]:
        names = super()._available_names()
        if self.sketch and self._phase() in {"assets_and_build", "local_repair"}:
            names.extend(["extract_source_crop", "extract_source_crops"])
        return list(dict.fromkeys(names))

    def _append_automatic_event(self, phase: str, result: dict[str, Any], seconds: float) -> None:
        self._automatic_step_count += 1
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "index": self._automatic_step_count,
            "phase": phase,
            "result": result,
            "latency_seconds": round(seconds, 3),
        }
        with self.automatic_events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.events.append("automatic_phase", record)
        self.backend.state.save_state()

    def _run_automatic_phase(self) -> tuple[bool, dict[str, Any] | None]:
        """Run one obligatory non-design phase without paying for a controller dispatch turn."""
        phase = self._phase()
        if phase not in self.AUTO_PHASES:
            return False, None
        started = time.perf_counter()

        if phase == "render":
            render = self.backend._render_scene({})
            result: dict[str, Any] = {"ok": render.get("ok") is True, "render": render}
            if render.get("ok") is True:
                diagnostics = self._adaptive_diagnostics({})
                result["diagnostics"] = diagnostics
                # A successful diagnostic execution may intentionally report
                # passed=false. That is figure evidence for the critic/repair
                # loop, not a failure of this automatic runtime phase.
                result["ok"] = diagnostics.get("ok") is True
            self.backend.last_extra_images = []
        elif phase == "visual_review":
            result = self._blind_visual_critic({})
            self.backend.last_extra_images = []
        elif phase == "export":
            result = self.backend._export_outputs({})
            self.backend.last_extra_images = []
        elif phase == "acceptance":
            result = self._independent_acceptance({})
            self.backend.last_extra_images = []
        else:
            result = self.backend._finish({
                "summary": "V6 completed after current-revision diagnostics, pixels-first review, editable export and independent acceptance passed."
            })

        self._append_automatic_event(phase, result, time.perf_counter() - started)
        if result.get("ok") is not True:
            return True, {
                "status": "incomplete_but_resumable",
                "reason": f"automatic phase failed: {phase}",
                "phase": self._phase(),
                "result": result,
            }

        if phase == "finish":
            return True, {
                "status": "complete",
                "run_dir": str(self.run_dir),
                "svg": str(self.run_dir / "final.svg"),
                "png": str(self.run_dir / "final.png"),
                "pptx": str(self.run_dir / "final.pptx"),
                "acceptance": self.backend.state.acceptance,
                "controller_turns": self.turn,
                "automatic_steps": self._automatic_step_count,
                "profile": self.profile,
            }

        # A failed critic or acceptance has opened a localized repair phase.
        # Rotate immediately so the repair controller receives current source,
        # current pixels and the durable failure record without the old scene payload.
        if self._phase() == "local_repair":
            self._rotate_context(f"V6 localized repair after automatic {phase}")
        return True, None

    def _stage_prompt(self) -> str:
        return V6_RUNTIME_GUIDANCE + "\n" + super()._stage_prompt()

    def _state_summary(self) -> dict[str, Any]:
        from scientific_fig_agent.api.completion_wait import completion_wait_policy
        wait = completion_wait_policy()
        summary = super()._state_summary()
        summary["v6_routing"] = {
            "profile": self.profile,
            "controller_model": self.controller_model,
            "strong_model": self.strong_model,
            "current_controller_model": self._controller_model_for_phase(),
            "controller_failure_streak": self._controller_failure_streak,
            "automatic_steps": self._automatic_step_count,
            "routing_manifest": str(self.routing_path),
            "execution_limits": {
                "max_runtime_minutes": self.max_runtime_minutes,
                "max_model_calls": self.max_model_calls,
                "observed_model_calls": model_call_count(self.run_dir),
                **({"wall_clock_limit_enforced": False, "wait_policy": wait.record()} if wait is not None else {}),
            },
            "capability_memory": {
                "registry_path": str(self.capability_registry_path),
                "use_ledger_path": str(self.capability_use_path),
                "promotion_rule": "candidate -> provisional -> final-acceptance-verified",
            },
        }
        return summary

    def _execution_guard_reason(self) -> str | None:
        elapsed = time.monotonic() - self._execution_started
        from scientific_fig_agent.api.completion_wait import completion_wait_policy
        if completion_wait_policy() is None and elapsed >= self.max_runtime_minutes * 60:
            return "runtime_limit_reached"
        from scientific_fig_agent.automation.call_budget_policy import call_budget_limit_reached
        if call_budget_limit_reached(self.run_dir, self.max_model_calls,
                                     phase=self._phase(), source="v6_execution_guard"):
            return "model_call_limit_reached"
        return None

    def _stop_for_execution_guard(self, reason: str, model_turn: int) -> dict[str, Any]:
        result = {
            "status": "stopped_by_execution_guard",
            "reason": reason,
            "controller_turns": model_turn,
            "automatic_steps": self._automatic_step_count,
            "phase": self._phase(),
            "run_dir": str(self.run_dir),
            "profile": self.profile,
            "observed_model_calls": model_call_count(self.run_dir),
            "elapsed_seconds": round(time.monotonic() - self._execution_started, 3),
            "limits": {
                "max_runtime_minutes": self.max_runtime_minutes,
                "max_model_calls": self.max_model_calls,
                "price_cap": None,
            },
        }
        self.events.append("execution_guard_stopped", result)
        (self.run_dir / "v6_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return result

    def run(self) -> dict[str, Any]:
        adaptive = None
        if os.environ.get("SCIFIG_ADAPTIVE_TURN_BUDGET") == "progress_v1":
            from scientific_fig_agent.automation.adaptive_turn_budget import AdaptiveTurnBudget
            adaptive = AdaptiveTurnBudget(self.run_dir / "adaptive_turn_budget.json")
        model_turn = adaptive.data['used'] if adaptive else 0
        if getattr(self, "resume", False) and self.messages:
            # Do not replay an old provider payload verbatim after a checkpoint.
            # Rebuild one compact observation turn from durable state so current
            # aggregate image budgets and protocol adaptations always apply.
            self._rotate_context("resumed from durable checkpoint with provider-safe observations")
            self.resume = False
        def guard_for_phase():
            reason = self._execution_guard_reason()
            # Local rendering/export spends no model calls. Preserve a complete
            # authored candidate even when the last allowed call wrote it.
            if reason == "model_call_limit_reached" and self._phase() in {"render", "diagnostics", "export", "finish"}:
                return None
            return reason
        while True:
            guard_reason = guard_for_phase()
            if guard_reason:
                return self._stop_for_execution_guard(guard_reason, model_turn)
            # Mechanical states may cascade from render through acceptance and
            # finish without a controller call. A repair state breaks the loop.
            while self._phase() in self.AUTO_PHASES:
                guard_reason = guard_for_phase()
                if guard_reason:
                    return self._stop_for_execution_guard(guard_reason, model_turn)
                ran, terminal = self._run_automatic_phase()
                if not ran:
                    break
                if terminal is not None:
                    terminal["controller_turns"] = model_turn
                    terminal["automatic_steps"] = self._automatic_step_count
                    (self.run_dir / "v6_result.json").write_text(
                        json.dumps(terminal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    return terminal

            if adaptive:
                from scientific_fig_agent.api.completion_wait import completion_wait_policy
                adaptive.observe(self.backend.state)
                from scientific_fig_agent.automation.call_budget_policy import remaining_model_calls
                if not adaptive.permit(
                    remaining_model_calls(self.run_dir, self.max_model_calls,
                                          phase=self._phase(), source="adaptive_permit"),
                    (None if completion_wait_policy() is not None else
                     self.max_runtime_minutes * 60 - (time.monotonic() - self._execution_started)),
                ):
                    return self._stop_for_execution_guard("adaptive_turn_budget_exhausted", model_turn)
                adaptive.reserve_turn()
            elif model_turn >= self.max_turns:
                break
            model_turn += 1
            self.turn = model_turn
            if model_turn > 1 and (
                model_turn % 10 == 0 or self._estimated_context_chars() > 220_000
            ):
                self._rotate_context("V6 bounded cost-aware context window")

            definitions = self._tool_defs()
            allowed = {name: definitions[name] for name in dict.fromkeys(self._available_names())}
            if adaptive:
                from scientific_fig_agent.automation.adaptive_turn_budget import finishing_tools
                from scientific_fig_agent.automation.call_budget_policy import remaining_model_calls
                remaining_calls = remaining_model_calls(self.run_dir, self.max_model_calls,
                                                        phase=self._phase(), source="controller_budget_guidance")
                allowed = finishing_tools(allowed, self._phase(), remaining_calls)
                calls_guidance = (f"{remaining_calls} total model calls remain. "
                    if remaining_calls is not None else
                    "Call count is a cost warning, not a completion deadline. Continue the existing workflow only "
                    "while making verifiable progress; stop repeated invalid actions or missing evidence. ")
                reserve_guidance = ("The last 6 calls are reserved for assembly, review and critical repair. "
                                    if remaining_calls is not None else "")
                self.messages.append({"role": "user", "content": (
                    f"Budget: controller turn {model_turn}/{adaptive.data['limit']} "
                    f"(absolute ceiling 32), {calls_guidance}"
                    "Finish the current phase promptly: inspect only missing evidence, patch exact errors, "
                    "batch required assets, then write_scene. Avoid repeated contract inspection. "
                    f"{reserve_guidance}"
                    "Never omit required scientific content or bypass validation to fit the budget."
                )})
            guard_reason = self._execution_guard_reason()
            if guard_reason:
                return self._stop_for_execution_guard(guard_reason, model_turn)
            choice = self._request([tool.api_spec() for tool in allowed.values()])
            if self._handle_complete_tool_protocol(choice, allowed):
                self._controller_failure_streak += 1
                continue
            message = choice.message
            calls = list(message.tool_calls or [])
            assistant = {
                "role": "assistant",
                "content": message.content or "",
            }
            if calls:
                assistant["tool_calls"] = [call.model_dump() for call in calls]
            self.messages.append(assistant)
            self.events.append("assistant_turn", {
                "turn": model_turn,
                "phase": self._phase(),
                "controller_model": self._last_controller_model,
                "finish_reason": choice.finish_reason,
                "content": message.content,
                "tool_calls": [call.model_dump() for call in calls],
            })
            if not calls:
                self.messages.append({
                    "role": "user",
                    "content": "No tool was called. Continue the current phase using one of the available tools.",
                })
                self._persist_messages()
                continue
            unknown = [call.function.name for call in calls if call.function.name not in allowed]
            if unknown:
                for call in calls:
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps({
                            "ok": False,
                            "error": f"tool unavailable in current phase: {call.function.name}",
                        }),
                    })
                self._controller_failure_streak += 1
                self._persist_messages()
                continue

            tool_messages, images = self._execute_calls(calls, allowed)
            self.messages.extend(tool_messages)
            if images:
                content: list[dict[str, Any]] = [{
                    "type": "text",
                    "text": "Visual observations produced by the completed tools. Inspect them before the next mutation.",
                }]
                seen: set[Path] = set()
                for label, path in self._prepare_provider_images(images):
                    if path in seen or not path.is_file():
                        continue
                    seen.add(path)
                    content.extend(self._image_content(label, path))
                self.messages.append({"role": "user", "content": content})
            self._write_memory()
            self._persist_messages()

        result = {
            "status": "incomplete_but_resumable",
            "controller_turns": model_turn,
            "automatic_steps": self._automatic_step_count,
            "phase": self._phase(),
            "run_dir": str(self.run_dir),
            "profile": self.profile,
        }
        (self.run_dir / "v6_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the cost-aware, model-routed scientific figure harness V6"
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--sketch", type=Path)
    parser.add_argument("--reference", action="append", default=[], type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-turns", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--profile",
        choices=["auto", *sorted(CostAwareFigureHarness.PROFILES)],
        default="auto",
    )
    parser.add_argument("--controller-model", default="gpt-5.6-terra")
    parser.add_argument("--strong-model", default="gpt-5.6-sol")
    parser.add_argument("--image-model", default="gpt-image-2")
    parser.add_argument("--max-runtime-minutes", type=float)
    parser.add_argument("--max-model-calls", type=int, default=120)
    parser.add_argument("--max-resumes", type=int, default=1)
    args = parser.parse_args()

    payload = json.loads(args.input.resolve().read_text(encoding="utf-8"))
    limits = ExecutionLimits(max_model_calls=args.max_model_calls, max_resumes=args.max_resumes)
    runtime_minutes = args.max_runtime_minutes or limits.runtime_minutes(payload)
    selected_profile = select_v6_profile(payload) if args.profile == "auto" else args.profile
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output.resolve() if args.output else ROOT / "runs" / f"{stamp}_cost_aware_harness_v6"
    resume_guard = claim_resume(output, resume=args.resume, max_resumes=args.max_resumes)
    if not resume_guard["allowed"]:
        result = {
            "status": "stopped_by_execution_guard",
            "reason": resume_guard["reason"],
            "run_dir": str(output),
            "resume_guard": resume_guard,
        }
        (output / "v6_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    sketch = args.sketch.resolve() if args.sketch else None
    if sketch is None and str(payload.get("input_mode") or "prompt") == "prompt":
        sketch = select_prompt_sketch(
            payload=payload,
            output_dir=output / "sketch_preflight",
            controller_model=args.controller_model,
            strong_model=args.strong_model,
            image_model=args.image_model,
        )
    result = CostAwareFigureHarness(
        input_payload=payload,
        sketch=sketch,
        references=[path.resolve() for path in args.reference],
        run_dir=output,
        max_turns=args.max_turns,
        resume=args.resume,
        profile=selected_profile,
        controller_model=args.controller_model,
        strong_model=args.strong_model,
        image_model=args.image_model,
        max_runtime_minutes=runtime_minutes,
        max_model_calls=args.max_model_calls,
    ).run()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
