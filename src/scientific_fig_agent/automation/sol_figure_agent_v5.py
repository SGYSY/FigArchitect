from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scientific_fig_agent.automation.component_layout_dsl import (
    ComponentLayoutCompiler,
    CompositionError,
    validate_compiled_elements,
)
from scientific_fig_agent.automation.sol_figure_agent_v3 import ToolDef
from scientific_fig_agent.automation.sol_figure_agent_v4 import AdaptiveSolFigureHarness


ROOT = Path(__file__).resolve().parents[1]


V5_RUNTIME_GUIDANCE = r"""
V5 CAPABILITY-COMPLETE RUNTIME
- Keep the V4 evidence loop and its durable best candidate. The usual 2-7 first-level regions, 1-6 compound
  components per region, and >=11 px body text are useful scientific-design priors; do not relax them without visible
  source evidence.
- Never ask an image model to draw visible text, numeric charts, axes, connectors, matrices, or token sequences.
  Those are native editable atoms. Image2/pool assets are only local pictorial objects or continuous scene fragments.
- If ordinary atom-by-atom placement is too weak, do not keep approximating. Resolve a generic capability route,
  validate a recursive component composition, and rebuild only the failed compound component.
- A composition is a nested tree (group/card/sequence) whose leaves may be native text, shapes, token rows, matrices,
  networks, native bar/line charts, or explicit reviewed image slots. This is a reusable layout program, not a case rule.
- Capability resolution is evidence driven. Prefer native_dsl for symbolic/editable structures, image2_icon for one
  pictorial object, hybrid for symbolic structure plus local visuals, and preserve_crop only when source identity or
  an otherwise irreducible local scene is essential.
"""


class CapabilityCompleteFigureHarness(AdaptiveSolFigureHarness):
    """V5 closes V4's missing-capability loop with a safe compositional DSL."""

    ROUTES = {"native_dsl", "image2_icon", "hybrid", "preserve_crop"}

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.capability_registry_path = ROOT / "data" / "capability_registry_v5.json"
        self.capability_registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.capability_resolution_path = self.run_dir / "capability_resolutions.json"

    @staticmethod
    def _capability_key(component_type: str, missing_capability: str) -> str:
        normalized = " ".join((component_type + " " + missing_capability).lower().split())
        return "cap_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:14]

    @staticmethod
    def _load_json_list(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    @staticmethod
    def _save_json_list(path: Path, values: list[dict[str, Any]]) -> None:
        path.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _resolve_capability(self, args: dict[str, Any]) -> dict[str, Any]:
        component_type = str(args.get("component_type") or "").strip()
        missing = str(args.get("missing_capability") or "").strip()
        evidence = str(args.get("evidence") or "").strip()
        route = str(args.get("selected_route") or "").strip()
        if not component_type or not missing or not evidence or route not in self.ROUTES:
            return {
                "ok": False,
                "error": "component_type, missing_capability, evidence and a valid selected_route are required",
            }
        native_requirements = {
            "text": bool(args.get("requires_native_text")),
            "chart": bool(args.get("requires_numeric_chart")),
            "connectors": bool(args.get("requires_editable_connectors")),
        }
        forced_reason = None
        if any(native_requirements.values()) and route in {"image2_icon", "preserve_crop"}:
            route = "hybrid"
            forced_reason = "visible text, numeric charts and connectors must remain native editable atoms"
        if route == "preserve_crop" and not (self.sketch and self.sketch.is_file()):
            route = "hybrid" if any(native_requirements.values()) else "image2_icon"
            forced_reason = "preserve_crop requires an authoritative source sketch"

        key = self._capability_key(component_type, missing)
        record = {
            "id": key,
            "time": datetime.now(timezone.utc).isoformat(),
            "figure_revision": self.backend.state.revision,
            "component_type": component_type,
            "missing_capability": missing,
            "evidence": evidence,
            "selected_route": route,
            "native_requirements": native_requirements,
            "forced_reason": forced_reason,
            "generic_signature": str(args.get("generic_signature") or component_type).strip(),
            "status": "resolved",
        }
        resolutions = self._load_json_list(self.capability_resolution_path)
        resolutions.append(record)
        self._save_json_list(self.capability_resolution_path, resolutions)

        registry = self._load_json_list(self.capability_registry_path)
        reusable = next((item for item in registry if item.get("id") == key), None)
        if reusable is None:
            reusable = {
                "id": key,
                "component_type": component_type,
                "generic_signature": record["generic_signature"],
                "route": route,
                "operators": [],
                "validated_uses": 0,
                "created_at": record["time"],
            }
            registry.append(reusable)
            self._save_json_list(self.capability_registry_path, registry)
        next_tools = {
            "native_dsl": ["validate_component_composition", "compose_component"],
            "image2_icon": ["search_assets", "generate_icon"],
            "hybrid": ["search_assets", "generate_icon", "validate_component_composition", "compose_component"],
            "preserve_crop": ["validate_component_composition", "compose_component"],
        }[route]
        return {
            "ok": True,
            "resolution": record,
            "registry_match": reusable,
            "next_tools": next_tools,
            "instruction": "Validate a reusable composition before changing the current candidate; preserve the durable best.",
        }

    def _component_for_args(self, args: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        scene = self.backend.state.scene or {}
        component_id = str(args.get("component_id") or "")
        component = next(
            (item for item in scene.get("components", []) if str(item.get("id")) == component_id),
            None,
        )
        return component, component_id

    def _compile_composition(self, args: dict[str, Any]) -> dict[str, Any]:
        component, component_id = self._component_for_args(args)
        if not component:
            return {"ok": False, "error": f"unknown scene component: {component_id}"}
        spec = args.get("composition")
        if not isinstance(spec, dict):
            return {"ok": False, "error": "composition must be an object"}
        try:
            compiler = ComponentLayoutCompiler(
                region_id=str(component.get("region_id") or ""),
                component_id=component_id or "component",
                bbox=[float(value) for value in component.get("bbox", [])],
            )
            compiled = compiler.compile(spec)
        except (CompositionError, TypeError, ValueError) as exc:
            return {"ok": False, "error": f"composition compile failed: {exc}"}
        errors = validate_compiled_elements(compiled.elements, component.get("bbox") or [])
        image_elements = [item for item in compiled.elements if item.get("type") == "image"]
        chart_marks = [
            item for item in compiled.elements
            if item.get("type") in {"rect", "ellipse", "connector"}
            and any(name in compiled.used_operators for name in {"bar_chart", "line_chart", "matrix", "network"})
        ]
        result = {
            "ok": not errors,
            "component_id": component_id,
            "region_id": component.get("region_id"),
            "bbox": component.get("bbox"),
            "element_count": len(compiled.elements),
            "native_text_count": sum(1 for item in compiled.elements if item.get("type") == "text"),
            "native_connector_count": sum(1 for item in compiled.elements if item.get("type") == "connector"),
            "native_chart_or_network_marks": len(chart_marks),
            "local_raster_count": len(image_elements),
            "used_operators": sorted(compiled.used_operators),
            "warnings": compiled.warnings,
            "errors": errors,
            "elements": compiled.elements,
        }
        return result

    def _validate_component_composition(self, args: dict[str, Any]) -> dict[str, Any]:
        result = self._compile_composition(args)
        if result.get("ok") is not True:
            return result
        fixture_dir = self.run_dir / "capability_fixtures"
        fixture_dir.mkdir(exist_ok=True)
        component_id = str(result["component_id"])
        path = fixture_dir / f"{component_id}_r{self.backend.state.revision:03d}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        result["fixture_path"] = str(path)
        result.pop("elements", None)
        result["instruction"] = "The composition passed fixture checks. It may now be applied to this component."
        return result

    def _compose_component(self, args: dict[str, Any]) -> dict[str, Any]:
        compiled = self._compile_composition(args)
        if compiled.get("ok") is not True:
            return compiled
        component_id = str(compiled["component_id"])
        region_id = str(compiled["region_id"])
        latest = self.backend.state.critic_reports[-1] if self.backend.state.critic_reports else None
        if not latest or int(latest.get("_revision") or -1) != self.backend.state.revision:
            return {"ok": False, "error": "compose_component requires a current pixels-first critic report"}
        failing = {
            str(item.get("region_id"))
            for item in latest.get("failing_regions", []) if isinstance(item, dict)
        }
        if region_id not in failing:
            return {
                "ok": False,
                "error": "compose_component may only rebuild a critic-named failing parent region",
                "failing_regions": sorted(failing),
            }
        result = self._rebuild_components_adaptive({
            "target_region_ids": [region_id],
            "components": [{"component_id": component_id, "elements": compiled["elements"]}],
        })
        if result.get("ok") is not True:
            return result
        registry = self._load_json_list(self.capability_registry_path)
        signature = str(args.get("capability_id") or "")
        for item in registry:
            if item.get("id") == signature:
                item["validated_uses"] = int(item.get("validated_uses") or 0) + 1
                item["operators"] = sorted(set(item.get("operators") or []) | set(compiled["used_operators"]))
                item["last_used_at"] = datetime.now(timezone.utc).isoformat()
        self._save_json_list(self.capability_registry_path, registry)
        result["composition_evidence"] = {
            key: compiled[key]
            for key in (
                "element_count", "native_text_count", "native_connector_count",
                "native_chart_or_network_marks", "local_raster_count", "used_operators",
            )
        }
        return result

    @staticmethod
    def _composition_schema(obj: Any) -> dict[str, Any]:
        # Recursive JSON Schema is intentionally permissive here. The deterministic compiler is the
        # authoritative validator and returns precise errors tied to the generated fixture.
        return {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": [
                        "group", "card", "sequence", "text", "shape", "image", "token_row",
                        "bar_chart", "line_chart", "matrix", "network",
                    ],
                },
                "direction": {"type": "string", "enum": ["row", "column", "grid", "overlay"]},
                "children": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
            },
            "required": ["kind"],
            "additionalProperties": True,
        }

    def _tool_defs(self) -> dict[str, ToolDef]:
        definitions = super()._tool_defs()
        obj = self._object_schema
        route_fields = {
            "component_type": {"type": "string"},
            "missing_capability": {"type": "string"},
            "evidence": {"type": "string"},
            "generic_signature": {"type": "string"},
            "selected_route": {"type": "string", "enum": sorted(self.ROUTES)},
            "requires_native_text": {"type": "boolean"},
            "requires_numeric_chart": {"type": "boolean"},
            "requires_editable_connectors": {"type": "boolean"},
        }
        definitions.pop("request_capability", None)
        definitions["resolve_capability"] = ToolDef(
            "resolve_capability",
            "Resolve a missing generic renderer/layout capability to native DSL, Image2Icon, hybrid, or preserved-crop evidence. Native text/charts/connectors are enforced.",
            obj(route_fields, ["component_type", "missing_capability", "evidence", "selected_route"]),
            self._resolve_capability,
        )
        composition_schema = self._composition_schema(obj)
        definitions["validate_component_composition"] = ToolDef(
            "validate_component_composition",
            "Dry-run a recursive, topic-agnostic component layout program and verify containment, editability, chart routing and minimum text size.",
            obj({
                "component_id": {"type": "string"},
                "capability_id": {"type": "string"},
                "composition": composition_schema,
            }, ["component_id", "composition"]),
            self._validate_component_composition,
        )
        definitions["compose_component"] = ToolDef(
            "compose_component",
            "Compile a validated recursive layout program and atomically rebuild one compound component inside a critic-named failed region.",
            obj({
                "component_id": {"type": "string"},
                "capability_id": {"type": "string"},
                "composition": composition_schema,
            }, ["component_id", "composition"]),
            self._compose_component,
        )
        return definitions

    def _available_names(self) -> list[str]:
        # V5 replaces V4's passive ``request_capability`` report with the
        # executable resolve/validate/compose loop.  V4 can still advertise
        # the retired name in later phases, so filter it here as well as from
        # ``_tool_defs``.
        names = [name for name in super()._available_names() if name != "request_capability"]
        phase = self._phase()
        if phase == "assets_and_build":
            names.extend(["resolve_capability"])
        if phase == "local_repair":
            names.extend(["resolve_capability", "validate_component_composition", "compose_component"])
        return list(dict.fromkeys(names))

    def _stage_prompt(self) -> str:
        return V5_RUNTIME_GUIDANCE + "\n" + super()._stage_prompt()

    def _state_summary(self) -> dict[str, Any]:
        summary = super()._state_summary()
        summary["capability_runtime"] = {
            "schema": "scientific_figure_capability_runtime/v5",
            "registry_path": str(self.capability_registry_path),
            "resolutions_path": str(self.capability_resolution_path),
            "available_operators": sorted(ComponentLayoutCompiler.LEAF_KINDS | ComponentLayoutCompiler.CONTAINER_KINDS),
        }
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the capability-complete gpt-5.6-sol scientific figure harness v5")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--sketch", type=Path)
    parser.add_argument("--reference", action="append", default=[], type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-turns", type=int, default=84)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    payload = json.loads(args.input.resolve().read_text(encoding="utf-8"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output.resolve() if args.output else ROOT / "runs" / f"{stamp}_sol_native_harness_v5"
    result = CapabilityCompleteFigureHarness(
        input_payload=payload,
        sketch=args.sketch.resolve() if args.sketch else None,
        references=[path.resolve() for path in args.reference],
        run_dir=output,
        max_turns=args.max_turns,
        resume=args.resume,
    ).run()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
