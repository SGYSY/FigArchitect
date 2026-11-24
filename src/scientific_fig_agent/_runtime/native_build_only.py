"""Isolated capability ablation: native geometry, no plotting/image backends.

This does not disable Python as an implementation language. It removes the
dedicated data-plotting operators and bitmap/material-generation capability;
normal layout, validation, rendering, persistent state and criticism remain.
No frozen module globals or source files are patched.
"""
from __future__ import annotations

from copy import deepcopy
import json
from types import CodeType, FunctionType

VARIANT = "native_build_only"
BLOCKED_TOOLS = frozenset({"plot_chart", "generate_icon", "generate_or_reuse_icon",
    "search_assets", "extract_source_crop", "extract_source_crops", "repair_visual_assets",
    "prepare_visual_assets", "resolve_visual_slots"})
BLOCKED_OPERATORS = frozenset({"image", "bar_chart", "line_chart", "scatter_plot", "scatter_chart"})
GUIDANCE = (
    "NATIVE CONSTRUCTION CAPABILITY ABLATION. The original scientific prompt and its required content are unchanged. "
    "Use native editable text, rectangles, ellipses, polygons, connector polylines and compound geometry for every visual. "
    "Dedicated Python data plotting (plot_chart and bar_chart/line_chart composition operators), local image generation, "
    "raster assets, source crops and image-asset retrieval are unavailable. This removes dedicated data-plotting and "
    "bitmap-material capabilities, not the host implementation language: ordinary layout, rendering and checks still run. "
    "Keep the same hierarchical regions/components, persistent state, independent critic, internal candidate selection, "
    "one ordinary repair plus one evidence-gated repair, and delivery checks. "
    "Every component uses render_strategy=native; every visual slot uses strategy=native_vector and "
    "human_authoring_route=basic_diagram_tool, reference_crop_bbox=null and asset_identity_ref=null. "
    "Keep truthful scientific categories/read units/encoding modes and feasibility: a recognizable semantic icon remains "
    "a semantic_pictogram or semantic_compound_glyph even when constructed from native shapes. Describe its native "
    "construction in decision_basis; do not relabel it as a chart or simple symbol merely to satisfy the renderer. "
    "Keep family_key, variant_key and consistent family_style_cues for repeated semantic visuals, but no shared-image "
    "identity declarations or asset_queries are needed. Draw all chart axes, tick labels, legends and data marks directly "
    "as native elements with model-authored coordinates. Preserve supplied numerical values exactly, and do not invent "
    "empirical data. Ordinary native matrices/networks and layout operators remain available. Use connector polylines "
    "for path-like strokes and polygons for filled shapes; never embed SVG/raster assets. "
    "Native slots are grounded by component_id/region_id; omit the image-only visual_slot_id field on native atoms."
)
METADATA = {"schema": "scifig-native-build-capability-ablation/v1", "variant": VARIANT,
    "removed_capabilities": ["dedicated_data_plotting", "bitmap_material_generation_and_retrieval"],
    "blocked_tools": sorted(BLOCKED_TOOLS), "blocked_composition_operators": sorted(BLOCKED_OPERATORS),
    "host_language_disabled": False, "python_layout_render_validation_preserved": True,
    "hierarchy_preserved": True, "persistent_state_preserved": True,
    "critic_preserved": True, "critic_guidance_preserved": True,
    "candidate_selection_preserved": True, "maximum_model_repairs": 2,
    "scientific_semantics_relabelled": False}


def denied(*_args, **_kwargs):
    return {"ok": False, "error_code": "native_build_capability_disabled",
        "error": "Dedicated plotting and image/material backends are unavailable; use native editable marks.",
        "dispatch_attempted": False, "mutation_attempted": False, "retryable": False}


class DisabledImageClient:
    last_image_generation = None

    def generate_image(self, *_args, **_kwargs):
        error = ValueError("native_build_only forbids image API dispatch")
        error._scifig_dispatch_attempted = False
        raise error


class EmptyImagePool:
    isolated = True
    read_only = True

    def lookup(self, *_args, **_kwargs):
        return None

    def promote(self, *_args, **_kwargs):
        return {"promoted": False, "reason": VARIANT}


def native_plan_errors(contract):
    if not isinstance(contract, dict):
        return ["native construction contract must be an object"]
    errors = []
    for i, slot in enumerate(contract.get("visual_slots", [])):
        if not isinstance(slot, dict):
            continue  # The unchanged structural validator reports it.
        if slot.get("strategy") != "native_vector":
            errors.append(f"visual_slots[{i}] native construction requires strategy=native_vector")
        if slot.get("human_authoring_route") != "basic_diagram_tool":
            errors.append(f"visual_slots[{i}] native construction requires human_authoring_route=basic_diagram_tool")
        if slot.get("reference_crop_bbox") is not None:
            errors.append(f"visual_slots[{i}] has no source crop")
        if slot.get("asset_identity_ref") is not None:
            errors.append(f"visual_slots[{i}] cannot reference a shared bitmap asset")
    for i, component in enumerate(contract.get("components", [])):
        if isinstance(component, dict) and component.get("render_strategy") != "native":
            errors.append(f"components[{i}] native construction requires render_strategy=native")
    if contract.get("visual_asset_identities"):
        errors.append("native construction has no shared bitmap visual_asset_identities")
    if contract.get("asset_queries"):
        errors.append("native construction has no image asset_queries")
    return errors


def native_scene_errors(scene):
    if not isinstance(scene, dict):
        return ["native construction scene must be an object"]
    errors = []
    for item in scene.get("elements", []):
        if isinstance(item, dict) and item.get("type") == "image":
            errors.append("native construction forbids image elements, including embedded SVG/data URLs and cached images")
    for item in scene.get("components", []):
        if isinstance(item, dict) and item.get("render_strategy") not in (None, "native"):
            errors.append("native construction forbids non-native component renderers")
    return errors


def _blocked_composition(value):
    if isinstance(value, dict):
        if value.get("kind") in BLOCKED_OPERATORS or value.get("type") == "image":
            return True
        return any(_blocked_composition(v) for v in value.values())
    return isinstance(value, list) and any(_blocked_composition(v) for v in value)


def native_schema(schema):
    value = deepcopy(schema)

    def walk(node):
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                for key, enum in (("strategy", ["native_vector"]), ("render_strategy", ["native"]),
                                  ("human_authoring_route", ["basic_diagram_tool"]),
                                  ("selected_route", ["native_dsl"])):
                    if isinstance(props.get(key), dict):
                        props[key]["enum"] = enum
                for key in ("type", "kind"):
                    prop = props.get(key)
                    if isinstance(prop, dict) and isinstance(prop.get("enum"), list):
                        prop["enum"] = [x for x in prop["enum"] if x not in BLOCKED_OPERATORS]
                for key in ("reference_crop_bbox", "asset_identity_ref"):
                    if key in props:
                        props[key] = {"type": "null", "description": "No bitmap/source asset in native construction."}
                if "visual_asset_identities" in props:
                    props["visual_asset_identities"] = {"type": "array", "maxItems": 0, "items": {"type": "object"}}
                if "asset_queries" in props:
                    props["asset_queries"] = {"type": "array", "maxItems": 0, "items": {"type": "string"}}
            if isinstance(node.get("description"), str):
                node["description"] = _adapt_text(node["description"])
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)
    walk(value)
    return value


def _adapt_text(text):
    """Change renderer instructions only; all scientific and repair text stays."""
    replacements = (
        ("using the existing native drawing tools and selectively generated local materials", "using native editable drawing tools only"),
        ("native, chart, or generated Image2 material; no source crop exists", "native_vector only; no dedicated chart or image backend exists"),
        ("saved native/chart/generated-material routes", "saved native_vector construction routes"),
        ("accepted generated-material routes", "accepted native_vector routes"),
        ("reviewed local scientific visuals", "native editable scientific visuals"),
        ("Complex curved scientific objects must use reviewed local image assets, not SVG path.",
         "Construct recognizable curved scientific objects from native connector polylines and filled polygons."),
        ("native bar/line charts, or explicit reviewed image slots", "model-authored native chart marks, or native compound glyphs"),
        ("Use an empty list only when the figure contains no meaningful local visual beyond text, native boxes, connectors, charts, matrices, or simple symbols.",
         "Use native_vector slots for meaningful semantic visuals; charts/matrices remain directly authored native marks."),
        ("Why the chosen native/chart/icon/crop mix preserves identity and editability.",
         "Why native construction preserves scientific identity and editability."),
    )
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def _clone(function, overrides=None, adapt_strings=False):
    def code_copy(code):
        consts = tuple(code_copy(x) if isinstance(x, CodeType) else
            _adapt_text(x) if adapt_strings and isinstance(x, str) else x for x in code.co_consts)
        return code.replace(co_consts=consts)
    clone = FunctionType(code_copy(function.__code__), {**function.__globals__, **(overrides or {})},
        function.__name__, function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = function.__kwdefaults__
    return clone


def build_harness(base_class, mixed_runtime):
    """Return a private Full-derived class; accepts ``harness_class('full')``."""
    mixed = mixed_runtime.load_mixed().base.mixed
    original_validator = mixed.v10.validate_visual_representation_contract

    def representation_validator(contract, *, prompt_derived_source=False):
        if not isinstance(contract, dict):
            return native_plan_errors(contract)
        errors = original_validator(contract, prompt_derived_source=prompt_derived_source)
        # These are renderer-provenance constraints which explicitly change
        # when image/plot backends are removed. IDs, category meaning, reading
        # unit, encoding, geometry, relations and native quality remain checked.
        removed_fragments = (
            "may use native_vector only when basic diagram-tool construction is straightforward",
            "icon-like visual must use image2_icon or source_crop; a recognizable semantic token may not be approximated by ad-hoc primitives",
            "icon-like visual must use human_authoring_route icon_asset_library",
            "icon-like category conflicts with individually editable internal parts; use matrix_or_graph, chart, or native primitives instead",
        )
        return [*native_plan_errors(contract), *[e for e in errors if not any(s in e for s in removed_fragments)]]

    def repair_guidance(contract, errors, **_kwargs):
        return {"instruction": GUIDANCE, "errors": errors, "renderer_fixed": "native_vector",
                "no_automatic_scientific_relabeling": True}

    runtime = mixed.MIXED_RUNTIME
    left = runtime.index("- Before saving that Contract,")
    right = runtime.index("- The runtime permits one ordinary model-authored repair")
    runtime = runtime[:left] + "- " + GUIDANCE + "\n" + runtime[right:]
    core = mixed.MIXED_CORE.replace("Raster assets\n  are only local icons, apparatus, organisms, scene fragments or explicitly uploaded photos.",
        "All scientific visuals use native editable marks; raster assets and dedicated plotting are disabled.")
    core = _adapt_text(core) + "\n" + GUIDANCE

    # Preserve independent critic, score, scope, hash-binding and selection.
    # Its route audit must not require an unavailable image/plot capability;
    # recognizable semantics and numerical fidelity are still quality criteria.
    critic = mixed.MIXED_CRITIC
    start = critic.index("Audit each slot's human_authoring_route")
    end = critic.index("Classify the root cause.")
    critic = critic[:start] + (
        "This condition has native construction only: do not reject the native_vector route merely because an image or "
        "plotting backend would normally be preferable. Require recognizable semantic identity, coherent silhouettes, "
        "family consistency, truthful numbers, readable axes/labels and exact scientific topology in the actual render. "
        "Crude or misleading native marks remain visual defects under the same acceptance standard. Compare the saved "
        "visual-slot category, concept and encoding with the rendered native parts. Return visual_slot_reviews=[] because "
        "no generated bitmap candidates exist.\n\n") + critic[end:]

    context_function = base_class._evolution_request_context
    old_stage_guidance = context_function.__globals__["native_stage_guidance"]

    def stage_guidance(*args, **kwargs):
        result = deepcopy(old_stage_guidance(*args, **kwargs))
        result["text"] = result.get("text", "").replace(
            "Choose representations by visual function: readable data/topology/text remain native; complex semantic tokens use reviewed icon assets. Reuse exact approved family variants before generating missing ones.",
            "Construct every visual with native editable marks; preserve semantic categories and exact data without plotting/image backends.").replace(
            "Then handle complex semantic icons via exact approved variant lookup and generate only missing variants.",
            "Then author recognizable native compound glyphs; image lookup and generation are unavailable.")
        return result

    request = base_class._request
    request_overrides = {}
    for key in ("native_only_request", "prompt_first_request"):
        if key in request.__globals__:
            request_overrides[key] = _clone(request.__globals__[key], {"V3_CORE_SYSTEM": core})

    class NativeBuildOnlyHarness(base_class):
        MIXED_EXPERIMENT_VARIANT = VARIANT
        NATIVE_BUILD_METADATA = METADATA
        ROUTES = {"native_dsl"}

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            if self.MAX_MODEL_REPAIRS != 2:
                raise ValueError("native_build_only requires the unchanged Full two-repair policy")
            backend = self.backend
            save, validate = backend._save_contract, backend._validate_scene

            def save_contract(args):
                errors = native_plan_errors(args.get("contract"))
                return {**denied(), "errors": errors} if errors else save(args)

            def validate_scene(scene):
                return [*validate(scene), *native_scene_errors(scene)]

            backend._save_contract = save_contract
            backend._validate_scene = validate_scene
            backend._generate_icon = denied
            backend._search_assets = denied
            backend.image_client = DisabledImageClient()
            backend.state.asset_roots = []
            self.icon_pool = EmptyImagePool()
            for state, validator in ((backend.state.contract, native_plan_errors), (backend.state.scene, native_scene_errors)):
                if state and validator(state):
                    raise ValueError("native_build_only cannot resume mixed material state")
            # These files belong to this new run, not frozen historical runs.
            # Publish the effective route instead of leaving inherited Full
            # material metadata to imply that a bitmap backend was active.
            for name in ("mixed_condition.json", "tool_routing.json"):
                path = self.run_dir / name
                inherited = json.loads(path.read_text()) if path.is_file() else {}
                effective = {**inherited, "variant": VARIANT, "image_generation": False,
                    "image_model": None, "image_backend": None, "maximum_local_image_assets": 0,
                    "chart_renderer": "model_authored_native_marks_no_dedicated_plotting_backend",
                    "icons": "native_editable_compound_geometry", "routing_guidance": GUIDANCE,
                    "inherited_mixed_configuration": inherited, "effective_capability_ablation": METADATA}
                path.write_text(json.dumps(effective, ensure_ascii=False, indent=2) + "\n")
            routing = json.loads(self.routing_path.read_text())
            routing["source_first"].update(image_materials=False, image_assets=False,
                dedicated_plotting=False, automatic_asset_preparation=False,
                automatic_scene_draft_mechanism=True, native_build_only=True)
            self.routing_path.write_text(json.dumps(routing, ensure_ascii=False, indent=2) + "\n")
            for name in ("native_build_only.json", "tool_routing_native_build_only.json"):
                (self.run_dir / name).write_text(json.dumps({**METADATA, "guidance": GUIDANCE}, ensure_ascii=False, indent=2) + "\n")

        def _tool_defs(self):
            definitions = super()._tool_defs()
            return {name: mixed.v3.ToolDef(tool.name,
                (GUIDANCE if name == "save_contract" else _adapt_text(tool.description)),
                native_schema(tool.schema), tool.handler, tool.read_only)
                for name, tool in definitions.items() if name not in BLOCKED_TOOLS}

        def _available_names(self):
            return [name for name in super()._available_names() if name not in BLOCKED_TOOLS]

        def _initial_user_message(self):
            message = initial_message(self)
            message["content"].append({"type": "text", "text": GUIDANCE})
            return message

        def _stage_prompt(self):
            return stage_prompt(self) + "\n\n" + GUIDANCE

        def _prepare_visual_assets_automatically(self):
            contract = self.backend.state.contract
            if contract and representation_validator(contract):
                raise ValueError("Accepted native construction contract became invalid")
            return False, None

        def _resolve_visual_slot(self, slot):
            if slot.get("strategy") != "native_vector":
                return denied()
            return {"ok": True, "route": "native_vector", "next_action": "Author native editable elements"}

        def _compile_composition(self, args):
            if _blocked_composition(args.get("composition")):
                return denied()
            result = super()._compile_composition(args)
            if native_scene_errors({"elements": result.get("elements", [])}):
                return denied()
            return result

        def _resolve_capability(self, args):
            if args.get("selected_route") != "native_dsl":
                return denied()
            return super()._resolve_capability(args)

        def _write_memory(self):
            memory = super()._write_memory()
            memory["rules_to_preserve"] = [
                "all scientific visuals use native editable geometry; dedicated plot/image backends are disabled"
                if rule == "only local scientific visuals use raster assets" else rule
                for rule in memory.get("rules_to_preserve", [])]
            memory["native_build_capabilities"] = METADATA
            self.memory_path.write_text(json.dumps(memory, ensure_ascii=False, indent=2) + "\n")
            return memory

        _plot_chart = denied
        _generate_or_reuse_icon = denied
        _generate_or_reuse_icon_legacy = denied
        _extract_source_crop = denied
        _extract_source_crops = denied
        _repair_visual_assets = denied
        _resolve_visual_slots = denied
        _resolve_pending_visual_slots = denied
        _icon_audit_sheet = lambda self: None
        _update_icon_pool_from_critic = lambda self, report: []

    initial_message = _clone(mixed.PromptFirstMixedHarness._initial_user_message, adapt_strings=True)
    stage_prompt = _clone(mixed.PromptFirstMixedHarness._stage_prompt,
        {"SOURCE_FIRST_RUNTIME_GUIDANCE": runtime}, adapt_strings=True)
    NativeBuildOnlyHarness._request = _clone(request, request_overrides)
    NativeBuildOnlyHarness._evolution_request_context = _clone(context_function,
        {"native_stage_guidance": stage_guidance})
    NativeBuildOnlyHarness._source_critic = _clone(base_class._source_critic,
        {"SOURCE_FIRST_CRITIC_SYSTEM": critic})
    for name in ("_validate_initial_contract", "_replace_region_assembly"):
        setattr(NativeBuildOnlyHarness, name, _clone(getattr(base_class, name), {
            "validate_visual_representation_contract": representation_validator,
            "visual_representation_repair_guidance": repair_guidance}))
    return NativeBuildOnlyHarness
