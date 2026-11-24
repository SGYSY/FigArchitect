"""Isolated prompt-first, native-only V10 pilot. No production file is patched.

This is deliberately a different arm from optional-image prompt-first assembly:
there is no initial sketch, generated material, source crop, or asset-pool reuse.
Qwen receives the original text and uses the unchanged hierarchical contract,
native drawing, rendering, diagnostics, bounded repair, and export machinery.
Source-guarded function copies retain the current V10 tool protocol and durable
candidate binding; only authority and native-only compatibility are adapted.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
from types import MethodType
from typing import Any
from unittest.mock import patch

from scientific_fig_agent.automation import sol_figure_agent_v10 as v10
from scientific_fig_agent.automation import sol_figure_agent_v3 as v3

MODE = "native_only_prompt_first_n1"
SOURCE_HASHES = {
    "v10_file": "b9670a9a8e0179e11d3146a2f192b78fda1e39ec6a9a12ffec1c4b429242b634",
    "v3_file": "2080998e720350962de22654ffd5dbfa92c74379267477d193d719005dbd6036",
    "v10_main": "a5b6b78cdefab744f43b57bc2026878321e3013cf6c2f7204aa1db0b407497f1",
    "v10_stage": "b458cd67e281f3a0531b4b3352927d3bc723d3cd3343a10ff40771f6fb99683a",
    "v10_critic": "38cb4e8e8f882b444286158bcc1499a6e62e7e2a5d2c846aba39246477e9788a",
    "v3_request": "ee44f8cdffa3ffd7f3a5c25a25e377ace17937bda3623dbdf59396488845540c",
    "v6_request": "77da5e12939561e1ea08679adc3a909631f51071948743ef979c8991e25f477f",
}
BLOCKED_TOOLS = frozenset({"generate_icon", "search_assets", "extract_source_crop",
    "extract_source_crops", "repair_visual_assets", "resolve_visual_slots",
    "request_capability", "resolve_capability"})
NATIVE_GUIDANCE = (
    "PROMPT-FIRST NATIVE-ONLY ASSEMBLY. The original scientific prompt is authoritative for content and "
    "requirements; there is no source image or initial raster sketch. Choose the composition yourself. "
    "Keep the hierarchical Assembly Contract and its 2-7 regions with 1-6 components each. "
    "Every visual slot uses native_vector and every component uses render_strategy=native. "
    "Construct scientific diagrams, compound pictograms and charts from editable native scene elements. "
    "No image generation, retrieved assets, source crops, raster elements or whole-figure bitmap shortcuts "
    "are available. Keep category, read_unit, encoding_mode, human_authoring_route and primitive_feasibility "
    "truthful descriptions rather than relabeling a difficult visual to pass validation. The native-only "
    "renderer restriction is explicit; the ordinary requirement that a difficult pictogram use an image "
    "does not apply. Preserve scientific identity, relations and legibility. Actual rendering, geometry "
    "diagnostics, current-candidate review and bounded repair remain required."
)


class VariantCompatibilityError(ValueError):
    _scifig_dispatch_attempted = False


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_sources() -> None:
    for name, module in (("v10_file", v10), ("v3_file", v3)):
        if _sha(Path(module.__file__).read_bytes()) != SOURCE_HASHES[name]:
            raise VariantCompatibilityError("Frozen pilot source drift: " + name)


def _source(function, key: str | None = None) -> str:
    value = inspect.getsource(function)
    if key and _sha(value.encode()) != SOURCE_HASHES[key]:
        raise VariantCompatibilityError("Frozen pilot function drift: " + key)
    return textwrap.dedent(value)


def _once(value: str, old: str, new: str) -> str:
    if value.count(old) != 1:
        raise VariantCompatibilityError("Expected one isolated adaptation: " + old[:90])
    return value.replace(old, new)


def _compile(function, source: str, overrides: dict[str, Any] | None = None):
    namespace = {**function.__globals__, **(overrides or {})}
    exec(compile(source, str(Path(__file__).resolve()) + ":" + function.__name__, "exec"), namespace)
    return namespace[function.__name__]


def native_plan_errors(contract: Any) -> list[str]:
    if not isinstance(contract, dict):
        return ["native-only contract must be an object"]
    errors = []
    for slot in contract.get("visual_slots", []):
        if not isinstance(slot, dict) or slot.get("strategy") != "native_vector":
            errors.append("native-only requires every visual slot to use native_vector")
        elif slot.get("reference_crop_bbox") is not None:
            errors.append("native-only has no source; reference_crop_bbox must be null")
    for component in contract.get("components", []):
        if not isinstance(component, dict) or component.get("render_strategy") != "native":
            errors.append("native-only requires every component to use render_strategy=native")
    return errors


def native_scene_errors(scene: Any) -> list[str]:
    if not isinstance(scene, dict):
        return ["native-only SceneSpec must be an object"]
    errors = []
    for item in scene.get("elements", []):
        if isinstance(item, dict) and item.get("type") == "image":
            errors.append("native-only forbids image elements, including inline or cached raster assets")
    for item in scene.get("components", []):
        if isinstance(item, dict) and item.get("render_strategy") not in (None, "native"):
            errors.append("native-only forbids non-native scene component renderers")
    return errors


def native_representation_validator(contract, *, prompt_derived_source=False):
    original = v10.validate_visual_representation_contract(contract,
        prompt_derived_source=prompt_derived_source)
    # These are the two renderer-policy checks in the existing native-only
    # ablation. All structural, category, truthful-provenance and geometry
    # checks stay active; native sketches are not silently recategorized.
    excluded = (
        "may use native_vector only when basic diagram-tool construction is straightforward",
        "icon-like visual must use image2_icon or source_crop; a recognizable semantic token may not be approximated by ad-hoc primitives",
    )
    return native_plan_errors(contract) + [error for error in original
        if not any(error.endswith(text) for text in excluded)]


def native_repair_guidance(contract, errors, **kwargs):
    return {"instruction": NATIVE_GUIDANCE, "errors": errors,
            "renderer_fixed": "native_vector", "no_automatic_scientific_relabeling": True}


def native_stage_guidance(*args, **kwargs):
    from scientific_fig_agent.automation.evolution_runtime import stage_guidance
    context = deepcopy(stage_guidance(*args, **kwargs))
    for old, new in (
        ("Decompose by source-grounded region, then module, then editable element; retain the source hierarchy.",
         "Decompose by prompt-grounded narrative region, then module, then editable element; choose a hierarchy that preserves the prompt's scientific relations."),
        ("Choose representations by visual function: readable data/topology/text remain native; complex semantic tokens use reviewed icon assets. Reuse exact approved family variants before generating missing ones.",
         "This explicit native-only arm uses editable native text, vectors, compound glyphs and charts for every scientific visual; image assets and asset retrieval are disabled."),
        ("Then handle complex semantic icons via exact approved variant lookup and generate only missing variants.",
         "Then construct complex semantic glyphs with editable native elements; asset lookup and image generation are disabled."),
        ("Full source/history remain authoritative;", "The full original prompt/history remain authoritative;"),
        ("both the source contract and the current rendered candidate", "both the saved prompt-grounded contract and the current rendered candidate"),
    ):
        context["text"] = context.get("text", "").replace(old, new)
    return context


def _disabled(*args, **kwargs):
    return {"ok": False, "error_code": "prompt_first_native_only_image_route_disabled",
            "error": "This arm has no image generation, source crop or asset reuse route.",
            "dispatch_attempted": False, "mutation_attempted": False, "retryable": False}


class _DisabledImageClient:
    last_image_generation = None

    def generate_image(self, *args, **kwargs):
        raise VariantCompatibilityError("Image API dispatch is forbidden in the explicitly native-only arm")


class _EmptyNativePool:
    """No disk read, lookup, promotion or shared memory for this arm."""
    isolated = True
    read_only = True

    def __init__(self, *args, **kwargs):
        pass

    def lookup(self, *args, **kwargs):
        return None

    def promote(self, *args, **kwargs):
        return {"promoted": False, "reason": MODE}


def _native_schema(schema):
    value = deepcopy(schema)
    def walk(node):
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                if isinstance(props.get("strategy"), dict):
                    props["strategy"]["enum"] = ["native_vector"]
                if isinstance(props.get("render_strategy"), dict):
                    props["render_strategy"]["enum"] = ["native"]
                if "reference_crop_bbox" in props:
                    props["reference_crop_bbox"] = {"type": "null", "description": "No source image exists."}
                for name in ("type", "kind"):
                    if isinstance(props.get(name), dict) and isinstance(props[name].get("enum"), list):
                        props[name]["enum"] = [item for item in props[name]["enum"] if item != "image"]
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)
    walk(value)
    return value


def prompt_native_payload(payload):
    if str(payload.get("input_mode") or "prompt") != "prompt":
        raise VariantCompatibilityError("This pilot arm accepts original prompt inputs only")
    for name in ("source_image", "sketch", "reference_image", "reference_images", "_sketch_svg_handoff"):
        if payload.get(name):
            raise VariantCompatibilityError("No source/reference imagery may enter native-only pilot: " + name)
    prompt = str(payload.get("prompt") or payload.get("figure_description") or "").strip()
    if not prompt:
        raise VariantCompatibilityError("A nonempty original scientific prompt is required")
    result = deepcopy(payload)
    result.update(input_mode="prompt", source_authority_mode=MODE,
        source_first_provenance={"input_mode": "prompt", "title": payload.get("title"),
            "prompt": prompt, "required_regions": deepcopy(payload.get("required_regions") or [])})
    return result


def prepare_run(payload, args, output: Path):
    if not getattr(args, "native_only_confirmed", False):
        raise VariantCompatibilityError("This explicitly image-free arm requires --native-only-confirmed; mixed and raster-first arms remain separate")
    if args.sketch or args.reference or args.prompt_semantic_authority:
        raise VariantCompatibilityError("Native-only pilot does not accept sketch/reference/semantic-ablation flags")
    value = prompt_native_payload(payload)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    receipt = {"schema": "scifig-prompt-native-pilot/v1", "mode": MODE,
        "input_sha256": _sha(canonical), "production_files_modified": False,
        "source_hashes": SOURCE_HASHES, "initial_sketch": False, "image_generation": False,
        "asset_pool_access": False, "source_crops": False, "original_prompt_authority": True,
        "authorization_scope": "explicitly_requested_completely_no_image_API_test",
        "preserved": ["hierarchical_contract", "native_drawing_tools", "geometry_diagnostics",
            "candidate_hash_binding", "bounded_local_repair", "SVG_and_PPT_export"],
        "comparison_limitation": "Both initial sketch and image materials are disabled; this is not the optional-image prompt-first arm."}
    path = output / "prompt_native_mode.json"
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise VariantCompatibilityError("Cannot resume a different pilot mode/input/source revision")
    else:
        if args.resume or any(output.iterdir()):
            raise VariantCompatibilityError("Native-only arm requires a clean run directory or matching mode receipt")
        path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    for name in ("source_sketch.png", "sketch_preflight", "icon_candidates_v10.json", "source_crops_v6.json"):
        if (output / name).exists():
            raise VariantCompatibilityError("Native-only run contains forbidden source/asset state: " + name)
    return value


_runtime = v10.SOURCE_FIRST_RUNTIME_GUIDANCE
_runtime = _once(_runtime, "SOURCE-FIRST BOUNDED ASSEMBLY", "PROMPT-FIRST NATIVE-ONLY BOUNDED ASSEMBLY")
_runtime = _once(_runtime,
    "- The attached source image is the sole visual authority. Reconstruct it; do not redesign it from the original prompt.",
    "- The original scientific prompt is authoritative. Plan the native figure directly; there is no source image.")
_left, _right = "- Before saving that Contract,", "- The runtime permits one ordinary model-authored repair"
if _runtime.count(_left) != 1 or _runtime.count(_right) != 1:
    raise VariantCompatibilityError("Native runtime routing boundaries changed")
NATIVE_RUNTIME = (_runtime[:_runtime.index(_left)] + "- " + NATIVE_GUIDANCE + "\n"
    + _runtime[_runtime.index(_right):])

_critic = v10.SOURCE_FIRST_CRITIC_SYSTEM
_critic = _critic[:_critic.index("Audit each slot's human_authoring_route")] + _critic[
    _critic.index("Classify the root cause."):]
_first = _critic.index("Check, in this order:")
_critic = ("You are the single independent acceptance-and-repair critic for an editable scientific figure. "
    "The original scientific prompt is authoritative for entities, relations, terminology, accuracy and completeness. "
    "There is no source image; judge whether the candidate's self-chosen layout clearly expresses those obligations. "
    "Do not require a particular reference layout. Do not reward extra decoration.\n\n" + _critic[_first:])
_critic = _once(_critic, "and (7) source style fidelity.", "and (7) coherent scientific-figure styling.")
NATIVE_CRITIC = _critic + "\n" + NATIVE_GUIDANCE + "\nReturn visual_slot_reviews=[] because no generated assets exist."
NATIVE_CRITIC += ("\nThe legacy key source_fidelity_notes records fidelity to the original scientific prompt; "
                 "there is no visual-source image in this arm.\n")

NATIVE_CORE = _once(v3.V3_CORE_SYSTEM,
    "- Treat the source sketch/reference as authoritative for geometry, hierarchy and topology, but never embed it as a\n"
    "  whole-image shortcut. Reconstruct the figure from editable native parts and reviewed local scientific visuals.",
    "- Treat the original scientific prompt as authoritative. Plan the composition directly and construct it from editable native parts.")
NATIVE_CORE = _once(NATIVE_CORE,
    "Raster assets\n  are only local icons, apparatus, organisms, scene fragments or explicitly uploaded photos.",
    "This explicit native-only arm draws all local scientific visuals with native editable elements; raster assets are disabled.")


class PromptNativeOnlyHarness(v10.SourceFirstBoundedFigureHarness):
    def __init__(self, **kwargs):
        if kwargs.get("sketch") or kwargs.get("references"):
            raise VariantCompatibilityError("Native-only constructor cannot receive imagery")
        if kwargs["input_payload"].get("source_authority_mode") != MODE:
            raise VariantCompatibilityError("Explicit prompt-native input authority is required")
        # The parent normally constructs a shared icon pool. This isolated
        # constructor substitute has no filesystem or shared-memory access.
        with patch.object(v10, "AcademicIconPool", _EmptyNativePool):
            super().__init__(**kwargs)
        backend = self.backend
        original_save, original_validate = backend._save_contract, backend._validate_scene
        def save_native(_backend, args):
            errors = native_plan_errors(args.get("contract"))
            return {"ok": False, "error": "native-only renderer required", "errors": errors} if errors else original_save(args)
        def validate_native(_backend, scene):
            return [*original_validate(scene), *native_scene_errors(scene)]
        backend._save_contract = MethodType(save_native, backend)
        backend._validate_scene = MethodType(validate_native, backend)
        backend._generate_icon = _disabled
        backend._search_assets = _disabled
        backend.image_client = _DisabledImageClient()
        backend.state.asset_roots = []
        for content, validator in ((backend.state.contract, native_plan_errors), (backend.state.scene, native_scene_errors)):
            if content and validator(content):
                raise VariantCompatibilityError("Native-only resume contains incompatible prior state")
        manifest = json.loads(self.routing_path.read_text())
        manifest["source_first"].update(authoritative_source=None,
            prompt_after_source_selection="original_prompt_is_authority", merged_source_critic=False,
            merged_prompt_native_critic=True, initial_sketch=False, image_assets=False)
        self.routing_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    def _semantic_authority(self):
        return str((self.input_payload.get("source_first_provenance") or {}).get("prompt") or "").strip()

    def _source_coordinate_context(self):
        return {"source_dimensions": None, "source_crop_available": False,
                "scene_coordinates": "Use the explicitly declared native scene canvas."}

    def _initial_user_message(self):
        return {"role": "user", "content": [{"type": "text", "text":
            "Create the requested editable scientific figure directly from the original text. "
            "First emit one hierarchical Assembly Contract, then assemble the complete native SceneSpec. "
            "The Contract must include an explicit visual_slots ledger before any atom is drawn. "
            "Do not add an internal title unless the original prompt requires one.\n" + NATIVE_GUIDANCE
            + "\n\nORIGINAL SCIENTIFIC PROMPT:\n" + self._semantic_authority()
            + "\nREQUIRED REGIONS:\n" + json.dumps(self.input_payload.get("required_regions") or [], ensure_ascii=False)}]}

    def _tool_defs(self):
        definitions = super()._tool_defs()
        return {name: v3.ToolDef(tool.name,
            NATIVE_GUIDANCE if name == "save_contract" else tool.description,
            _native_schema(tool.schema), tool.handler, tool.read_only)
            for name, tool in definitions.items() if name not in BLOCKED_TOOLS}

    def _prepare_visual_assets_automatically(self):
        contract = self.backend.state.contract
        if contract and native_representation_validator(contract, prompt_derived_source=True):
            raise VariantCompatibilityError("Accepted native contract became incompatible")
        return False, None

    def _compile_composition(self, args):
        def has_image(value):
            if isinstance(value, dict):
                return value.get("kind") == "image" or value.get("type") == "image" or any(has_image(v) for v in value.values())
            return any(has_image(v) for v in value) if isinstance(value, list) else False
        if has_image(args.get("composition")):
            return _disabled()
        result = super()._compile_composition(args)
        return _disabled() if native_scene_errors({"elements": result.get("elements", [])}) else result

    _generate_or_reuse_icon = _disabled
    _generate_or_reuse_icon_legacy = _disabled
    _extract_source_crop = _disabled
    _extract_source_crops = _disabled
    _repair_visual_assets = _disabled
    _resolve_visual_slot = _disabled
    _resolve_visual_slots = _disabled
    _resolve_pending_visual_slots = _disabled
    _resolve_capability = _disabled
    _icon_audit_sheet = lambda self: None
    _update_icon_pool_from_critic = lambda self, report: []

    def _write_memory(self):
        memory = super()._write_memory()
        changes = {
            "source sketch geometry/topology is authoritative": "the original scientific prompt is authoritative for scientific content and requirements",
            "only local scientific visuals use raster assets": "all scientific visuals use native editable elements; raster/image APIs are disabled",
        }
        memory["rules_to_preserve"] = [changes.get(rule, rule) for rule in memory.get("rules_to_preserve", [])]
        memory["evidence_priority"] = ["original scientific prompt" if item == "current source sketch" else item
            for item in memory.get("evidence_priority", [])]
        self.memory_path.write_text(json.dumps(memory, ensure_ascii=False, indent=2) + "\n")
        return memory

    def _refresh_constraint_ledger(self):
        ledger = super()._refresh_constraint_ledger()
        for constraint in ledger.get("constraints", []):
            if constraint.get("provenance") == "user_prompt_and_source_sketch":
                constraint["provenance"] = "original_user_prompt"
        self._save_constraint_ledger(ledger)
        return ledger


def _adapt_methods():
    cls = v10.SourceFirstBoundedFigureHarness
    stage = _source(cls._stage_prompt, "v10_stage")
    start, end = '    if phase == "assets_and_build":\n', '    if phase == "contract" and getattr(self, "_contract_edit_mode", "replace_only") == "draft_patch_v1":'
    if stage.count(start) != 1 or stage.count(end) != 1:
        raise VariantCompatibilityError("Native work-order boundaries changed")
    stage = stage[:stage.index(start)] + '''    if phase == "assets_and_build":
        directions += (" Read the accepted Contract as needed without rereading unchanged pages. "
            "Author all native text, scientific vectors, charts and connectors in write_scene. "
            "Raster placeholders and asset tools are unavailable. A rejected scene is durable: "
            "inspect_scene_draft and patch_scene_draft preserve unmentioned content. Every mutation "
            "still requires a new render and current-pixel critic. Native slots are grounded by their "
            "component and region; omit image-only binding fields on native atoms.")
''' + stage[stage.index(end):]
    stage = _once(stage, "The source locks visual structure/style; the original prompt supplies semantic completeness only.",
        "The original prompt supplies scientific content and requirements; native layout is planned directly.")
    stage = _once(stage, "Emit the single source-grounded hierarchical Assembly Contract now.", "Emit the single prompt-grounded hierarchical Assembly Contract now.")
    stage = _once(stage, "meaningful local visual in visual_slots before choosing native, chart, Image2 icon, or source crop.",
        "meaningful local visual in visual_slots using native_vector; keep its scientific category truthful.")
    stage = _once(stage, "Use the saved Contract and source to build the complete editable SceneSpec.",
        "Use the saved Contract and original prompt to build the complete native editable SceneSpec.")
    stage = _once(stage, "Follow the saved source_crop routes; ", "Follow the saved native routes; ")
    stage = _once(stage, "changing the crop contract requires critic-directed region repair after a scene exists.",
        "contract changes require critic-directed region repair after a scene exists.")
    stage = _once(stage, "The runtime runs the merged source-conditioned critic automatically.",
        "The runtime runs the merged prompt-conditioned native critic automatically.")
    PromptNativeOnlyHarness._stage_prompt = _compile(cls._stage_prompt, stage,
        {"SOURCE_FIRST_RUNTIME_GUIDANCE": NATIVE_RUNTIME})
    critic = _source(cls._source_critic, "v10_critic")
    for old, new in (
        ("check scientific identity, appearance and each original placement concept/crop against the source", "check scientific identity, appearance and each placement concept against the original prompt"),
        ("The source image is authoritative for geometry, topology, and style.", "The original prompt is authoritative; assess native scientific expression without a source image."),
        ("PROMPT-DERIVED SEMANTIC AUTHORITY (content accuracy/completeness only; never redesign geometry):", "ORIGINAL SCIENTIFIC PROMPT (content and requirements authority):"),
        ("while preserving source topology.", "while preserving the prompt-grounded scientific topology."),
        ("v10.source_first_critic_r", "v10.prompt_native_critic_r"),
    ):
        critic = _once(critic, old, new)
    # Preserve the review_mode protocol consumed by the unchanged evidence-
    # gated second-repair policy; record actual authority as a separate field.
    critic = _once(critic, '    report["critic_pass"] = self.critic_passes + 1',
        '    report["authority_mode"] = "native_only_prompt_first_n1"\n    report["critic_pass"] = self.critic_passes + 1')
    PromptNativeOnlyHarness._source_critic = _compile(cls._source_critic, critic,
        {"SOURCE_FIRST_CRITIC_SYSTEM": NATIVE_CRITIC})
    for name in ("_validate_initial_contract", "_replace_region_assembly"):
        method = getattr(cls, name)
        setattr(PromptNativeOnlyHarness, name, _compile(method, _source(method), {
            "validate_visual_representation_contract": native_representation_validator,
            "visual_representation_repair_guidance": native_repair_guidance}))
    native_request = _compile(v3.NativeSolFigureHarness._request,
        _source(v3.NativeSolFigureHarness._request, "v3_request"), {"V3_CORE_SYSTEM": NATIVE_CORE})
    route_request = cls._request
    route_source = _once(_source(route_request, "v6_request"), "return super()._request(tools)",
        "return native_only_request(self, tools)")
    PromptNativeOnlyHarness._request = _compile(route_request, route_source,
        {"native_only_request": native_request})
    context_method = v3.NativeSolFigureHarness._evolution_request_context
    context_source = _once(_source(context_method),
        "from scientific_fig_agent.automation.evolution_runtime import active_policy, stage_guidance",
        "from scientific_fig_agent.automation.evolution_runtime import active_policy\n    stage_guidance = native_stage_guidance")
    context_source = _once(context_source, '        "guidance_text": context["text"],',
        '        "guidance_text": context["text"], "guidance_authority_mode": "native_only_prompt_first_n1",')
    PromptNativeOnlyHarness._evolution_request_context = _compile(context_method, context_source,
        {"native_stage_guidance": native_stage_guidance})


def _make_main():
    source = _source(v10.main, "v10_main")
    source = _once(source, "Run the source-first bounded scientific-figure harness V10",
        "Run explicitly authorized prompt-first NATIVE-ONLY V10: no sketch, image API or raster assets")
    source = _once(source, '    args = parser.parse_args()',
        '    parser.add_argument("--native-only-confirmed", action="store_true", help="Explicitly run the completely image-free native arm")\n    args = parser.parse_args()')
    source = _once(source, 'parser.add_argument("--sketch", type=Path)',
        'parser.add_argument("--sketch", type=Path, help=argparse.SUPPRESS)')
    source = _once(source, 'parser.add_argument("--reference", action="append", default=[], type=Path)',
        'parser.add_argument("--reference", action="append", default=[], type=Path, help=argparse.SUPPRESS)')
    help_start = '        help=(\n            "Ablation only: reintroduce the original prompt as downstream semantic authority. "\n'
    help_end = '            "The product default treats an accepted prompt-derived sketch exactly like I2SVG."\n        ),'
    source = _once(source, help_start + help_end, '        help=argparse.SUPPRESS,')
    source = _once(source, '    resume_guard = claim_resume(output, resume=args.resume, max_resumes=args.max_resumes)',
        '    prepare_run(original_payload, args, output)\n    resume_guard = claim_resume(output, resume=args.resume, max_resumes=args.max_resumes)')
    start = '    source = args.sketch.resolve() if args.sketch else None\n'
    end = '    (output / "source_normalized_input_v10.json").write_text('
    if source.count(start) != 1 or source.count(end) != 1:
        raise VariantCompatibilityError("Native main/preflight boundaries changed")
    source = source[:source.index(start)] + ('    source = None\n'
        '    source_recovery = None\n    payload = prompt_native_payload(original_payload)\n') + source[source.index(end):]
    return _compile(v10.main, source, {"SourceFirstBoundedFigureHarness": PromptNativeOnlyHarness,
        "prepare_run": prepare_run, "prompt_native_payload": prompt_native_payload})


verify_sources()
_adapt_methods()


def main():
    verify_sources()
    _make_main()()


if __name__ == "__main__":
    main()
