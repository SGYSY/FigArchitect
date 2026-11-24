"""Isolated V10 prompt-first MIXED arm: no initial sketch, materials retained.

Only source-image dependence is removed. Hierarchical assembly, native draft
before asset dispatch, selective generated material, image binding, asset QA,
bounded local repair, candidate checks and editable export use current V10.
This module never changes a production file or the production module globals.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
from typing import Any

from scientific_fig_agent.automation import sol_figure_agent_v10 as v10
from scientific_fig_agent.automation import sol_figure_agent_v3 as v3

MODE = "prompt_first_mixed_n1"
SOURCE_HASHES = {
    "v10_file": "b9670a9a8e0179e11d3146a2f192b78fda1e39ec6a9a12ffec1c4b429242b634",
    "v3_file": "2080998e720350962de22654ffd5dbfa92c74379267477d193d719005dbd6036",
    "v10_main": "a5b6b78cdefab744f43b57bc2026878321e3013cf6c2f7204aa1db0b407497f1",
    "v10_stage": "b458cd67e281f3a0531b4b3352927d3bc723d3cd3343a10ff40771f6fb99683a",
    "v10_critic": "38cb4e8e8f882b444286158bcc1499a6e62e7e2a5d2c846aba39246477e9788a",
    "v3_request": "ee44f8cdffa3ffd7f3a5c25a25e377ace17937bda3623dbdf59396488845540c",
    "v6_request": "77da5e12939561e1ea08679adc3a909631f51071948743ef979c8991e25f477f",
}


class VariantCompatibilityError(ValueError):
    _scifig_dispatch_attempted = False


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_sources():
    for name, module in (("v10_file", v10), ("v3_file", v3)):
        if _sha(Path(module.__file__).read_bytes()) != SOURCE_HASHES[name]:
            raise VariantCompatibilityError("Frozen mixed pilot source drift: " + name)


def _source(function, key: str | None = None):
    value = inspect.getsource(function)
    if key and _sha(value.encode()) != SOURCE_HASHES[key]:
        raise VariantCompatibilityError("Frozen mixed pilot function drift: " + key)
    return textwrap.dedent(value)


def _once(value: str, old: str, new: str):
    if value.count(old) != 1:
        raise VariantCompatibilityError("Expected one mixed adaptation: " + old[:90])
    return value.replace(old, new)


def _compile(function, source, overrides=None):
    namespace = {**function.__globals__, **(overrides or {})}
    exec(compile(source, str(Path(__file__).resolve()) + ":" + function.__name__, "exec"), namespace)
    return namespace[function.__name__]


def prompt_first_payload(payload):
    if str(payload.get("input_mode") or "prompt") != "prompt":
        raise VariantCompatibilityError("Prompt-first pilot accepts original prompt inputs only")
    for name in ("source_image", "sketch", "reference_image", "reference_images", "_sketch_svg_handoff"):
        if payload.get(name):
            raise VariantCompatibilityError("No initial source/reference imagery is supplied in this pilot: " + name)
    prompt = str(payload.get("prompt") or payload.get("figure_description") or "").strip()
    if not prompt:
        raise VariantCompatibilityError("A nonempty original scientific prompt is required")
    result = deepcopy(payload)
    result.update(input_mode="prompt", source_authority_mode=MODE,
        source_first_provenance={"input_mode": "prompt", "title": payload.get("title"),
            "prompt": prompt, "required_regions": deepcopy(payload.get("required_regions") or [])})
    return result


def prepare_run(payload, args, output):
    if args.sketch or args.reference or args.prompt_semantic_authority:
        raise VariantCompatibilityError("Prompt-first pilot does not accept initial sketch/reference/semantic-ablation flags")
    value = prompt_first_payload(payload)
    receipt = {"schema": "scifig-prompt-first-mixed-pilot/v1", "mode": MODE,
        "input_sha256": _sha(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()),
        "source_hashes": SOURCE_HASHES, "production_files_modified": False,
        "initial_sketch": False, "original_prompt_authority": True,
        "image_material_generation": "retained_on_demand", "source_crops": False,
        "preserved": ["hierarchical_contract", "native_drawing_tools", "visual_representation_routing",
            "native_checkpoint_before_material_dispatch", "automatic_material_preparation",
            "exact_asset_identity_reuse", "visual_slot_binding", "material_QA", "geometry_diagnostics",
            "candidate_hash_binding", "bounded_local_repair", "SVG_and_PPT_export"],
        "comparison_limitation": "Initial raster authority and its planning/review calls are removed together; original text becomes downstream authority."}
    path = output / "prompt_first_mixed_mode.json"
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise VariantCompatibilityError("Cannot resume a different pilot mode/input/source revision")
    else:
        if args.resume or any(output.iterdir()):
            raise VariantCompatibilityError("Mixed arm requires a clean directory or matching mode receipt")
        path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    for name in ("source_sketch.png", "sketch_preflight", "source_crops_v6.json"):
        if (output / name).exists():
            raise VariantCompatibilityError("Prompt-first run contains forbidden initial-source state: " + name)
    return value


def no_source_errors(contract):
    if not isinstance(contract, dict):
        return []  # Original validator reports the type error.
    errors = []
    for index, slot in enumerate(contract.get("visual_slots", [])):
        if not isinstance(slot, dict):
            continue
        if slot.get("strategy") == "source_crop":
            errors.append(f"visual_slots[{index}] source_crop is unavailable: no source image exists")
        if slot.get("reference_crop_bbox") is not None:
            errors.append(f"visual_slots[{index}] reference_crop_bbox must be null: no source image exists")
    return errors


def mixed_representation_validator(contract, *, prompt_derived_source=False):
    return [*v10.validate_visual_representation_contract(contract,
        prompt_derived_source=prompt_derived_source), *no_source_errors(contract)]


def mixed_repair_guidance(contract, errors, **kwargs):
    result = v10.visual_representation_repair_guidance(contract, errors, **kwargs)
    result["no_source_image"] = ("source_crop and reference_crop_bbox are unavailable. Preserve truthful category and "
        "meaning; use the existing generated image2_icon route for a schematic whole-token asset when appropriate, "
        "or native/chart code for explicit scientific structure. Do not invent unavailable photographic evidence.")
    return result


def prompt_first_stage_guidance(*args, **kwargs):
    from scientific_fig_agent.automation.evolution_runtime import stage_guidance
    context = deepcopy(stage_guidance(*args, **kwargs))
    for old, new in (
        ("Decompose by source-grounded region, then module, then editable element; retain the source hierarchy.",
         "Decompose by prompt-grounded narrative region, then module, then editable element; choose a hierarchy that preserves the prompt's scientific relations."),
        ("Full source/history remain authoritative;", "The full original prompt/history remain authoritative;"),
        ("both the source contract and the current rendered candidate", "both the saved prompt-grounded contract and the current rendered candidate"),
    ):
        context["text"] = context.get("text", "").replace(old, new)
    return context


MIXED_RUNTIME = _once(v10.SOURCE_FIRST_RUNTIME_GUIDANCE,
    "- The attached source image is the sole visual authority. Reconstruct it; do not redesign it from the original prompt.",
    "- The original scientific prompt is authoritative. Choose the composition directly; there is no initial raster sketch.")
MIXED_RUNTIME = _once(MIXED_RUNTIME,
    "native_vector, chart_code, image2_icon, or source_crop and record the reason.",
    "native_vector, chart_code, or image2_icon and record the reason; source_crop is unavailable without a source.")
MIXED_RUNTIME = _once(MIXED_RUNTIME,
    "For prompt-derived sketches, icon-like visuals must use a generated\n"
    "  and reviewed Image2 asset; do not crop AI-sketch pixels back into the editable delivery. Reserve source_crop for\n"
    "  user/reference-image local imagery or identity that must be copied exactly.",
    "For this prompt-first arm, icon-like visuals still use a generated and reviewed Image2 asset. "
    "There are no source pixels to crop; set reference_crop_bbox=null.")
MIXED_RUNTIME = _once(MIXED_RUNTIME,
    "- Text, charts, connectors and ordinary diagram primitives remain native and editable. Use source crops only for\n"
    "  identity-bearing photos or irreducible scientific imagery, never for labels, cards, arrows or whole panels.",
    "- Text, charts, connectors and ordinary diagram primitives remain native and editable. Generated materials are "
    "local scientific visuals, never labels, cards, arrows or whole panels. No source-crop route exists.")
MIXED_RUNTIME = _once(MIXED_RUNTIME,
    "- Treat local visual identity as an asset-routing decision. When the source contains a complex repeated object, texture,\n"
    "  photograph, scientific map, or icon that native primitives cannot reproduce faithfully, crop that local source slot\n"
    "  and keep its labels, borders, captions, and connectors native. If no usable source slot exists, generate only the\n"
    "  missing local icon with the image tool. Never substitute a generic shape for a critic-identified identity-bearing asset.",
    "- Treat local visual identity as an asset-routing decision. When a requested complex repeated object or scientific "
    "illustration cannot be represented faithfully with ordinary primitives, declare the local image2_icon asset and "
    "keep its labels, borders, captions and connectors native. Generate only the missing local material. "
    "Never substitute a generic shape for a critic-identified identity-bearing asset.")
for _old, _new in (
    ("SOURCE-FIRST BOUNDED ASSEMBLY", "PROMPT-FIRST BOUNDED MIXED ASSEMBLY"),
    ("asset library, or source media.", "asset library; no source media is supplied in this arm."),
    ("It uses image2_icon/source_crop just like an identity-bearing pose or object pictogram.",
     "It uses image2_icon just like an identity-bearing pose or object pictogram."),
    ("unless the\n  source truly reads the whole group as one inseparable token.",
     "unless the prompt-grounded scientific design calls for one inseparable semantic token."),
    ("Record a canonical\n  source slot, all member slots, scientific_identity, shared_appearance_basis and source_compatibility_basis. Preserve\n  each placement's original concept, crop, role and geometry.",
     "Record a canonical_slot_id, all member slots, scientific_identity, shared_appearance_basis and the legacy key "
     "source_compatibility_basis. In this arm that last field states compatibility of the prompt-grounded scientific "
     "identity and intended appearances across placements; no visual-source evidence exists. Preserve each placement's "
     "own prompt-grounded concept, role and chosen geometry; every reference_crop_bbox is null."),
    ("These are operator/model assertions for the source critic, not verified scientific facts or visual approval.",
     "These are operator/model assertions for the prompt-conditioned critic, not verified scientific facts or visual approval."),
):
    MIXED_RUNTIME = _once(MIXED_RUNTIME, _old, _new)

_critic = v10.SOURCE_FIRST_CRITIC_SYSTEM
_start = _critic.index("Check, in this order:")
MIXED_CRITIC = ("You are the single independent acceptance-and-repair critic for an editable scientific figure. "
    "The original scientific prompt is authoritative for entities, relations, terminology, accuracy and completeness. "
    "There is no source image: assess whether the candidate's chosen layout expresses those obligations clearly. "
    "Do not require a particular reference geometry or composition. Do not reward extra decoration.\n\n" + _critic[_start:])
MIXED_CRITIC = _once(MIXED_CRITIC, "and (7) source style fidelity.", "and (7) coherent scientific-figure styling.")
MIXED_CRITIC += ("\nThe legacy JSON key source_fidelity_notes records fidelity to the original scientific prompt "
    "in this arm. No source image exists; do not infer one.\n")
MIXED_CORE = _once(v3.V3_CORE_SYSTEM,
    "- Treat the source sketch/reference as authoritative for geometry, hierarchy and topology, but never embed it as a\n"
    "  whole-image shortcut. Reconstruct the figure from editable native parts and reviewed local scientific visuals.",
    "- Treat the original scientific prompt as authoritative. Choose the composition directly and construct the figure "
    "from editable native parts and reviewed local scientific visuals; no initial raster sketch is supplied.")


def _no_crop_schema(schema):
    result = deepcopy(schema)
    def walk(value):
        if isinstance(value, dict):
            props = value.get("properties")
            if isinstance(props, dict):
                strategy = props.get("strategy")
                if isinstance(strategy, dict) and isinstance(strategy.get("enum"), list):
                    strategy["enum"] = [name for name in strategy["enum"] if name != "source_crop"]
                if "reference_crop_bbox" in props:
                    props["reference_crop_bbox"] = {"type": "null", "description": "No initial source image exists."}
                if isinstance(props.get("source_compatibility_basis"), dict):
                    props["source_compatibility_basis"]["description"] = (
                        "Legacy schema key: explain compatibility of the prompt-grounded identity and intended appearances "
                        "across placements. There is no visual-source evidence in this arm.")
                if isinstance(props.get("visual_asset_identities"), dict):
                    props["visual_asset_identities"]["description"] = (
                        "Explicit shared-material identities grounded in the original prompt. Preserve each placement's "
                        "concept, role and chosen geometry. source_compatibility_basis records prompt-grounded compatibility; "
                        "no source image exists. These are assertions for the prompt-conditioned critic, not verified facts.")
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(result)
    return result


class PromptFirstMixedHarness(v10.SourceFirstBoundedFigureHarness):
    def __init__(self, **kwargs):
        if kwargs.get("sketch") or kwargs.get("references"):
            raise VariantCompatibilityError("No initial sketch/reference imagery is permitted in this arm")
        if kwargs["input_payload"].get("source_authority_mode") != MODE:
            raise VariantCompatibilityError("Explicit prompt-first mixed authority is required")
        super().__init__(**kwargs)
        if no_source_errors(self.backend.state.contract):
            raise VariantCompatibilityError("Resume contract contains an impossible source-image route")
        manifest = json.loads(self.routing_path.read_text())
        manifest["source_first"].update(authoritative_source=None, initial_sketch=False,
            prompt_after_source_selection="original_prompt_is_authority", merged_source_critic=False,
            merged_prompt_critic=True, image_materials="retained_on_demand")
        self.routing_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    def _semantic_authority(self):
        return str((self.input_payload.get("source_first_provenance") or {}).get("prompt") or "").strip()

    def _source_coordinate_context(self):
        return {"source_dimensions": None, "source_crop_available": False,
            "reference_crop_bbox": None, "scene_coordinates": "Use the explicitly declared scene canvas."}

    def _initial_user_message(self):
        return {"role": "user", "content": [{"type": "text", "text":
            "Create the requested editable scientific figure directly from the original text. "
            "There is no initial raster sketch. First emit one hierarchical Assembly Contract, then assemble "
            "the complete SceneSpec using the existing native drawing tools and selectively generated local materials. "
            "The Contract must include an explicit visual_slots representation ledger before any atom is drawn. "
            "Do not add an internal title unless required by the original prompt. source_crop is unavailable; "
            "reference_crop_bbox must be null.\n\nORIGINAL SCIENTIFIC PROMPT:\n" + self._semantic_authority()
            + "\nREQUIRED REGIONS:\n" + json.dumps(self.input_payload.get("required_regions") or [], ensure_ascii=False)}]}

    def _tool_defs(self):
        return {name: v3.ToolDef(tool.name, tool.description, _no_crop_schema(tool.schema), tool.handler, tool.read_only)
            for name, tool in super()._tool_defs().items()
            if name not in {"extract_source_crop", "extract_source_crops"}}

    def _extract_source_crop(self, *args, **kwargs):
        return {"ok": False, "error_code": "prompt_first_no_source_image", "dispatch_attempted": False,
                "error": "No initial source image exists. Use the accepted native/chart/generated-material route."}

    _extract_source_crops = _extract_source_crop

    def _write_memory(self):
        memory = super()._write_memory()
        memory["rules_to_preserve"] = [
            "the original scientific prompt is authoritative for scientific content and requirements"
            if rule == "source sketch geometry/topology is authoritative" else rule
            for rule in memory.get("rules_to_preserve", [])]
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
    for old, new in (
        ("The source locks visual structure/style; the original prompt supplies semantic completeness only.",
         "The original prompt supplies scientific content and requirements; choose the composition directly."),
        ("Emit the single source-grounded hierarchical Assembly Contract now.",
         "Emit the single prompt-grounded hierarchical Assembly Contract now."),
        ("meaningful local visual in visual_slots before choosing native, chart, Image2 icon, or source crop.",
         "meaningful local visual in visual_slots before choosing native, chart, or generated Image2 material; no source crop exists."),
        ("Use the saved Contract and source to build the complete editable SceneSpec.",
         "Use the saved Contract and original prompt to build the complete editable SceneSpec."),
        ("Follow the saved source_crop routes; ", "Follow the saved native/chart/generated-material routes; "),
        ("changing the crop contract requires critic-directed region repair after a scene exists.",
         "contract changes require critic-directed region repair after a scene exists."),
        ("The runtime runs the merged source-conditioned critic automatically.",
         "The runtime runs the merged prompt-conditioned critic automatically."),
        ("independent source-grounded native text", "independent prompt-grounded native text"),
        ("If the source contract has no independent native obligations", "If the accepted contract has no independent native obligations"),
        ("accepted icon/crop routes; ", "accepted generated-material routes; "),
        ("still require source-grounded authoring.", "still require prompt-grounded authoring."),
    ):
        stage = _once(stage, old, new)
    PromptFirstMixedHarness._stage_prompt = _compile(cls._stage_prompt, stage,
        {"SOURCE_FIRST_RUNTIME_GUIDANCE": MIXED_RUNTIME})
    critic = _source(cls._source_critic, "v10_critic")
    for old, new in (
        ("check scientific identity, appearance and each original placement concept/crop against the source", "check scientific identity, appearance and each placement concept against the original prompt"),
        ("The source image is authoritative for geometry, topology, and style.", "The original prompt is authoritative; assess the self-chosen layout without a reference image."),
        ("PROMPT-DERIVED SEMANTIC AUTHORITY (content accuracy/completeness only; never redesign geometry):", "ORIGINAL SCIENTIFIC PROMPT (content and requirements authority):"),
        ("while preserving source topology.", "while preserving the prompt-grounded scientific topology."),
        ("v10.source_first_critic_r", "v10.prompt_first_mixed_critic_r"),
    ):
        critic = _once(critic, old, new)
    # The legacy review_mode is consumed by the unchanged evidence-gated
    # second-repair policy. Keep that protocol tag and add authority metadata.
    critic = _once(critic, '    report["critic_pass"] = self.critic_passes + 1',
        '    report["authority_mode"] = "prompt_first_mixed_n1"\n    report["critic_pass"] = self.critic_passes + 1')
    PromptFirstMixedHarness._source_critic = _compile(cls._source_critic, critic,
        {"SOURCE_FIRST_CRITIC_SYSTEM": MIXED_CRITIC})
    for name in ("_validate_initial_contract", "_replace_region_assembly"):
        method = getattr(cls, name)
        setattr(PromptFirstMixedHarness, name, _compile(method, _source(method), {
            "validate_visual_representation_contract": mixed_representation_validator,
            "visual_representation_repair_guidance": mixed_repair_guidance}))
    prompt_request = _compile(v3.NativeSolFigureHarness._request,
        _source(v3.NativeSolFigureHarness._request, "v3_request"), {"V3_CORE_SYSTEM": MIXED_CORE})
    # Retain V6's model choice, transcript event and restoration exactly. Only
    # its final delegation targets the copied V3 request with adapted authority.
    route_request = cls._request
    route_source = _once(_source(route_request, "v6_request"), "return super()._request(tools)",
        "return prompt_first_request(self, tools)")
    PromptFirstMixedHarness._request = _compile(route_request, route_source,
        {"prompt_first_request": prompt_request})
    context_method = v3.NativeSolFigureHarness._evolution_request_context
    context_source = _once(_source(context_method),
        "from scientific_fig_agent.automation.evolution_runtime import active_policy, stage_guidance",
        "from scientific_fig_agent.automation.evolution_runtime import active_policy\n    stage_guidance = prompt_first_stage_guidance")
    context_source = _once(context_source, '        "guidance_text": context["text"],',
        '        "guidance_text": context["text"], "guidance_authority_mode": "prompt_first_mixed_n1",')
    PromptFirstMixedHarness._evolution_request_context = _compile(context_method, context_source,
        {"prompt_first_stage_guidance": prompt_first_stage_guidance})


def _make_main():
    source = _source(v10.main, "v10_main")
    source = _once(source, "Run the source-first bounded scientific-figure harness V10",
        "Run isolated prompt-first MIXED V10: no initial sketch; selective image materials retained")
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
        raise VariantCompatibilityError("Mixed main/preflight boundaries changed")
    source = source[:source.index(start)] + ('    source = None\n    source_recovery = None\n'
        '    payload = prompt_first_payload(original_payload)\n') + source[source.index(end):]
    return _compile(v10.main, source, {"SourceFirstBoundedFigureHarness": PromptFirstMixedHarness,
        "prepare_run": prepare_run, "prompt_first_payload": prompt_first_payload})


verify_sources()
_adapt_methods()


def main():
    verify_sources()
    _make_main()()


if __name__ == "__main__":
    main()
