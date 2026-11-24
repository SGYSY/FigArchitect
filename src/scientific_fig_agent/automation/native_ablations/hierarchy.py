"""Explicit flat native assembly, isolated from the frozen native entry.

One schema-only canvas retains the original 7*6 component capacity. Submitted
plans are never flattened. All scientific, geometry, native-only and candidate
checks stay in their original call paths. Repair authorization is by component,
because the sole canvas region must never imply whole-figure write access.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import inspect
import json
import math
from pathlib import Path
from types import CodeType, FunctionType
import textwrap


FLAT_COMPONENT_LIMIT = 42
FLAT_GUIDANCE = (
    "NO HIERARCHY: Explicitly author one flat canvas-wide Assembly Contract. "
    "Use exactly one schema-only region id=canvas, bbox=[0,0,canvas.width,canvas.height]. "
    "Use 1-42 peer components, each region_id=canvas and parent_component_id=null, with no "
    "children or subcomponents. The canvas is a schema container, not a narrative group. "
    "Scientific relations, background rectangles, borders, alignment and reading order remain allowed. "
    "Preserve all original scientific entities, relations and requirements. Never silently flatten a proposal. "
    "For repair, the current critic must name exact component_ids; canvas alone grants no mutation scope. "
    "For contract omissions the critic may explicitly propose new component IDs, and may name existing IDs for removal. "
    "Contract replacement may add/delete only those named IDs; ordinary atom patches/rebuilds require existing IDs. "
    "A separately recorded derived scope may authorize exact existing IDs from current structured hard diagnostics "
    "only when the current critic explicitly records deterministic_reconciliation; its original report stays unchanged. "
    "Modify only those components and their atoms, slots and incident relations; preserve every other component."
)

SOURCE_HASHES = {
    "save_contract": "221e5fc9bfa3ae22d52c85aba741151681c5f489ccffa05a8622d8a354ac675e",
    "replace_region": "39ceb6ee20723dbbce948ac21d08654ce52585021afdb85ac1cc0c9988926e92",
}
METADATA = {
    "variant": "no_hierarchy", "schema": "scifig-native-flat/v1",
    "component_limit": FLAT_COMPONENT_LIMIT, "automatic_flattening": False,
    "repair_scope": "current_critic_component_ids", "image_generation": False,
    "contract_component_id_changes": "only_ids_explicitly_named_by_current_critic",
    "derived_repair_scope": "same_revision_explicit_diagnostic_component_ids_only_with_critic_deterministic_reconciliation",
    "source_guard_sha256": SOURCE_HASHES,
}


def flat_plan_errors(plan):
    if not isinstance(plan, dict):
        return ["no_hierarchy requires an explicit flat object"]
    regions, components = plan.get("regions"), plan.get("components")
    errors = []
    if not isinstance(regions, list) or len(regions) != 1 or not isinstance(regions[0], dict):
        errors.append("no_hierarchy requires exactly one schema-only canvas region")
    else:
        region, canvas = regions[0], plan.get("canvas") or {}
        if region.get("id") != "canvas":
            errors.append("no_hierarchy region id must be canvas")
        if any(key in region for key in ("children", "subcomponents", "parent_region_id")):
            errors.append("no_hierarchy canvas must not contain nested region/component fields")
        try:
            expected = [0., 0., float(canvas["width"]), float(canvas["height"])]
            actual = [float(value) for value in region["bbox"]]
            if len(actual) != 4 or not all(math.isfinite(value) for value in expected + actual):
                raise ValueError("nonfinite canvas")
            if actual != expected:
                errors.append("no_hierarchy region bbox must cover the complete canvas")
        except (KeyError, TypeError, ValueError, OverflowError):
            errors.append("no_hierarchy requires a finite numeric full-canvas bbox")
    if not isinstance(components, list) or not 1 <= len(components) <= FLAT_COMPONENT_LIMIT:
        errors.append("no_hierarchy requires 1-42 explicitly authored peer components")
    else:
        ids = [item.get("id") for item in components if isinstance(item, dict)]
        if len(ids) != len(components) or any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
            errors.append("no_hierarchy component IDs must be unique and nonempty")
        for item in components:
            if not isinstance(item, dict):
                continue
            if item.get("region_id") != "canvas":
                errors.append("no_hierarchy components must reference canvas")
            if "parent_component_id" not in item or item["parent_component_id"] is not None:
                errors.append("no_hierarchy peers require explicit parent_component_id=null")
            if any(key in item for key in ("children", "subcomponents")):
                errors.append("no_hierarchy forbids children and subcomponents fields")
    elements = plan.get("elements", [])
    if not isinstance(elements, list):
        errors.append("flat SceneSpec elements must be an array")
        elements = []
    for atom in elements:
        if isinstance(atom, dict) and atom.get("region_id") != "canvas":
            errors.append("no_hierarchy atom region_id must be canvas; region aliases are not flattened")
    slots = plan.get("visual_slots", [])
    if not isinstance(slots, list):
        errors.append("flat visual_slots must be an array")
        slots = []
    for slot in slots:
        if isinstance(slot, dict) and slot.get("region_id") != "canvas":
            errors.append("no_hierarchy visual slot region_id must be canvas")
    return errors


def _flat_text(value):
    """Rewrite code-owned instruction strings only, never model scientific data."""
    replacements = (
        ("- The runtime permits one ordinary model-authored repair and an evidence-gated second repair. If the critic identifies\n"
         "  a scene-level error, patch or rebuild only the named region. If it identifies a contract-level error, replace only\n"
         "  that parent region's component assembly.",
         "- The runtime permits one ordinary model-authored repair and an evidence-gated second repair. "
         "Patch/rebuild only current critic-named component_ids. For a contract error submit the full canvas replacement "
         "while keeping all unflagged components, atoms, slots and nonincident relations unchanged."),
        ("Keep the hierarchical Assembly Contract and its 2-7 regions with 1-6 components each.", FLAT_GUIDANCE),
        ("- Establish scientific topology, a hierarchical figure contract and a composition grammar before atomic drawing.",
         "- Establish scientific topology and an explicit flat canvas contract before atomic drawing."),
        ("- Use 2-7 first-level narrative regions. Each region contains 1-6 second-level compound components. Atomic pieces live\n"
         "  inside those components. Never flatten dozens of labels or photo slots into peer regions.\n"
         "- A first-level region is a main narrative unit, not every large background rectangle. In a coordinated swimlane,\n"
         "  roadmap or repeated-stage figure, the stage columns/main modules are normally the first-level regions. Lane\n"
         "  backgrounds, title bands, legends and shared rails are global layout frames; do not make them parent regions that\n"
         "  swallow all stages. Use the exact field names in the save_contract tool schema; do not invent aliases.", "- " + FLAT_GUIDANCE),
        ("- Produce one hierarchical Assembly Contract: 2-7 first-level narrative regions, each with 1-6 compound components.", "- " + FLAT_GUIDANCE),
        ("(1) first-level narrative regions and reading order, (2) second-level component identity and\nparent assignment,",
         "(1) scientific reading order on the sole canvas, (2) flat peer component identity and completeness,"),
        ('Use "contract" only when component grouping, parent assignment, relation endpoints, region\nordering or component identity must change.',
         'Use "contract" only when peer component identity, scientific relation endpoints or reading order must change.'),
        ("Localize every issue to the smallest first-level region.",
         "Localize every issue to exact component_ids under region_id=canvas. For a contract omission explicitly propose "
         "the new component ID to add; for removal name the existing ID. Never treat canvas as a global repair grant."),
        ("For scene errors patch/rebuild atoms; for contract errors replace only that parent region assembly.",
         "For scene errors patch/rebuild only critic-named components; for contract errors submit the complete flat canvas replacement with every unflagged component unchanged."),
        ("Decompose by prompt-grounded narrative region, then module, then editable element; choose a hierarchy that preserves the prompt's scientific relations.", FLAT_GUIDANCE),
        ("hierarchical Assembly Contract", "flat canvas Assembly Contract"),
        ("hierarchical figure", "flat canvas figure"),
        ("hierarchical contract", "flat canvas contract"),
        ("Retrieve or generate local scientific visual assets", "Construct native editable scientific visuals"),
        ("locally repair failing regions", "locally repair critic-named components"),
        ("contract changes require critic-directed region repair after a scene exists.",
         "contract changes require current critic-named component repair after a scene exists."),
        ("failing parent regions", "critic-named failing components"),
        ("failing first-level region", "canvas with exact critic-named component scope"),
        ("second-level components", "flat peer components"),
        ("first-level region IDs", "schema canvas region IDs"),
        ("second-level component IDs", "peer component IDs"),
        ("FIRST-LEVEL REGION", "SCHEMA CANVAS"),
    )
    for old, new in replacements:
        value = value.replace(old, new)
    return value


def _clone(function, **overrides):
    # Frozen native methods have synthetic filenames and captured prompt globals.
    # Clone their code/constants and namespace; retain __class__ closure for super().
    def code(value):
        return value.replace(co_consts=tuple(
            _flat_text(item) if isinstance(item, str) else code(item) if isinstance(item, CodeType) else item
            for item in value.co_consts))
    result = FunctionType(code(function.__code__), {**function.__globals__, **overrides},
                          function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def _guarded_copy(function, name, replacements, overrides=None):
    source = inspect.getsource(function)
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_HASHES[name]:
        raise ValueError("Native flat source drift: " + name)
    source = textwrap.dedent(source)
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError("Native flat adaptation drift: " + old)
        source = source.replace(old, new)
    namespace = {**function.__globals__, **(overrides or {})}
    exec(compile(source, "<isolated-native-flat-" + name + ">", "exec"), namespace)
    return namespace[function.__name__]


def flat_schema(schema):
    result = deepcopy(schema)
    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("description"), str):
                node["description"] = _flat_text(node["description"])
            props = node.get("properties")
            if isinstance(props, dict):
                if isinstance(props.get("regions"), dict):
                    regions = props["regions"]
                    regions.update(minItems=1, maxItems=1, description=FLAT_GUIDANCE)
                    item = regions.setdefault("items", {"type": "object"})
                    region_props = item.setdefault("properties", {})
                    region_props["id"] = {"type": "string", "const": "canvas", "enum": ["canvas"]}
                    for key in ("children", "subcomponents", "parent_region_id"):
                        region_props[key] = False
                    region_props["bbox"] = {**region_props.get("bbox", {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}),
                        "description": "Exactly [0,0,canvas.width,canvas.height]; checked at runtime."}
                if isinstance(props.get("components"), dict):
                    components = props["components"]
                    components.update(minItems=1, maxItems=42,
                        description="1-42 flat peers; complete replacement preserves unflagged peers.")
                    item = components.get("items", {})
                    component_props = item.setdefault("properties", {})
                    if "component_id" not in component_props:
                        component_props["parent_component_id"] = {"type": "null"}
                        required = item.setdefault("required", [])
                        if "parent_component_id" not in required:
                            required.append("parent_component_id")
                if "parent_component_id" in props:
                    props["parent_component_id"] = {"type": "null", "description": "Flat peers have no parent."}
                    for key in ("children", "subcomponents"):
                        props[key] = False
                if "region_id" in props:
                    props["region_id"] = {"type": "string", "const": "canvas", "enum": ["canvas"]}
                if isinstance(props.get("target_region_ids"), dict):
                    props["target_region_ids"].update(minItems=1, maxItems=1, items={"type": "string", "enum": ["canvas"]})
                if isinstance(props.get("reading_order"), dict):
                    props["reading_order"].update(minItems=1, description="Scientific reading order of flat peer component IDs, or the sole canvas.")
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)
    walk(result)
    return result


def _deny_scope(detail):
    return {"ok": False, "error_code": "flat_repair_component_scope_violation",
            "error": detail, "mutation_attempted": False}


def _critic_component_ids(state):
    """Declared repair scope may include critic-proposed new Contract IDs."""
    if not state.critic_reports:
        return set()
    latest = state.critic_reports[-1]
    if latest.get("_revision") != state.revision:
        return set()
    issues = latest.get("failing_regions", [])
    if not isinstance(issues, list):
        return set()
    return {value for issue in issues if isinstance(issue, dict) and issue.get("region_id") == "canvas"
            and isinstance(issue.get("component_ids"), list) for value in issue["component_ids"]
            if isinstance(value, str) and value}


def _allowed_components(state):
    """Atom patch/rebuild/reflow/compose can only target existing components."""
    known = {item["id"] for item in (state.contract or {}).get("components", [])}
    return set(_repair_scope(state)["effective_component_ids"]) & known


def _repair_scope(state):
    """Derive explicit hard-diagnostic scope without modifying critic evidence."""
    report = state.critic_reports[-1] if state.critic_reports else {}
    diagnostics = state.diagnostics or {}
    explicit = _critic_component_ids(state)
    known = {item["id"]: item for item in (state.contract or {}).get("components", [])}
    evidence = {}
    epoch = getattr(state, "diagnostics_revision", None)
    current = report.get("_revision") == state.revision and epoch == state.revision
    failures = report.get("failing_regions", [])
    failures = failures if isinstance(failures, list) else []
    reconciled = any(isinstance(issue, dict) and issue.get("region_id") == "canvas"
        and issue.get("provenance") == "deterministic_reconciliation"
        for issue in failures)
    if current and reconciled:
        issues = diagnostics.get("issues", [])
        issues = issues if isinstance(issues, list) else []
        for index, issue in enumerate(issues):
            if not isinstance(issue, dict) or issue.get("severity") != "error":
                continue
            component_id = issue.get("component_id")
            owner = known.get(component_id) if isinstance(component_id, str) else None
            if not owner or owner.get("region_id") != "canvas" or issue.get("region_id", "canvas") != "canvas":
                continue
            evidence.setdefault(component_id, {"diagnostic_index": index, "component_id": component_id,
                "code": issue.get("code"), "severity": "error", "owner_region_id": "canvas",
                "owner_basis": "explicit_diagnostic_component_id_in_current_contract"})
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
            separators=(",", ":")).encode()).hexdigest()
    result = {"schema": "scifig-flat-derived-repair-scope/v1", "revision": state.revision,
        "critic_revision": report.get("_revision"), "diagnostics_revision": epoch,
        "explicit_critic_component_ids": sorted(explicit), "derived_component_ids": sorted(evidence),
        "effective_component_ids": sorted(explicit | evidence.keys()),
        "derivation": "same_revision_structured_error_component_ids_with_explicit_critic_deterministic_reconciliation",
        "diagnostic_evidence": list(evidence.values()),
        "critic_object_sha256": digest(report), "diagnostics_object_sha256": digest(diagnostics),
        "original_critic_modified": False, "scores_modified": False, "model_calls_added": 0}
    if evidence:
        # Content-addressed sidecar evidence; no raw critic/response is rewritten.
        directory = Path(state.run_dir) / "flat_repair_scopes"
        directory.mkdir(exist_ok=True)
        path = directory / (digest(result) + ".json")
        if not path.exists():
            with path.open("x") as stream:
                stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def install_backend(backend, native_v2_module):
    """Install instance boundaries, retaining every ordinary backend validator."""
    from scientific_fig_agent.automation.sol_figure_agent import SolFigureAgent
    native = native_v2_module.v1
    save = _guarded_copy(SolFigureAgent._save_contract, "save_contract", [
        ("if not 2 <= len(regions) <= 7:", "if len(regions) != 1:"),
        ('"contract requires 2-7 top-level regions"', '"flat contract requires one canvas region"'),
        ("if any(count < 1 or count > 6 for count in counts.values()):", "if any(count < 1 or count > 42 for count in counts.values()):"),
        ('"each top-level region requires 1-6 second-level components"', '"canvas requires 1-42 flat components"'),
    ])
    def save_flat(args):
        if not isinstance(args.get("contract"), dict):
            return {"ok": False, "error": "contract must be an object"}
        errors = flat_plan_errors(args["contract"]) + native.native_plan_errors(args["contract"])
        if errors:
            return {"ok": False, "error": "no_hierarchy flat native contract required", "errors": errors}
        return save(backend, args)
    original_validate = backend._validate_scene
    def validate(scene):
        return [*original_validate(scene), *flat_plan_errors(scene)]
    backend._save_contract = save_flat
    backend._validate_scene = validate

    patch, rebuild = backend._patch_scene, backend._rebuild_components
    def scoped_patch(args):
        allowed = _allowed_components(backend.state)
        atoms = {item["id"]: item for item in (backend.state.scene or {}).get("elements", [])}
        for op in args.get("ops", []):
            if not isinstance(op, dict):
                continue
            kind, value = op.get("op"), op.get("value")
            item_id = op.get("id") or (value.get("id") if isinstance(value, dict) else None)
            if kind in {"replace", "remove"} and item_id not in atoms:
                # Keep the native unknown-ID protocol, including refresh gating.
                return patch(args)
            old = atoms.get(item_id)
            if old and old.get("component_id") not in allowed:
                return _deny_scope("existing atom is outside current critic component_ids")
            if kind in {"add", "replace"} and isinstance(value, dict) and value.get("component_id") not in allowed:
                return _deny_scope("new atom is outside current critic component_ids")
        return patch(args)
    def scoped_rebuild(args):
        allowed = _allowed_components(backend.state)
        for item in args.get("components", []):
            if not isinstance(item, dict):
                continue
            component_id = item.get("component_id")
            if component_id not in allowed:
                return _deny_scope("rebuild is outside current critic component_ids")
            for atom in item.get("elements", []):
                if not isinstance(atom, dict):
                    continue
                if atom.get("region_id", "canvas") != "canvas" or atom.get("component_id", component_id) != component_id:
                    return _deny_scope("rebuild must not relabel an explicitly supplied atom owner")
        return rebuild(deepcopy(args))
    backend._patch_scene = scoped_patch
    backend._rebuild_components = scoped_rebuild
    for value in (backend.state.contract, backend.state.scene):
        if value and flat_plan_errors(value):
            raise native.VariantCompatibilityError("No Hierarchy resume contains a non-flat prior state")


def _replacement_scope_errors(state, args):
    allowed = set(_repair_scope(state)["effective_component_ids"])
    if not allowed:
        return ["current critic must explicitly name component_ids; canvas alone grants no repair scope"]
    plan = {**state.contract, "components": args.get("components"),
            "elements": args.get("elements", []), "visual_slots": args.get("visual_slots", [])}
    errors = flat_plan_errors(plan)
    if args.get("region_id") != "canvas":
        errors.append("replacement region must be canvas")
    if errors:
        return errors
    def indexed(values):
        return {item.get("id"): item for item in values if isinstance(item, dict)}
    before, after = indexed(state.contract["components"]), indexed(args["components"])
    if (set(before) ^ set(after)) - _critic_component_ids(state):
        errors.append("added/deleted component IDs must be explicitly named by the current critic")
    for key, old_values in (("components", state.contract.get("components", [])),
                            ("elements", state.scene.get("elements", [])),
                            ("visual_slots", state.contract.get("visual_slots", []))):
        proposed = args.get(key, [])
        if not isinstance(proposed, list) or any(not isinstance(item, dict) for item in proposed):
            errors.append(key + " must be an explicit list of objects")
            continue
        ownership = "id" if key == "components" else "component_id"
        old_locked = [item for item in old_values if item.get(ownership) not in allowed]
        new_locked = [item for item in proposed if item.get(ownership) not in allowed]
        if old_locked != new_locked:
            errors.append(key + " changes an unflagged component")
    def locked_relations(values):
        return [item for item in values if item.get("source") not in allowed and item.get("target") not in allowed]
    relations = args.get("semantic_relations", [])
    if not isinstance(relations, list) or any(not isinstance(item, dict) for item in relations):
        errors.append("semantic_relations must be an explicit object list")
    elif locked_relations(state.contract.get("semantic_relations", [])) != locked_relations(relations):
        errors.append("scientific relations between unflagged components are locked")
    if args.get("visual_asset_identity_updates") or args.get("remove_visual_asset_identity_ids"):
        errors.append("native flat repair cannot update shared image identities")
    return errors


def build_harness(native_v2_module):
    native = native_v2_module.v1
    native.verify_sources()
    base = native_v2_module.NativePointCompatHarness
    replace = _guarded_copy(native.v10.SourceFirstBoundedFigureHarness._replace_region_assembly,
        "replace_region", [("if not 1 <= len(components) <= 6:", "if not 1 <= len(components) <= 42:"),
                           ('"replacement region requires 1-6 components"', '"replacement canvas requires 1-42 peer components"')],
        {"validate_visual_representation_contract": native.native_representation_validator,
         "visual_representation_repair_guidance": native.native_repair_guidance})

    class NativeFlatHarness(base):
        NATIVE_ABLATION_VARIANT = "no_hierarchy"
        NATIVE_ABLATION_METADATA = deepcopy(METADATA)
        # compose_component was absent from Full's accounting set. Include it
        # once so the same two-repair maximum also applies to that write alias.
        MUTATING_REPAIR_TOOLS = base.MUTATING_REPAIR_TOOLS | {"compose_component"}

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            install_backend(self.backend, native_v2_module)

        def _tool_defs(self):
            result = {}
            for name, tool in super()._tool_defs().items():
                description = _flat_text(tool.description)
                if name == "save_contract":
                    description = _flat_text(native.NATIVE_GUIDANCE) + "\n" + FLAT_GUIDANCE
                elif name == "replace_region_assembly":
                    description = ("For a current critic-classified contract error, submit the complete flat canvas "
                        "components/elements/slots/relations. Only critic-named component_ids and incident relations "
                        "may differ. Added/deleted component IDs must be explicitly named by that critic; "
                        "every unflagged component stays byte-for-byte unchanged. " + FLAT_GUIDANCE)
                result[name] = native.v3.ToolDef(tool.name, description, flat_schema(tool.schema), tool.handler, tool.read_only)
            return result

        def _replace_region_assembly(self, args):
            state = self.backend.state
            # Preserve native preconditions/errors before additional locality checks.
            if not state.contract or not state.scene or not state.critic_reports:
                return replace(self, deepcopy(args))
            if int(state.critic_reports[-1].get("_revision") or -1) != state.revision:
                return replace(self, deepcopy(args))
            errors = _replacement_scope_errors(state, args)
            if errors:
                return {**_deny_scope(errors[0]), "errors": errors}
            return replace(self, deepcopy(args))

        def _commit_scene_with_slot_bindings(self, scene):
            errors = flat_plan_errors(scene)
            if errors:
                return {"ok": False, "error_code": "no_hierarchy_scene_invalid",
                        "error": "an explicitly flat SceneSpec is required before region alias recovery",
                        "errors": errors, "mutation_attempted": False}
            return super()._commit_scene_with_slot_bindings(scene)

        def _reflow_components(self, args):
            allowed = _allowed_components(self.backend.state)
            if any(item.get("component_id") not in allowed for item in args.get("transforms", []) if isinstance(item, dict)):
                return _deny_scope("reflow is outside current critic component_ids")
            return super()._reflow_components(args)

        def _compose_component(self, args):
            if args.get("component_id") not in _allowed_components(self.backend.state):
                return _deny_scope("composition is outside current critic component_ids")
            return super()._compose_component(args)

        def _write_memory(self):
            memory = super()._write_memory()
            memory["rules_to_preserve"] = [_flat_text(value) for value in memory.get("rules_to_preserve", [])]
            if self.backend.state.critic_reports:
                memory["flat_component_repair_scope"] = _repair_scope(self.backend.state)
            self.memory_path.write_text(native.json.dumps(memory, indent=2, ensure_ascii=False) + "\n")
            return memory

    # Native methods capture their own globals at import. Replace each actual
    # captured instruction boundary, including the second request function.
    for name, overrides in (
        ("_initial_user_message", {"NATIVE_GUIDANCE": _flat_text(native.NATIVE_GUIDANCE)}),
        ("_stage_prompt", {"SOURCE_FIRST_RUNTIME_GUIDANCE": _flat_text(native.NATIVE_RUNTIME)}),
        ("_source_critic", {"SOURCE_FIRST_CRITIC_SYSTEM": _flat_text(native.NATIVE_CRITIC) + "\n" + FLAT_GUIDANCE}),
        ("_load_or_create_plan", {}),
    ):
        setattr(NativeFlatHarness, name, _clone(getattr(base, name), **overrides))
    native_flat_stage = NativeFlatHarness._stage_prompt
    def scoped_stage_prompt(self):
        text = native_flat_stage(self)
        if self._phase() == "local_repair":
            text += "\nEXACT COMPONENT REPAIR AUTHORIZATION (independent derived metadata; original critic unchanged):\n"
            text += json.dumps(_repair_scope(self.backend.state), ensure_ascii=False)
        return text
    NativeFlatHarness._stage_prompt = scoped_stage_prompt
    request = base._request
    native_request = request.__globals__["native_only_request"]
    NativeFlatHarness._request = _clone(request,
        native_only_request=_clone(native_request, V3_CORE_SYSTEM=_flat_text(native.NATIVE_CORE)))
    context = base._evolution_request_context
    original_guidance = context.__globals__["native_stage_guidance"]
    def flat_stage_guidance(*args, **kwargs):
        value = deepcopy(original_guidance(*args, **kwargs))
        value["text"] = _flat_text(value.get("text", "")) + "\n" + FLAT_GUIDANCE
        return value
    NativeFlatHarness._evolution_request_context = _clone(context, native_stage_guidance=flat_stage_guidance)
    def flat_repair_guidance(contract, errors, **kwargs):
        value = native.native_repair_guidance(contract, errors, **kwargs)
        value["instruction"] = _flat_text(value["instruction"]) + "\n" + FLAT_GUIDANCE
        return value
    NativeFlatHarness._validate_initial_contract = _clone(base._validate_initial_contract,
        visual_representation_repair_guidance=flat_repair_guidance)
    return NativeFlatHarness
