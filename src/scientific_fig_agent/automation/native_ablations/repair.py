"""Isolated native ablation: construct once, review once, no model repair.

No frozen module is patched.  The subclass owns its prompt function globals
and guards both tool handlers and the backend entry points they can retain.
Deterministic metadata/last-mile work and attested candidate restoration keep
their original implementations and their original review truthfulness gates.
"""
from __future__ import annotations

from copy import deepcopy
from functools import wraps
import json
from types import CodeType, FunctionType


VARIANT = "no_local_model_repair"
GUIDANCE = (
    "NO LOCAL MODEL REPAIR: repair.max_model_repairs=0. Construct the initial "
    "Contract and complete native SceneSpec; rejected initial drafts may be "
    "corrected before their first commit/review. Render and perform one actual "
    "independent current-pixel critic review. After review, model-authored "
    "Contract/scene/element changes are forbidden, including compose_component. "
    "Deliver the best available editable outputs with unresolved findings. "
    "The unchanged code-owned deterministic checks, last-mile corrections and "
    "attested candidate restoration remain available. A deterministic change "
    "does not turn an old critic into a review of the changed pixels."
)

# Repair-only routes are forbidden even if a stale caller invokes them before
# review. Initial construction routes remain usable until review has occurred.
REPAIR_TOOLS = frozenset({
    "repair_visual_assets", "patch_scene", "rebuild_components",
    "reflow_components", "replace_region_assembly", "compose_component",
    "revise_constraints",
})
CONSTRUCTION_TOOLS = frozenset({
    "save_contract", "patch_contract", "write_scene", "patch_scene_draft",
})


def configure_policy(policy: dict) -> dict:
    """Change exactly the executable repair knob on an independent policy."""
    result = deepcopy(policy)
    result["repair"]["max_model_repairs"] = 0
    return result


def _guidance(text: str) -> str:
    """Remove affirmative inherited repair work orders at their actual source."""
    if text.startswith("This is a bounded model repair."):
        return GUIDANCE
    replacements = {
        "single independent acceptance-and-repair critic": "single independent acceptance critic",
        "diagnostics, current-candidate review and bounded repair remain required.":
            "diagnostics and one actual current-candidate review remain required. " + GUIDANCE,
        "- The runtime permits one ordinary model-authored repair and an evidence-gated second repair. If the critic identifies\n"
        "  a scene-level error, patch or rebuild only the named region. If it identifies a contract-level error, replace only\n"
        "  that parent region's component assembly.": "- " + GUIDANCE,
        "- Do not add optional decoration. A third critic pass is terminal; the second may open one evidence-gated final repair.":
            "- Do not add optional decoration. The first critic is terminal for model-authored changes.",
        "- After each mutation, render and inspect the actual raster. Use deterministic diagnostics and the independent visual\n"
        "  critic. Repair only failing parent regions; preserve passed regions, global topology and protected anchors.":
            "- After initial construction, render the actual raster and run deterministic diagnostics and the independent visual critic. " + GUIDANCE,
        "- Finish only after SVG and PPT exports exist, deterministic diagnostics pass, visual critic accepts the current\n"
        "  revision and independent final acceptance passes.":
            "- Export SVG and PPT through the unchanged delivery gates. Preserve the actual acceptance verdict and unresolved findings.",
        "Run visual critic and locally repair failing regions": "Run visual critic and export the best available figure",
        "repair only critic-named failing parent regions": "post-review model-authored repair is disabled",
        "repair_visual_assets: current-critic scoped, versioned pixels, one bounded repair transaction":
            "disabled: no local model repair and no image routes",
        "contract changes require critic-directed region repair after a scene exists.":
            "the accepted contract is frozen; post-review model repair is disabled.",
        "This is a bounded model repair.": "Post-review model repair is disabled in this variant.",
        "Repair only the named region/component while preserving the prompt-grounded scientific topology.":
            "Record the unresolved named-region defect; post-review model repair is disabled.",
        "Within the existing budget, repair, render, and recheck; then deliver any valid SVG with remaining issues explicitly recorded.":
            "Render, review once, and deliver any valid SVG with remaining issues explicitly recorded; post-review model repair is disabled.",
        "Reserve more repair and verification capacity for structurally complex tasks; keep all hard campaign ceilings unchanged.":
            "Reserve verification capacity for structurally complex tasks; model repair remains disabled and all hard campaign ceilings remain unchanged.",
    }
    for before, after in replacements.items():
        text = text.replace(before, after)
    return text


def _rewrite(value):
    if isinstance(value, str):
        return _guidance(value)
    if isinstance(value, list):
        return [_rewrite(item) for item in value]
    if isinstance(value, dict):
        return {key: _rewrite(item) for key, item in value.items()}
    return value


def _code_guidance(code: CodeType) -> CodeType:
    return code.replace(co_consts=tuple(
        _guidance(item) if isinstance(item, str) else
        _code_guidance(item) if isinstance(item, CodeType) else item
        for item in code.co_consts))


def _copy_function(function, **globals_override):
    namespace = dict(function.__globals__)
    for name in ("NATIVE_GUIDANCE", "SOURCE_FIRST_RUNTIME_GUIDANCE",
                 "SOURCE_FIRST_CRITIC_SYSTEM", "V3_CORE_SYSTEM"):
        if isinstance(namespace.get(name), str):
            namespace[name] = _guidance(namespace[name])
    namespace.update(globals_override)
    result = FunctionType(_code_guidance(function.__code__), namespace,
                          function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    result.__annotations__ = dict(function.__annotations__)
    result.__dict__.update(function.__dict__)
    result.__qualname__ = function.__qualname__
    return result


def build_harness(native_v2_module):
    """Build a private subclass of the exact loaded native V2 harness."""
    base = native_v2_module.NativePointCompatHarness
    tool_type = native_v2_module.v1.v3.ToolDef

    class NoLocalModelRepairHarness(base):
        MAX_MODEL_REPAIRS = 0
        MAX_CRITIC_PASSES = 1
        MUTATING_REPAIR_TOOLS = {*base.MUTATING_REPAIR_TOOLS, "compose_component"}

        def __init__(self, **kwargs):
            from scientific_fig_agent.automation.evolution_runtime import active_policy
            policy = active_policy()
            if not policy or policy["repair"]["max_model_repairs"] != 0:
                raise ValueError("No Local Model Repair requires authoritative policy JSON with max_model_repairs=0")
            super().__init__(**kwargs)
            self._no_repair_review_seen = self._review_started()
            self.plan = _rewrite(self.plan)
            self.plan_path.write_text(json.dumps(self.plan, ensure_ascii=False, indent=2) + "\n")
            # These are model write entry points, not deterministic rendering,
            # diagnostics, candidate restoration or export helpers.
            for name in ("_save_contract", "_write_scene", "_patch_scene", "_rebuild_components"):
                handler = getattr(self.backend, name)
                repair_only = name in {"_patch_scene", "_rebuild_components"}
                setattr(self.backend, name, self._guard(name, handler, repair_only=repair_only))
            manifest = json.loads(self.routing_path.read_text())
            manifest["source_first"].update(
                repair_policy="no post-review model-authored repair; deterministic delivery policy unchanged",
                max_model_repairs=0, max_critic_passes=1)
            self.routing_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

        def _review_started(self):
            state = getattr(getattr(self, "backend", None), "state", None)
            seen = bool(getattr(self, "_no_repair_review_seen", False)
                        or getattr(state, "critic_reports", None)
                        or getattr(self, "_budget", {}).get("critic_passes", 0))
            if seen:
                self._no_repair_review_seen = True
            return seen

        @staticmethod
        def _denied(name):
            return {"ok": False, "error_code": "no_local_model_repair",
                    "error": "This variant forbids post-review model-authored writes.",
                    "tool": name, "dispatch_attempted": False,
                    "mutation_attempted": False, "retryable": False}

        def _guard(self, name, handler, *, repair_only=False):
            @wraps(handler)
            def guarded(*args, **kwargs):
                if repair_only or self._review_started():
                    return self._denied(name)
                return handler(*args, **kwargs)
            return guarded

        def _model_repair_allowed(self):
            return False

        def _bounded_handler(self, name, handler):
            return self._guard(name, handler, repair_only=True)

        def _tracked_repair_handler(self, name, handler):
            # Inherited tracking creates durable progress state before invoking
            # its wrapped handler. Zero repair must reject ahead of that write.
            return self._guard(name, handler, repair_only=True)

        def _execute_call(self, tool, call_id, arguments):
            if tool.name in REPAIR_TOOLS or (tool.name in CONSTRUCTION_TOOLS and self._review_started()):
                return self._denied(tool.name), []
            return super()._execute_call(tool, call_id, arguments)

        def _execute_call_uncontrolled(self, tool, call_id, arguments):
            if tool.name in REPAIR_TOOLS or (tool.name in CONSTRUCTION_TOOLS and self._review_started()):
                return self._denied(tool.name), []
            return super()._execute_call_uncontrolled(tool, call_id, arguments)

        def _state_summary(self):
            return _rewrite(super()._state_summary())

        def _write_memory(self):
            memory = _rewrite(super()._write_memory())
            memory["rules_to_preserve"].append(GUIDANCE)
            self.memory_path.write_text(json.dumps(memory, ensure_ascii=False, indent=2) + "\n")
            return memory

        def _tool_defs(self):
            definitions = super()._tool_defs()
            for name in REPAIR_TOOLS | CONSTRUCTION_TOOLS:
                if name in definitions:
                    tool = definitions[name]
                    definitions[name] = tool_type(
                        tool.name, ("Disabled: " + GUIDANCE) if name in REPAIR_TOOLS else tool.description,
                        tool.schema, self._guard(name, tool.handler, repair_only=name in REPAIR_TOOLS),
                        tool.read_only)
            return definitions

        def _available_names(self):
            return [name for name in super()._available_names() if name not in REPAIR_TOOLS]

        def _scene_draft_store(self):
            store = super()._scene_draft_store()
            for name in ("submit", "patch"):
                setattr(store, name, self._guard("scene_draft." + name, getattr(store, name)))
            return store

        def _contract_draft_store(self):
            store = super()._contract_draft_store()
            # The inherited contract store is cached. Avoid accumulating layers.
            if not getattr(store, "_no_local_model_repair_guarded", False):
                for name in ("submit", "patch"):
                    setattr(store, name, self._guard("contract_draft." + name, getattr(store, name)))
                store._no_local_model_repair_guarded = True
            return store

    # Function globals were compiled by native V1, so a subclass constant alone
    # would leave its original core/runtime/repair prompts active. Clone those
    # functions and the nested controller request without editing their module.
    for name in ("_stage_prompt", "_source_critic", "_initial_user_message", "_load_or_create_plan"):
        setattr(NoLocalModelRepairHarness, name, _copy_function(getattr(base, name)))
    native_stage_prompt = NoLocalModelRepairHarness._stage_prompt
    def stage_prompt(self):
        if self._phase() == "local_repair":
            # Defensive support for stale/raw prompt readers: the real policy
            # never schedules this phase, and none of its old asset/repair
            # appendices should become an affirmative work order.
            return "CURRENT PHASE: local_repair (disabled)\n" + GUIDANCE
        return native_stage_prompt(self)
    NoLocalModelRepairHarness._stage_prompt = stage_prompt
    request = base._request
    inner = request.__globals__.get("native_only_request")
    if inner is None:
        raise ValueError("Frozen native controller request no longer has its expected compiled boundary")
    NoLocalModelRepairHarness._request = _copy_function(request, native_only_request=_copy_function(inner))
    context_function = base._evolution_request_context
    native_stage = context_function.__globals__.get("native_stage_guidance")
    if native_stage is None:
        raise ValueError("Frozen native advisory guidance boundary changed")
    def stage_guidance(*args, **kwargs):
        context = deepcopy(native_stage(*args, **kwargs))
        # local_repair is unreachable; stale context requests still must not
        # advertise a permitted repair or hide the actual executable limit.
        if args and args[0] == "local_repair":
            context["text"] = GUIDANCE
        else:
            context["text"] = _guidance(context.get("text", "")) + "\n" + GUIDANCE
        return context
    NoLocalModelRepairHarness._evolution_request_context = _copy_function(
        context_function, native_stage_guidance=stage_guidance)
    validate = base._validate_initial_contract
    repair_guidance = validate.__globals__.get("visual_representation_repair_guidance")
    if repair_guidance is None:
        raise ValueError("Frozen native contract repair-guidance boundary changed")
    adapted_validate = _copy_function(validate, visual_representation_repair_guidance=_copy_function(repair_guidance))

    # Bind guards at the class method boundary as well: direct/raw handlers and
    # stale ToolDefs must be rejected before progress counters or files change.
    aliases = {
        "_compose_component": True, "_patch_scene_adaptive": True,
        "_repair_visual_assets": True,
        "_rebuild_components_adaptive": True, "_reflow_components": True,
        "_replace_region_assembly": True, "_revise_constraints": True,
        "_save_contract_with_representation_audit": False, "_patch_contract": False,
        "_write_scene_with_slot_bindings": False, "_patch_scene_draft": False,
        "_commit_scene_with_slot_bindings": False,
    }
    def method_guard(name, function, repair_only):
        @wraps(function)
        def guarded(self, *args, **kwargs):
            if repair_only or self._review_started():
                return self._denied(name)
            return function(self, *args, **kwargs)
        return guarded
    for name, repair_only in aliases.items():
        setattr(NoLocalModelRepairHarness, name,
                method_guard(name, getattr(base, name), repair_only))
    NoLocalModelRepairHarness._validate_initial_contract = method_guard(
        "_validate_initial_contract", adapted_validate, False)
    NoLocalModelRepairHarness.__name__ = "NoLocalModelRepairHarness"
    NoLocalModelRepairHarness.__qualname__ = "NoLocalModelRepairHarness"
    return NoLocalModelRepairHarness
