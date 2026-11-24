"""An isolated controller-feedback ablation, never a disabled critic.

The original independent reviewer, internal report objects, scope checks,
evidence-gated repair budget, and candidate ranking are inherited unchanged.
Only their controller-visible view loses semantic explanations and advice.
Original reports and candidate attestations remain durable and unredacted.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path


VARIANT = "no_detailed_guidance"
MODE = "target_ids_and_deterministic_diagnostics_without_critic_guidance/v1"
GUIDANCE = (
    "Independent review still runs internally for acceptance, scoped repair "
    "permissions, and selection of the best executable candidate. Its detailed "
    "problem explanations, semantic failure categories, severities, and suggested "
    "edits are withheld from the controller in this condition. Inspect the "
    "current rendered figure, original task, exact scene/contract fields, and "
    "deterministic diagnostics; decide the correction yourself. You retain the "
    "same tools, persistent state, hierarchical contract, target region/component "
    "IDs, ordinary repair opportunity and evidence-gated second repair budget. "
    "Every successful mutation still requires a fresh render and independent review."
)

# These names denote a critic's narrative fields, not deterministic diagnostics.
_DETAIL_KEYS = frozenset({
    "failure_level", "failure_types", "severity", "evidence", "repair_scope",
    "explanation", "explanations", "recommendation", "recommendations",
    "suggestion", "suggestions", "repair_suggestion", "repair_suggestions",
    "suggested_fix", "suggested_fixes", "rationale", "reason", "reasons",
    "comment", "comments", "notes", "summary", "message", "description",
    "visual_slot_reviews", "icon_pool_feedback", "repair_plan", "next_steps",
})
_REPORT_KEYS = frozenset({
    "_revision", "accepted", "score", "critic_pass", "svg_sha256", "png_sha256",
    "render_fingerprint", "candidate_artifacts_sha256", "diagnostics_sha256",
    "review_mode", "authority_mode",
})


def target_ids(issues):
    """Retain machine addresses, never semantic labels or critic severity."""
    result = []
    for item in issues if isinstance(issues, list) else []:
        if not isinstance(item, dict):
            continue
        row = {}
        for key in ("region_id", "component_id", "element_id"):
            if isinstance(item.get(key), str) and item[key]:
                row[key] = item[key]
        for key in ("component_ids", "element_ids"):
            if isinstance(item.get(key), list):
                row[key] = [v for v in item[key] if isinstance(v, str) and v]
        if row:
            result.append(row)
    return result


def public_report(report):
    if not isinstance(report, dict):
        return None
    value = {key: deepcopy(report[key]) for key in _REPORT_KEYS if key in report}
    value["failing_regions"] = target_ids(report.get("failing_regions", report.get("remaining_issues", [])))
    value["detailed_guidance_withheld"] = True
    return value


def controller_view(value):
    """Project structured feedback; retain the entire diagnostic/scene evidence.

    Scalars such as review score/acceptance are retained: this arm removes
    *detailed guidance*, not every form of reviewer feedback. The original
    reports are not passed into this function by reference for mutation.
    """
    if isinstance(value, list):
        return [controller_view(item) for item in value]
    if not isinstance(value, dict):
        return deepcopy(value)
    if "failing_regions" in value and (
            "review_mode" in value or "critic_pass" in value or "score" in value
            or "accepted" in value):
        return public_report(value)
    result = {}
    for key, item in value.items():
        # These are machine-computed checks, authored scene content, or the
        # original scientific specification; their details are not critic advice.
        if key in {"diagnostics", "scene", "contract", "task_specification",
                   "authoritative_assembly_contract", "scientific_prompt"}:
            result[key] = deepcopy(item)
        elif key in {"latest_critic", "critic", "critic_report", "source_critic",
                     "visual_critic", "acceptance"} and isinstance(item, dict):
            result[key] = public_report(item)
        elif key == "critic_reports" and isinstance(item, list):
            result[key] = [public_report(report) for report in item]
        elif key in {"failing_regions", "remaining_issues", "unresolved_issues"}:
            result[key] = target_ids(item)
        elif key == "issues" and isinstance(item, list) and any(
                isinstance(row, dict) and any(name in row for name in
                    ("failure_level", "failure_types", "repair_scope", "evidence"))
                for row in item):
            # Deterministic tool results can also use a top-level issues list;
            # their code/severity/message evidence must remain available.
            result[key] = target_ids(item)
        elif key in {"visual_slot_reviews", "icon_pool_feedback"}:
            continue
        else:
            result[key] = controller_view(item)
    return result


def _detail_literals(reports):
    """Defense in depth for historical messages and embedded JSON text.

    Structured projection is the primary boundary. Long free-text leaves of
    private reviewer fields are also redacted from continuation/history so
    quoted or partially serialized narrative cannot reappear after rotation.
    Short everyday words are not globally replaced in the scientific prompt.
    """
    values = set()
    def visit(value, narrative=False):
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, narrative or key in _DETAIL_KEYS)
        elif isinstance(value, list):
            for item in value:
                visit(item, narrative)
        elif narrative and isinstance(value, str) and len(value) >= 12:
            values.add(value)
    visit(reports)
    return sorted(values, key=len, reverse=True)


def build_harness(base_class, mixed_runtime):
    """Return a private subclass of the same Full mixed harness."""
    from scientific_fig_agent.automation.repair_progress import RepairProgress, canonical

    class PublicRepairProgress(RepairProgress):
        """Same private identity, rejection accounting and machine read gates.

        The paged packet contains only reviewer target IDs plus unchanged
        deterministic diagnostics and exact scene/contract atoms. Its own
        cursor therefore cannot accidentally return a raw JSON fragment.
        """
        def __init__(self, run_dir, state):
            super().__init__(run_dir, state)
            old_mode = self.data.get("controller_feedback_mode")
            if old_mode not in (None, MODE):
                raise ValueError("Repair context uses another controller feedback condition")
            # This condition is cold-only or resumes itself; importing a partly
            # consumed raw-critic packet would make its byte cursor ambiguous.
            if old_mode is None and (self.data.get("offset") or self.data.get("state_refresh")):
                raise ValueError("Cannot resume another condition's raw critic repair cursor")
            self.data["controller_feedback_mode"] = MODE
            self.packet = controller_view(self.packet)
            self.packet["issues"] = target_ids(self.packet.get("issues", []))
            self.raw = canonical(self.packet)
            refresh = self.data.get("state_refresh")
            if isinstance(refresh, dict) and isinstance(refresh.get("packet"), dict):
                refresh["packet"] = controller_view(refresh["packet"])

        def require_state_refresh(self, state, target_region_ids):
            # The inherited implementation derives implicated regions from
            # self.packet['issues']; public rows retain their original IDs.
            result = super().require_state_refresh(state, target_region_ids)
            refresh = self.data.get("state_refresh")
            if isinstance(refresh, dict) and isinstance(refresh.get("packet"), dict):
                refresh["packet"] = controller_view(refresh["packet"])
                self.save()
            return result

    class NoDetailedGuidanceHarness(base_class):
        REVISED_ABLATION_VARIANT = VARIANT
        MIXED_EXPERIMENT_VARIANT = VARIANT
        CONTROLLER_FEEDBACK_MODE = MODE

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.messages = self._feedback(self.messages)
            record = {
                "schema": "scifig-no-detailed-guidance/v1", "variant": VARIANT,
                "feedback_mode": MODE, "independent_critic": "unchanged_and_executed",
                "internal_candidate_selection": "unchanged", "repair_scope_checks": "unchanged",
                "detailed_critic_reports": "retained_private_with_candidate_attestations",
                "controller_receives": ["current_render", "exact_scene_and_contract",
                    "deterministic_diagnostics", "target_region_and_component_ids",
                    "review_score_and_acceptance"],
                "controller_does_not_receive": ["semantic_failure_categories", "severity",
                    "problem_explanation", "repair_advice", "visual_slot_reviews"],
                "maximum_model_repairs": self.MAX_MODEL_REPAIRS,
                "maximum_critic_passes": self.MAX_CRITIC_PASSES,
                "original_full_base": base_class.__name__,
            }
            path = Path(self.run_dir) / "no_detailed_guidance.json"
            if path.exists() and json.loads(path.read_text()) != record:
                raise ValueError("No Detailed Guidance resume changes the frozen condition")
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            for name in ("mixed_condition.json", "tool_routing.json"):
                routing_path = Path(self.run_dir) / name
                if routing_path.is_file():
                    inherited = json.loads(routing_path.read_text())
                    routing_path.write_text(json.dumps({
                        **inherited, "variant": VARIANT, "controller_feedback_mode": MODE,
                        "detailed_independent_critic_guidance_visible": False,
                        "independent_critic_executed": True,
                        "internal_critic_candidate_selection": "unchanged",
                        "inherited_mixed_configuration": inherited,
                    }, ensure_ascii=False, indent=2) + "\n")

        def _feedback(self, value):
            view = controller_view(value)
            state = getattr(getattr(self, "backend", None), "state", None)
            literals = _detail_literals(getattr(state, "critic_reports", []) or [])
            payload = getattr(self, "input_payload", {}) or {}
            source_prompt = str((payload.get("source_first_provenance") or {}).get("prompt")
                                or payload.get("prompt") or payload.get("figure_description") or "")
            def clean(item):
                if isinstance(item, list):
                    return [clean(v) for v in item]
                if isinstance(item, dict):
                    return {k: deepcopy(v) if k in {"diagnostics", "scene", "contract",
                        "task_specification", "authoritative_assembly_contract", "scientific_prompt"}
                        else clean(v) for k, v in item.items()}
                if not isinstance(item, str) or item.startswith("data:image/"):
                    return item
                # Entire tool JSON is projected structurally before any
                # free-text fallback. Ordinary message prose is left intact.
                try:
                    decoded = json.loads(item)
                except (ValueError, TypeError):
                    decoded = None
                if isinstance(decoded, (dict, list)):
                    return json.dumps(clean(controller_view(decoded)), ensure_ascii=False)
                # A reviewer may quote the task verbatim. Withholding its
                # *judgment* must never delete that original task from history.
                protected_prompt = len(source_prompt) >= 12 and source_prompt in item
                if protected_prompt:
                    item = item.replace(source_prompt, "\x00ORIGINAL_TASK_AUTHORITY\x00")
                for literal in literals:
                    item = item.replace(literal, "[independent reviewer detail withheld]")
                    escaped = json.dumps(literal, ensure_ascii=False)[1:-1]
                    if escaped != literal:
                        item = item.replace(escaped, "[independent reviewer detail withheld]")
                if protected_prompt:
                    item = item.replace("\x00ORIGINAL_TASK_AUTHORITY\x00", source_prompt)
                return item
            return clean(view)

        def _state_summary(self):
            return self._feedback(super()._state_summary())

        def _repair_progress(self):
            return PublicRepairProgress(self.run_dir, self.backend.state)

        def _evolution_failures(self):
            # Do not let withheld semantic categories select a more helpful
            # advisory prompt. Region addresses are retained for inspection;
            # actual eligibility and scope still use the private report.
            state = self.backend.state
            latest = state.critic_reports[-1] if state.critic_reports else {}
            regions = {str(row["region_id"]) for row in target_ids(latest.get("failing_regions", []))
                       if row.get("region_id")}
            codes = {str(row["code"]) for row in (state.diagnostics or {}).get("issues", [])
                     if isinstance(row, dict) and row.get("severity") == "error" and row.get("code")}
            return sorted(codes), sorted(regions)

        def _stage_prompt(self):
            prompt = super()._stage_prompt()
            prompt = prompt.replace(
                "Use the latest critic's failure_level. For scene errors patch/rebuild atoms; "
                "for contract errors replace only that parent region assembly.",
                "Choose the correction from the current image and machine diagnostics; "
                "only the supplied target regions/components may change.")
            prompt = prompt.replace("exact issue and element IDs", "target region/component and exact element IDs")
            return self._feedback(prompt) + "\n\n" + GUIDANCE

        def _evolution_request_context(self, tools):
            context, tools = super()._evolution_request_context(tools)
            return self._feedback(context), self._feedback(tools)

        def _tool_defs(self):
            definitions = super()._tool_defs()
            tool_type = mixed_runtime.load_mixed().base.mixed.v3.ToolDef
            if "read_repair_context" in definitions:
                tool = definitions["read_repair_context"]
                definitions[tool.name] = tool_type(tool.name,
                    "Read consecutive bounded pages of target IDs, deterministic diagnostics, "
                    "and exact scene/contract fields. Independent reviewer explanations and edit "
                    "suggestions are withheld. Each call advances; concatenate the JSON fragments.",
                    tool.schema, tool.handler, tool.read_only)
            return definitions

        def _execute_call(self, tool, call_id, arguments):
            result, images = super()._execute_call(tool, call_id, arguments)
            return self._feedback(result), images

        def _execute_call_uncontrolled(self, tool, call_id, arguments):
            result, images = super()._execute_call_uncontrolled(tool, call_id, arguments)
            return self._feedback(result), images

        def _compact_tool_result(self, call_id, result):
            return self._feedback(super()._compact_tool_result(call_id, self._feedback(result)))

        def _write_memory(self):
            memory = self._feedback(super()._write_memory())
            self.memory_path.write_text(json.dumps(memory, ensure_ascii=False, indent=2) + "\n")
            return memory

        def _rotate_context(self, reason):
            result = super()._rotate_context(reason)
            self.messages = self._feedback(self.messages)
            return result

        def _persist_messages(self):
            self.messages = self._feedback(self.messages)
            return super()._persist_messages()

        def _request(self, tools):
            # Final controller-only entry. The independent review session does
            # not use this method and continues to see the complete evidence.
            self.messages = self._feedback(self.messages)
            return super()._request(self._feedback(tools))

    NoDetailedGuidanceHarness.__name__ = "NoDetailedGuidanceMixedHarness"
    return NoDetailedGuidanceHarness
