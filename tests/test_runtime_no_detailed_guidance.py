"""Offline boundary tests; these tests make no API calls or image generations."""
from __future__ import annotations

from collections import namedtuple
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest


from scientific_fig_agent._runtime import mixed_runtime as mixed, no_detailed_guidance as arm

ROOT = Path(mixed.__file__).resolve().parents[1]
Tool = namedtuple("Tool", "name description schema handler read_only")
FAKE_RUNTIME = SimpleNamespace(load_mixed=lambda: SimpleNamespace(
    base=SimpleNamespace(mixed=SimpleNamespace(v3=SimpleNamespace(ToolDef=Tool)))))
SENTINEL = "CRITIC_EXPLANATION_SENTINEL_DO_NOT_DELIVER"
ADVICE = "CRITIC_REPAIR_ADVICE_SENTINEL_DO_NOT_DELIVER"
SEMANTIC_CLASS = "CRITIC_SEMANTIC_CATEGORY_SENTINEL"
DIAG_TEXT = "deterministic text overlap: labels e1/e2 intersect by 6px"
PROMPT = "Draw the retained scientific input-output relation without changing its labels."


def report(revision=1, score=8):
    return {"accepted": False, "score": score, "_revision": revision,
        "review_mode": "single_source_conditioned_visual_semantic_acceptance",
        "critic_pass": revision,
        "summary": SENTINEL,
        "failing_regions": [{"region_id": "r1", "component_ids": ["c1"],
            "failure_level": "contract", "failure_types": [SEMANTIC_CLASS],
            "severity": "major", "evidence": SENTINEL, "repair_scope": ADVICE}],
        "visual_slot_reviews": [{"visual_slot_id": "slot1", "reason": SENTINEL}],
        "icon_pool_feedback": [{"rationale": ADVICE}],
        "svg_sha256": "a" * 64, "png_sha256": "b" * 64}


class FakeBase:
    """A small host with real durable RepairProgress and request boundaries."""
    MAX_MODEL_REPAIRS = 2
    MAX_CRITIC_PASSES = 3
    MUTATING_REPAIR_TOOLS = {"patch_scene", "compose_component", "replace_region_assembly"}

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.memory_path = self.run_dir / "session_memory.json"
        self.input_payload = {"prompt": PROMPT}
        self.backend = SimpleNamespace(state=SimpleNamespace(
            revision=1, critic_reports=[report()],
            diagnostics={"passed": False, "issues": [{"code": "text_overlap", "severity": "error",
                "component_id": "c1", "region_id": "r1", "message": DIAG_TEXT}]},
            scene={"regions": [{"id": "r1"}, {"id": "r2"}],
                "components": [{"id": "c1", "region_id": "r1"}, {"id": "c2", "region_id": "r2"}],
                "elements": [{"id": "e1", "region_id": "r1", "component_id": "c1",
                    "text": "Input"}, {"id": "e2", "region_id": "r2", "component_id": "c2"}]},
            contract={"regions": [{"id": "r1"}, {"id": "r2"}],
                "components": [{"id": "c1", "region_id": "r1"}, {"id": "c2", "region_id": "r2"}]},
            preview=self.run_dir / "final.png"))
        self.backend.state.preview.write_bytes(b"CURRENT_PIXELS_UNCHANGED")
        self.messages = [{"role": "user", "content": [{"type": "text", "text": PROMPT}]}]
        self.repairs = 0
        self.requests = []

    def _state_summary(self):
        return {"latest_critic": self.backend.state.critic_reports[-1],
            "diagnostics": self.backend.state.diagnostics,
            "scene": self.backend.state.scene, "contract": self.backend.state.contract}

    def _stage_prompt(self):
        return ("This is a bounded model repair. Use the latest critic's failure_level. "
                "For scene errors patch/rebuild atoms; for contract errors replace only that parent region assembly.")

    def _evolution_request_context(self, tools):
        failure_types, regions = self._evolution_failures()
        return json.dumps({"failure_types": failure_types, "regions": regions}), tools

    def _tool_defs(self):
        return {name: Tool(name, "raw critic issues" if name == "read_repair_context" else name,
            {"type": "object"}, lambda args: {"ok": True}, False)
            for name in ["read_repair_context", "read_repair_state", "patch_scene", "plot_chart", "repair_visual_assets"]}

    def _execute_call_uncontrolled(self, tool, call_id, arguments):
        return tool.handler(json.loads(arguments)), [("CURRENT RENDER", self.backend.state.preview)]

    def _execute_call(self, tool, call_id, arguments):
        return self._execute_call_uncontrolled(tool, call_id, arguments)

    def _compact_tool_result(self, call_id, result):
        return json.dumps(result, ensure_ascii=False)

    def _write_memory(self):
        memory = {"current_state": self._state_summary(), "task_specification": self.input_payload}
        self.memory_path.write_text(json.dumps(memory))
        return memory

    def _rotate_context(self, reason):
        progress = self._repair_progress()
        self.messages = [{"role": "user", "content": "SESSION MEMORY:\n" + json.dumps(self._write_memory())}]
        if progress.data["offset"]:
            self.messages.append({"role": "user", "content":
                "Previously delivered repair context:\n" + progress.raw[:progress.data["offset"]]})
        refresh = progress.data.get("state_refresh") or {}
        if refresh.get("offset"):
            self.messages.append({"role": "user", "content":
                json.dumps(refresh["packet"])[:refresh["offset"]]})

    def _persist_messages(self):
        (self.run_dir / "messages.json").write_text(json.dumps(self.messages))

    def _request(self, tools):
        context, tools = self._evolution_request_context(tools)
        value = {"messages": deepcopy(self.messages), "system": self._stage_prompt() + context,
            "tools": tools, "current_render": self.backend.state.preview.read_bytes().hex()}
        self.requests.append(value)
        return value

    def _source_critic(self):
        value = report(self.backend.state.revision, score=self.backend.state.revision + 6)
        self.backend.state.critic_reports.append(value)
        return {"ok": True, "report": value}

    def _best_exportable_candidate(self):
        return max(self.backend.state.critic_reports, key=lambda row: (row["score"], row["_revision"]))

    def repair(self, region):
        if self.repairs >= self.MAX_MODEL_REPAIRS:
            return {"ok": False, "reason": "budget"}
        if region not in {row["region_id"] for row in self.backend.state.critic_reports[-1]["failing_regions"]}:
            return {"ok": False, "reason": "scope"}
        self.repairs += 1
        self.backend.state.revision += 1
        return {"ok": True}


class NoDetailedGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cls = arm.build_harness(FakeBase, FAKE_RUNTIME)
        self.h = self.cls(run_dir=self.directory.name)
        self.private_before = deepcopy(self.h.backend.state.critic_reports)

    def assert_no_guidance(self, value):
        raw = json.dumps(value, ensure_ascii=False)
        for text in (SENTINEL, ADVICE, SEMANTIC_CLASS):
            self.assertNotIn(text, raw)

    def test_public_report_retains_only_scope_and_nondetailed_verdict(self):
        source = report()
        value = arm.public_report(source)
        self.assert_no_guidance(value)
        self.assertEqual(value["score"], 8)
        self.assertFalse(value["accepted"])
        self.assertEqual(value["failing_regions"], [{"region_id": "r1", "component_ids": ["c1"]}])
        self.assertEqual(source, report())
        self.assertNotIn("failure_level", value["failing_regions"][0])
        self.assertNotIn("severity", value["failing_regions"][0])

    def test_all_structured_report_aliases_and_diagnostics(self):
        source = {"latest_critic": report(), "report": report(), "critic_reports": [report()],
            "acceptance": report(), "remaining_issues": report()["failing_regions"],
            "diagnostics": self.h.backend.state.diagnostics}
        before = deepcopy(source)
        public = self.h._feedback(source)
        self.assert_no_guidance(public)
        self.assertEqual(source, before)
        self.assertEqual(public["diagnostics"], before["diagnostics"])

    def test_state_summary_keeps_current_scene_and_diagnostics(self):
        public = self.h._state_summary()
        self.assert_no_guidance(public)
        self.assertEqual(public["scene"], self.h.backend.state.scene)
        self.assertEqual(public["contract"], self.h.backend.state.contract)
        self.assertEqual(public["diagnostics"], self.h.backend.state.diagnostics)
        self.assertEqual(self.h.backend.state.critic_reports, self.private_before)

    def test_deterministic_tool_issues_are_not_erased(self):
        value = {"ok": True, "issues": deepcopy(self.h.backend.state.diagnostics["issues"])}
        self.assertEqual(self.h._feedback(value), value)

    def test_repair_pages_survive_restart_and_have_exact_ids_without_guidance(self):
        self.h.backend.state.scene["elements"][0]["text"] = "Exact science " * 2400
        fragments = []
        done = False
        count = 0
        while not done:
            page = self.h._repair_progress().read()
            self.assert_no_guidance(page)
            fragments.append(page["text"])
            done = page["complete"]
            count += 1
        self.assertGreater(count, 2)
        packet = json.loads("".join(fragments))
        self.assertEqual(packet["issues"], [{"region_id": "r1", "component_ids": ["c1"]}])
        self.assertEqual(packet["diagnostics"], self.h.backend.state.diagnostics)
        self.assertEqual([row["id"] for row in packet["scene"]["elements"]], ["e1"])
        self.assertFalse(self.h._repair_progress().read()["ok"])
        self.assertTrue(self.h._repair_progress().data["read_complete"])
        self.assertEqual(self.h.backend.state.critic_reports, self.private_before)

    def test_id_rejection_refresh_preserves_counters_and_public_packet(self):
        progress = self.h._repair_progress()
        progress.fail("patch_scene", {"ok": False, "error_code": "unknown_element_id", "element_id": "guessed"})
        progress.require_state_refresh(self.h.backend.state, ["r1"])
        page = self.h._repair_progress().read_state()
        self.assertTrue(page["complete"])
        self.assert_no_guidance(page)
        packet = json.loads(page["text"])
        self.assertEqual(packet["valid_element_ids"], ["e1"])
        self.assertEqual(packet["target_region_ids"], ["r1"])
        self.assertEqual(packet["diagnostics"], self.h.backend.state.diagnostics)
        next_progress = self.h._repair_progress()
        self.assertEqual(len(next_progress.data["failures"]), 1)
        self.assertTrue(next_progress.data["read_complete"])
        for _ in range(2):
            next_progress.fail("patch_scene", {"ok": False, "error_code": "unknown_element_id", "element_id": "guessed"})
        self.assertEqual(next_progress.data["blocked"]["reason"], "repeated_repair_rejection")

    def test_legacy_raw_cursor_is_rejected_instead_of_leaked(self):
        from scientific_fig_agent.automation.repair_progress import RepairProgress
        old = RepairProgress(self.h.run_dir, self.h.backend.state)
        old.read()
        with self.assertRaisesRegex(ValueError, "another condition"):
            self.h._repair_progress()

    def test_tool_result_and_compact_json_project_report(self):
        tool = Tool("request_visual_critic", "review", {}, lambda _: {"ok": True, "report": report()}, True)
        value, images = self.h._execute_call(tool, "call1", "{}")
        self.assert_no_guidance(value)
        compact = self.h._compact_tool_result("call1", value)
        self.assert_no_guidance(compact)
        self.assertEqual(images, [("CURRENT RENDER", self.h.backend.state.preview)])
        self.assertEqual(self.h.backend.state.critic_reports, self.private_before)

    def test_direct_uncontrolled_tool_boundary_also_projects(self):
        tool = Tool("inspect_state", "inspect", {}, lambda _: {"latest_critic": report()}, True)
        value, _ = self.h._execute_call_uncontrolled(tool, "call2", "{}")
        self.assert_no_guidance(value)

    def test_memory_and_context_rotation_never_reload_original_issues(self):
        progress = self.h._repair_progress()
        progress.read()
        progress = self.h._repair_progress()
        progress.require_state_refresh(self.h.backend.state, ["r1"])
        progress.read_state()
        self.h._rotate_context("test repair continuation")
        self.assert_no_guidance(self.h.messages)
        self.assert_no_guidance(self.h._write_memory())
        self.assert_no_guidance(self.h.memory_path.read_text())
        self.assertIn("r1", json.dumps(self.h.messages))
        self.assertEqual(self.h.backend.state.critic_reports, self.private_before)

    def test_outbound_request_with_tool_json_and_partial_history(self):
        self.h.messages += [{"role": "tool", "content": json.dumps({"report": report()})},
            {"role": "user", "content": 'Previously delivered: "evidence": "' + SENTINEL[:25] + SENTINEL[25:] + '"'},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,UNCHANGED"}}]}]
        request = self.h._request([])
        self.assert_no_guidance(request)
        self.assertIn(PROMPT, json.dumps(request))
        self.assertIn("data:image/png;base64,UNCHANGED", json.dumps(request))
        self.assertEqual(request["current_render"], b"CURRENT_PIXELS_UNCHANGED".hex())

    def test_persisted_continuation_messages_are_public(self):
        self.h.messages += [{"role": "tool", "content": json.dumps({"critic_reports": [report()]})}]
        self.h._persist_messages()
        self.assert_no_guidance((self.h.run_dir / "messages.json").read_text())

    def test_critic_class_does_not_select_semantic_evolution_advice(self):
        codes, regions = self.h._evolution_failures()
        self.assertEqual(codes, ["text_overlap"])
        self.assertEqual(regions, ["r1"])
        self.assertNotIn(SEMANTIC_CLASS, codes)

    def test_same_tools_and_two_repairs_and_internal_candidate_selection(self):
        self.assertEqual(set(self.h._tool_defs()), set(FakeBase._tool_defs(self.h)))
        self.assertEqual(self.h.MAX_MODEL_REPAIRS, 2)
        self.assertEqual(self.h.MAX_CRITIC_PASSES, 3)
        self.assertFalse(self.h.repair("r2")["ok"])
        self.assertTrue(self.h.repair("r1")["ok"])
        self.h._source_critic()
        self.assertTrue(self.h.repair("r1")["ok"])
        self.h._source_critic()
        self.assertFalse(self.h.repair("r1")["ok"])
        selected = self.h._best_exportable_candidate()
        self.assertEqual(selected["_revision"], 3)
        self.assertEqual(selected["score"], 9)
        self.assertEqual(selected["summary"], SENTINEL)
        self.assertEqual(self.h._source_critic.__func__, FakeBase._source_critic)
        self.assertEqual(self.h._best_exportable_candidate.__func__, FakeBase._best_exportable_candidate)

    def test_original_scientific_task_is_not_redacted_when_quoted_by_critic(self):
        self.h.backend.state.critic_reports[-1]["summary"] = PROMPT
        self.h.messages = [{"role": "user", "content": "ORIGINAL SCIENTIFIC PROMPT:\n" + PROMPT}]
        self.assertIn(PROMPT, json.dumps(self.h._request([])))

    def test_original_reports_and_source_file_bytes_remain_private_unchanged(self):
        private_file = self.h.run_dir / "source_critic_r1.json"
        private_file.write_text(json.dumps(report()))
        before = private_file.read_bytes()
        self.h._state_summary(); self.h._write_memory(); self.h._request([])
        self.assertEqual(private_file.read_bytes(), before)
        self.assertIn(SENTINEL, private_file.read_text())
        self.assertEqual(self.h.backend.state.critic_reports, self.private_before)


class FrozenFullCompatibilityTests(unittest.TestCase):
    def test_actual_full_methods_and_ceilings_are_inherited_without_modification(self):
        paths = [ROOT / "automation/sol_figure_agent_v10.py", ROOT / "automation/sol_figure_agent_v3.py",
                 Path(mixed.__file__)]
        before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        base = mixed.harness_class("full")
        derived = arm.build_harness(base, mixed)
        self.assertEqual((derived.MAX_MODEL_REPAIRS, derived.MAX_CRITIC_PASSES), (2, 3))
        self.assertEqual(derived.MUTATING_REPAIR_TOOLS, base.MUTATING_REPAIR_TOOLS)
        for name in ["_source_critic", "_model_repair_allowed", "_best_exportable_candidate",
                     "_bounded_handler", "_tracked_repair_handler", "_phase",
                     "_replace_region_assembly", "_repairable_visual_slot_ids"]:
            self.assertIs(getattr(derived, name), getattr(base, name), name)
        self.assertEqual({str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}, before)


if __name__ == "__main__":
    unittest.main()
