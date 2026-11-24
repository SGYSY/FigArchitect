from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scientific_fig_agent.automation.adaptive_sketch_v6 import SketchGateRejected, select_prompt_sketch
from scientific_fig_agent.automation.delivery_v7 import package_best_available
from scientific_fig_agent.automation.execution_limits import (
    ExecutionLimits,
    claim_resume,
    select_v6_profile,
)
from scientific_fig_agent.automation.fidelity_guard_v7 import (
    FidelityAudit,
    audit_scene,
    repair_scene,
    write_audit,
)
from scientific_fig_agent.automation.sol_figure_agent_v6 import CostAwareFigureHarness


ROOT = Path(__file__).resolve().parents[1]


V7_RUNTIME_GUIDANCE = r"""
V7 LOCAL FIDELITY RUNTIME
- Every connector must state arrow=true or arrow=false. Use true only for a semantic directional relation; axes,
  grid lines, brackets, borders and plot curves are false. Never use a plain line to stand in for an intended arrow.
- Preserve every important label as native text. Before acceptance, compare exact SceneSpec wording with the rendered
  SVG and check real glyph extents against the smallest containing component, not only the declared text bbox.
- Deterministic text refit and marker materialization run before the visual critic. They may change only the failing
  text slot or marker definition; they may not change top-level regions, component identity, or connector topology.
- If deterministic local repair cannot clear a blocking fidelity issue, route only the smallest failing parent to the
  strong model. Passed parent regions remain locked.
"""


class FidelityRoutedFigureHarness(CostAwareFigureHarness):
    """V7 adds exact text and semantic-edge gates to the V6 routed harness.

    V5 and V6 remain frozen experiment baselines. V7 keeps Terra as the ordinary
    builder, uses deterministic geometry/fidelity checks first, and spends Sol
    only when the smallest failing parent cannot be repaired mechanically.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.fidelity_root = self.run_dir / "fidelity_v7"
        self._latest_fidelity_audit: FidelityAudit | None = None
        self._latest_fidelity_repair_actions: list[dict[str, Any]] = []
        manifest = json.loads(self.routing_path.read_text(encoding="utf-8"))
        manifest.update({
            "schema": "scientific_figure_model_routing/v7",
            "v7_fidelity_gate": {
                "critical_text_ledger": True,
                "semantic_edge_ledger": True,
                "deterministic_local_repair_first": True,
                "strong_escalation": "unresolved smallest parent only",
            },
            "v6_preserved": True,
        })
        self.routing_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def _audit_current_render(self, suffix: str) -> FidelityAudit:
        audit = audit_scene(self.run_dir / "scene.json", self.run_dir / "final.svg")
        output = self.fidelity_root / f"revision_{self.backend.state.revision:03d}" / suffix
        write_audit(audit, output)
        self._latest_fidelity_audit = audit
        return audit

    def _run_v7_fidelity_guard(self) -> dict[str, Any]:
        before = self._audit_current_render("before")
        actions: list[dict[str, Any]] = []
        if before.hard_issues:
            repaired, actions = repair_scene(before)
            if repaired != self.backend.state.scene:
                repaired = self.backend._normalize_scene(repaired)
                errors = self.backend._validate_scene(repaired)
                if errors:
                    return {
                        "ok": False,
                        "stage": "deterministic_local_repair_validation",
                        "errors": errors[:40],
                        "fidelity": before.report(),
                    }
                self.backend.state.scene = repaired
                self.backend.state.revision += 1
                self.backend._invalidate_render_state()
                (self.run_dir / "scene.json").write_text(
                    json.dumps(repaired, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                rerender = self.backend._render_scene({})
                if rerender.get("ok") is not True:
                    return {"ok": False, "stage": "deterministic_local_rerender", "render": rerender}
        after = self._audit_current_render("after")
        self._latest_fidelity_repair_actions = actions
        action_path = self.fidelity_root / f"revision_{self.backend.state.revision:03d}" / "repair_actions.json"
        action_path.parent.mkdir(parents=True, exist_ok=True)
        action_path.write_text(json.dumps(actions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {
            "ok": not after.hard_issues,
            "before_hard_issues": len(before.hard_issues),
            "after_hard_issues": len(after.hard_issues),
            "repair_actions": actions,
            "unresolved_parent_regions": after.report()["summary"]["affected_parent_regions"],
            "strong_model_required": bool(after.hard_issues),
        }

    def _adaptive_diagnostics(self, args: dict[str, Any]) -> dict[str, Any]:
        result = super()._adaptive_diagnostics(args)
        if result.get("ok") is not True:
            return result
        audit = self._audit_current_render("diagnostics")
        report = self.backend.state.diagnostics or result
        for issue in audit.hard_issues:
            report.setdefault("issues", []).append({
                "severity": "error",
                "constraint_class": "invariant",
                "code": f"v7_{issue.get('code')}",
                "id": issue.get("element_id"),
                "region_id": issue.get("region_id"),
                "component_id": issue.get("component_id"),
                "repair_scope": issue.get("repair_scope"),
            })
        summary = report.setdefault("summary", {})
        summary["error_count"] = sum(item.get("severity") == "error" for item in report.get("issues", []))
        summary["warning_count"] = sum(item.get("severity") == "warning" for item in report.get("issues", []))
        summary["v7_fidelity_hard_issue_count"] = len(audit.hard_issues)
        report["passed"] = summary["error_count"] == 0
        self.backend.state.diagnostics = report
        diagnostics_path = self.run_dir / "diagnostics.json"
        diagnostics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"ok": True, **report}

    def _acceptance_structured_evidence(self) -> dict[str, Any]:
        evidence = super()._acceptance_structured_evidence()
        connectors = []
        for element in (self.backend.state.scene or {}).get("elements", []):
            if not isinstance(element, dict) or element.get("type") != "connector":
                continue
            connectors.append({
                "id": element.get("id"),
                "region_id": element.get("region_id"),
                "component_id": element.get("component_id"),
                "semantic_concept": element.get("semantic_concept"),
                "points": element.get("points"),
                "arrow_explicit": "arrow" in element,
                "arrow": element.get("arrow") is True,
            })
        evidence["schema"] = "scientific_figure_acceptance_evidence/v7"
        evidence["native_connector_inventory"] = connectors
        evidence["fidelity_gate"] = (
            self._latest_fidelity_audit.report() if self._latest_fidelity_audit else None
        )
        (self.run_dir / "acceptance_evidence_v7.json").write_text(
            json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return evidence

    def _run_automatic_phase(self):  # type: ignore[override]
        if self._phase() != "render":
            return super()._run_automatic_phase()
        render = self.backend._render_scene({})
        if render.get("ok") is not True:
            return True, {
                "status": "incomplete_but_resumable",
                "reason": "automatic phase failed: render",
                "phase": self._phase(),
                "result": render,
            }
        fidelity = self._run_v7_fidelity_guard()
        diagnostics = self._adaptive_diagnostics({})
        result = {
            "ok": diagnostics.get("ok") is True,
            "render": render,
            "fidelity": fidelity,
            "diagnostics": diagnostics,
        }
        self._append_automatic_event("render", result, 0.0)
        self.backend.last_extra_images = []
        if self._phase() == "local_repair":
            self._rotate_context("V7 localized fidelity repair after automatic render")
        return True, None

    def _stage_prompt(self) -> str:
        return V7_RUNTIME_GUIDANCE + "\n" + super()._stage_prompt()

    def run(self) -> dict[str, Any]:
        result = super().run()
        result["delivery"] = package_best_available(self.run_dir, result)
        (self.run_dir / "v7_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the V7 fidelity-routed scientific figure harness")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--sketch", type=Path)
    parser.add_argument("--reference", action="append", default=[], type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-turns", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile", choices=["auto", *sorted(CostAwareFigureHarness.PROFILES)], default="auto")
    parser.add_argument("--controller-model", default="gpt-5.6-terra")
    parser.add_argument("--strong-model", default="gpt-5.6-sol")
    parser.add_argument("--image-model", default="gpt-image-2")
    parser.add_argument("--image-fallback-model", action="append", default=[])
    parser.add_argument(
        "--strict-image-backend",
        action="store_true",
        help="Disable product failover so image-backend ablations remain experimentally paired.",
    )
    parser.add_argument("--max-runtime-minutes", type=float)
    parser.add_argument("--max-model-calls", type=int, default=120)
    parser.add_argument("--max-resumes", type=int, default=1)
    args = parser.parse_args()

    payload = json.loads(args.input.resolve().read_text(encoding="utf-8"))
    limits = ExecutionLimits(max_model_calls=args.max_model_calls, max_resumes=args.max_resumes)
    runtime_minutes = args.max_runtime_minutes or limits.runtime_minutes(payload)
    selected_profile = select_v6_profile(payload) if args.profile == "auto" else args.profile
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output.resolve() if args.output else ROOT / "runs" / f"{stamp}_fidelity_harness_v7"
    resume_guard = claim_resume(output, resume=args.resume, max_resumes=args.max_resumes)
    if not resume_guard["allowed"]:
        result = {"status": "stopped_by_execution_guard", "reason": resume_guard["reason"], "run_dir": str(output)}
        output.mkdir(parents=True, exist_ok=True)
        (output / "v7_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    sketch = args.sketch.resolve() if args.sketch else None
    if sketch is None and str(payload.get("input_mode") or "prompt") == "prompt":
        # A resume must reuse the exact sketch selected by the first launch.
        # Regenerating it wastes an image call, can fail during a transient
        # provider outage, and would change the experimental input mid-run.
        durable_sketch = output / "sketch_preflight" / "selected_sketch.png"
        if args.resume and durable_sketch.is_file():
            sketch = durable_sketch
        else:
            fallbacks = list(args.image_fallback_model)
            if not fallbacks and not args.strict_image_backend:
                fallbacks = ["gpt-image-2", "gemini-3.1-flash-image-preview"]
            try:
                sketch = select_prompt_sketch(
                    payload=payload,
                    output_dir=output / "sketch_preflight",
                    controller_model=args.controller_model,
                    strong_model=args.strong_model,
                    image_model=args.image_model,
                    fallback_image_models=fallbacks,
                    allow_vector_fallback=not args.strict_image_backend,
                )
            except SketchGateRejected as exc:
                # A semantic/structural gate rejection must not leave a
                # benchmark or user job without an editable deliverable. The
                # generated candidates are already durable on disk; retain
                # the highest-ranked candidate from the gate report and let
                # the downstream SVG contract/critic decide what to repair.
                # This is a generic recovery path, not a case-specific rule.
                failure_path = output / "sketch_preflight" / "sketch_gate_failure_v6.json"
                failure = {}
                if failure_path.is_file():
                    try:
                        failure = json.loads(failure_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        failure = {}
                candidates = [
                    Path(value) for value in (failure.get("candidates") or [])
                    if Path(value).is_file() and Path(value).suffix.lower() == ".png"
                ]
                if not candidates:
                    candidates = sorted((output / "sketch_preflight").glob("sketch_candidate_*.png"))
                if candidates:
                    selected_index = 0
                    selection = failure.get("selection")
                    if isinstance(selection, dict):
                        try:
                            selected_index = int(selection.get("selected_index", 0))
                        except (TypeError, ValueError):
                            selected_index = 0
                    selected_index = max(0, min(selected_index, len(candidates) - 1))
                    sketch = candidates[selected_index]
                    durable_sketch.parent.mkdir(parents=True, exist_ok=True)
                    durable_sketch.write_bytes(sketch.read_bytes())
                    fallback = {
                        "schema": "v7_sketch_gate_fallback/v1",
                        "status": "accepted_for_downstream_repair",
                        "original_gate_error": str(exc),
                        "candidate_count": len(candidates),
                        "selected_index": selected_index,
                        "selected_candidate": str(sketch),
                        "policy": "preserve_best_candidate_and_continue_svg_assembly",
                    }
                    (output / "sketch_preflight" / "sketch_gate_fallback_v7.json").write_text(
                        json.dumps(fallback, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                else:
                    result = {
                        "status": "retry_queued",
                        "reason": "sketch_preflight_temporarily_unavailable",
                        "detail": f"{type(exc).__name__}: {exc}",
                        "run_dir": str(output),
                    }
                    result["delivery"] = package_best_available(output, result)
                    (output / "v7_result.json").write_text(
                        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    print(json.dumps(result, indent=2, ensure_ascii=False))
                    return
            except Exception as exc:
                result = {
                    "status": "retry_queued",
                    "reason": "sketch_preflight_temporarily_unavailable",
                    "detail": f"{type(exc).__name__}: {exc}",
                    "run_dir": str(output),
                }
                result["delivery"] = package_best_available(output, result)
                (output / "v7_result.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                print(json.dumps(result, indent=2, ensure_ascii=False))
                return
    result = FidelityRoutedFigureHarness(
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
