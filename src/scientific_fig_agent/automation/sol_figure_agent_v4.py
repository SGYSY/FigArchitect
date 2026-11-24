from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scientific_fig_agent.automation.sol_figure_agent_v3 import (
    NativeSolFigureHarness,
    ToolDef,
)


ROOT = Path(__file__).resolve().parents[1]


BLIND_VISUAL_CRITIC_SYSTEM = r"""
You are an independent publication visual verifier. Judge only what is visibly present in the supplied source sketch
and rasterized candidate images. You are not the implementer and cannot edit the figure. Do not assume that a numeric
layout target, an SVG declaration or a previous critic statement is correct. Inspect the actual pixels.

First check scientific topology and source fidelity. Then check hierarchy, containment, clipping, text readability,
foreground icon scale, whitespace balance, repeated-stage consistency, connector routing and native-looking charts.
Distinguish a real visible defect from a merely different but valid reconstruction. If a durable-best candidate is
provided, compare it directly with the current candidate and prefer the one that better preserves the source while
remaining readable and coherent. Do not prefer a candidate merely because it has more atoms.

Return only JSON:
{"accepted":boolean,"score":0..100,"preferred_candidate":"current"|"best"|"tie"|null,
"failing_regions":[{"region_id":string,"severity":"blocking"|"major"|"minor",
"failure_types":[string],"evidence":string,"repair_scope":string}],
"global_issues":[string],"source_fidelity_notes":[string],"reason":string}
"""


FINAL_ACCEPTANCE_SYSTEM = r"""
You are the independent final acceptance gate for an editable scientific figure. You did not implement the figure
and cannot modify it. Judge the authoritative source sketch, the final rasterized SVG and the supplied executable
invariant evidence. The hard gates are: correct scientific topology, no missing required state/branch, no clipping or
collision, valid connectors, native editable text/charts/connectors, and legibility at the displayed publication size.

Do not turn a model-estimated density range, whitespace preference, small stylistic difference, or advisory font-size
warning into a blocking failure unless the defect is actually visible and materially harms scientific communication.
Do not fail a coherent reconstruction merely because it is less ornate than the sketch. Conversely, do not let a high
visual score hide a real missing branch, rasterized label, overlap or unreadable primary text.

Return only JSON:
{"accepted":boolean,"semantic_fidelity":0..100,"visual_quality":0..100,"editability":0..100,
"blocking_regions":[{"region_id":string,"failure_types":[string],"evidence":string,"repair_scope":string}],
"blocking_reasons":[string],"non_blocking_suggestions":[string],"reason":string}
"""


V4_RUNTIME_GUIDANCE = """
V4 ADAPTIVE RUNTIME
- The source sketch and the freshly rasterized candidate are current evidence. Old memory, density guesses and old
  critic conclusions may be stale and must not override current pixels.
- Treat topology, editability, containment, clipping and connector validity as invariants. Treat density, whitespace,
  component scale and alignment targets as revisable preferences unless a visible failure independently confirms them.
- Before repeating atomic patches, ask whether the constraint, component box or tool capability is wrong. Use
  revise_constraints, reflow_components or request_capability instead of forcing atoms into an unsuitable old plan.
- Every mutation is a candidate experiment. Preserve first-level regions and cross-region topology, render it, inspect
  it, and compare it with the durable best. A scalar score alone is insufficient evidence for rollback.
- Do not introduce rules, coordinates or thresholds tied to a named case or scientific topic.
"""


class AdaptiveSolFigureHarness(NativeSolFigureHarness):
    """V4 runtime layer: revisable constraints, component reflow and blind verification.

    V3 remains importable and unchanged as the reproducible baseline. This class adds general agent-runtime
    capabilities without introducing a layout rule for any individual figure.
    """

    SOFT_DIAGNOSTIC_CODES = {
        "component_density_out_of_target",
        "alignment_group_violation",
        "scale_group_violation",
        "text_below_body_minimum",
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.constraint_path = self.run_dir / "constraint_ledger.json"
        self.constraint_history_path = self.run_dir / "constraint_history.jsonl"
        self.capability_path = self.run_dir / "capability_requests.json"
        acceptance = self.backend.state.acceptance
        stale_reason = None
        if kwargs.get("resume") and acceptance and self.backend.state.exported:
            if acceptance.get("review_mode") != "hard_invariants_plus_pixels":
                stale_reason = "legacy_policy"
            elif acceptance.get("artifact_fingerprint") != self._artifact_fingerprint():
                stale_reason = "exported_artifacts_changed"
        if (
            stale_reason
            and self.backend.state.diagnostics
            and self.backend.state.diagnostics.get("passed") is True
        ):
            # Acceptance policy is part of the harness version. Preserve the
            # old verdict as evidence. The verdict is also tied to the exact
            # exported bytes: a compiler-only fix must be reviewed again even
            # when the SceneSpec revision itself did not change.
            legacy_path = self.run_dir / f"acceptance_stale_{stale_reason}.json"
            legacy_path.write_text(
                json.dumps(acceptance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            self.backend.state.acceptance = None
            self.backend.state.save_state()
        self._reconcile_durable_best()
        self._refresh_constraint_ledger()

    def _artifact_fingerprint(self) -> dict[str, dict[str, Any] | None]:
        result: dict[str, dict[str, Any] | None] = {}
        for filename in ("final.svg", "final.png", "final.pptx", "final_ppt.png"):
            path = self.run_dir / filename
            result[filename] = self._file_fingerprint(path)
        return result

    @staticmethod
    def _file_fingerprint(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        payload = path.read_bytes()
        return {"sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}

    def _reconcile_durable_best(self) -> None:
        """Recover the best *complete* accepted snapshot after interruption.

        A critic record without its matching scene/render files is not a
        candidate. Likewise, a visually accepted snapshot with failing hard
        diagnostics cannot be the durable rollback target.
        """
        eligible: list[tuple[float, int]] = []
        candidates = self.run_dir / "candidates"
        state = self.backend.state
        current = candidates / f"revision_{state.revision:03d}"
        current_render_complete = all(
            (current / filename).is_file() for filename in ("scene.json", "final.svg", "final.png")
        )
        state_changed = False
        if state.revision > 0 and not current_render_complete:
            # The root-level final.* files may belong to the preceding
            # revision. Require the per-revision snapshot as provenance before
            # treating those pixels as the current observation.
            state.preview = None
            state.acceptance = None
            state.exported = False
            state.critic_reports = [
                item for item in state.critic_reports
                if int(item.get("_revision") or -1) != state.revision
            ]
            state_changed = True
        current_reports = [
            item for item in state.critic_reports
            if int(item.get("_revision") or -1) == state.revision
        ]
        current_report = current_reports[-1] if current_reports else None
        current_preview_fingerprint = self._file_fingerprint(current / "final.png")
        if (
            current_render_complete
            and current_report
            and current_report.get("render_fingerprint") != current_preview_fingerprint
        ):
            # Critic evidence is meaningful only for the exact pixels it saw.
            # Archive stale/legacy evidence and reopen the visual-review phase.
            (self.run_dir / f"visual_critic_stale_render_r{state.revision}.json").write_text(
                json.dumps(current_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            state.critic_reports = [
                item for item in state.critic_reports
                if int(item.get("_revision") or -1) != state.revision
            ]
            state.acceptance = None
            state_changed = True
        for directory in candidates.glob("revision_*") if candidates.is_dir() else []:
            try:
                revision = int(directory.name.rsplit("_", 1)[-1])
                critic = json.loads((directory / "visual_critic.json").read_text(encoding="utf-8"))
                diagnostics = json.loads((directory / "diagnostics.json").read_text(encoding="utf-8"))
            except (ValueError, OSError, json.JSONDecodeError):
                continue
            required = ("scene.json", "final.svg", "final.png")
            if not all((directory / filename).is_file() for filename in required):
                continue
            if critic.get("accepted") is True and diagnostics.get("passed") is True:
                eligible.append((float(critic.get("score") or 0), revision))
        if not eligible:
            return
        score, revision = max(eligible)
        if state.best_revision != revision or float(state.best_score) != score:
            state.best_revision = revision
            state.best_score = score
            (self.run_dir / "best_candidate.json").write_text(
                json.dumps({
                    "revision": revision,
                    "score": score,
                    "accepted": True,
                    "selection_basis": "complete_snapshot_with_passing_hard_diagnostics",
                }, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            state_changed = True
        if state_changed:
            state.save_state()

    def _load_constraint_ledger(self) -> dict[str, Any]:
        if self.constraint_path.is_file():
            try:
                value = json.loads(self.constraint_path.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    return value
            except (OSError, json.JSONDecodeError):
                pass
        return {"schema": "scientific_figure_constraint_ledger/v1", "revision": 0, "constraints": []}

    def _save_constraint_ledger(self, ledger: dict[str, Any]) -> None:
        self.constraint_path.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _refresh_constraint_ledger(self) -> dict[str, Any]:
        ledger = self._load_constraint_ledger()
        existing = {
            str(item.get("id")): item
            for item in ledger.get("constraints", [])
            if isinstance(item, dict) and item.get("id")
        }
        defaults = [
            {
                "id": "invariant:scientific_topology",
                "class": "invariant",
                "status": "active",
                "provenance": "user_prompt_and_source_sketch",
                "description": "Preserve scientific reading order, branches and cross-region relations.",
            },
            {
                "id": "invariant:native_editability",
                "class": "invariant",
                "status": "active",
                "provenance": "user_requirement",
                "description": "Visible text, charts and connectors remain native editable elements.",
            },
            {
                "id": "invariant:geometry_safety",
                "class": "invariant",
                "status": "active",
                "provenance": "renderer",
                "description": "No clipping, invalid containment, text collision or invalid connector geometry.",
            },
            {
                "id": "revisable:component_geometry",
                "class": "revisable",
                "status": "active",
                "provenance": "layout_contract",
                "description": "Component boxes and internal rows/columns may be reflowed inside a failed parent region.",
            },
            {
                "id": "preference:visual_balance",
                "class": "preference",
                "status": "active",
                "provenance": "visual_design_prior",
                "description": "Whitespace, density, repeated scale and alignment are ranking signals, not hard truth.",
            },
        ]
        for item in defaults:
            existing.setdefault(item["id"], item)

        contract = self.backend.state.contract or {}
        layout = contract.get("layout_system") or {}
        density = layout.get("component_density_targets") or []
        if isinstance(density, dict):
            density = [{"component_id": key, "target": value} for key, value in density.items()]
        for item in density:
            if not isinstance(item, dict) or not item.get("component_id"):
                continue
            constraint_id = f"preference:density:{item['component_id']}"
            existing.setdefault(constraint_id, {
                "id": constraint_id,
                "class": "preference",
                "status": "active",
                "provenance": "model_estimated_layout_contract",
                "description": "Estimated occupied-area range; current raster evidence may revise it.",
                "parameters": {"target": item.get("target")},
            })
        ledger["constraints"] = list(existing.values())
        self._save_constraint_ledger(ledger)
        return ledger

    def _append_constraint_history(self, payload: dict[str, Any]) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "figure_revision": self.backend.state.revision,
            **payload,
        }
        with self.constraint_history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _revise_constraints(self, args: dict[str, Any]) -> dict[str, Any]:
        ledger = self._refresh_constraint_ledger()
        constraints = {
            str(item.get("id")): item
            for item in ledger.get("constraints", [])
            if isinstance(item, dict) and item.get("id")
        }
        changes: list[dict[str, Any]] = []
        for update in args.get("updates", []):
            if not isinstance(update, dict):
                continue
            constraint_id = str(update.get("constraint_id") or "")
            current = constraints.get(constraint_id)
            if not current:
                return {"ok": False, "error": f"unknown constraint: {constraint_id}"}
            if current.get("class") == "invariant":
                return {
                    "ok": False,
                    "error": f"invariant cannot be revised by this tool: {constraint_id}",
                    "required_action": "repair the figure or request an explicit capability",
                }
            reason = str(update.get("reason") or "").strip()
            evidence = str(update.get("evidence") or "").strip()
            if not reason or not evidence:
                return {"ok": False, "error": "every revision requires reason and current visual/tool evidence"}
            before = json.loads(json.dumps(current))
            action = str(update.get("action") or "")
            if action == "disable":
                current["status"] = "disabled"
            elif action == "soften":
                current["class"] = "preference"
                current["status"] = "active"
            elif action == "update":
                current["status"] = "active"
                if isinstance(update.get("parameters"), dict):
                    current["parameters"] = update["parameters"]
            else:
                return {"ok": False, "error": f"unsupported revision action: {action}"}
            current["last_reason"] = reason
            current["last_evidence"] = evidence
            current["updated_at_revision"] = self.backend.state.revision
            changes.append({"constraint_id": constraint_id, "before": before, "after": current})
        if not changes:
            return {"ok": False, "error": "no constraint updates supplied"}
        ledger["revision"] = int(ledger.get("revision") or 0) + 1
        ledger["constraints"] = list(constraints.values())
        self._save_constraint_ledger(ledger)
        self._append_constraint_history({"type": "constraint_revision", "changes": changes})
        return {"ok": True, "ledger_revision": ledger["revision"], "changes": changes}

    def _adaptive_diagnostics(self, _: dict[str, Any]) -> dict[str, Any]:
        result = self.backend._run_diagnostics({})
        if result.get("ok") is not True or not self.backend.state.diagnostics:
            return result
        report = self.backend.state.diagnostics
        report, reclassified = self._reclassify_diagnostic_report(report)
        summary = report.setdefault("summary", {})
        diagnostics_path = self.run_dir / "diagnostics.json"
        diagnostics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        candidate = self.run_dir / "candidates" / f"revision_{self.backend.state.revision:03d}"
        candidate.mkdir(parents=True, exist_ok=True)
        shutil.copy2(diagnostics_path, candidate / "diagnostics.json")
        self.backend.state.diagnostics = report
        self._append_constraint_history({
            "type": "diagnostic_reconciliation",
            "reclassified": reclassified,
            "hard_error_count": summary["error_count"],
        })
        return {"ok": True, **report}

    @classmethod
    def _reclassify_diagnostic_report(
        cls,
        report: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Separate executable invariants from model-estimated layout preferences."""
        reclassified = []
        for issue in report.get("issues", []):
            if not isinstance(issue, dict):
                continue
            code = str(issue.get("code") or "")
            if code in cls.SOFT_DIAGNOSTIC_CODES:
                previous = issue.get("severity")
                issue["severity"] = "warning"
                issue["constraint_class"] = "preference"
                if previous != "warning":
                    reclassified.append({"code": code, "id": issue.get("id") or issue.get("component_id")})
            else:
                issue["constraint_class"] = "invariant" if issue.get("severity") == "error" else "revisable"
        summary = report.setdefault("summary", {})
        summary["warning_count"] = sum(1 for item in report.get("issues", []) if item.get("severity") == "warning")
        summary["error_count"] = sum(1 for item in report.get("issues", []) if item.get("severity") == "error")
        summary["soft_signal_count"] = sum(
            1 for item in report.get("issues", []) if item.get("constraint_class") == "preference"
        )
        report["passed"] = summary["error_count"] == 0
        report["reclassified_by_v4"] = reclassified
        return report, reclassified

    @staticmethod
    def _inside(inner: list[float], outer: list[float], tolerance: float = 1.0) -> bool:
        ix, iy, iw, ih = inner
        ox, oy, ow, oh = outer
        return (
            ix >= ox - tolerance and iy >= oy - tolerance
            and ix + iw <= ox + ow + tolerance and iy + ih <= oy + oh + tolerance
        )

    @staticmethod
    def _transform_element(
        item: dict[str, Any],
        old_box: list[float],
        new_box: list[float],
    ) -> dict[str, Any]:
        value = json.loads(json.dumps(item))
        ox, oy, ow, oh = old_box
        nx, ny, nw, nh = new_box
        sx = nw / ow
        sy = nh / oh
        scale = min(sx, sy)

        def tx(x: float) -> float:
            return nx + (x - ox) * sx

        def ty(y: float) -> float:
            return ny + (y - oy) * sy

        if all(key in value for key in ("x", "y")):
            value["x"] = tx(float(value["x"]))
            value["y"] = ty(float(value["y"]))
        if "w" in value:
            value["w"] = float(value["w"]) * sx
        if "h" in value:
            value["h"] = float(value["h"]) * sy
        if isinstance(value.get("points"), list):
            value["points"] = [
                [tx(float(point[0])), ty(float(point[1]))]
                for point in value["points"]
                if isinstance(point, list) and len(point) == 2
            ]
        if value.get("type") == "text":
            if "fontSize" in value:
                value["fontSize"] = max(9.0, float(value["fontSize"]) * scale)
            if "lineHeight" in value:
                value["lineHeight"] = max(9.0, float(value["lineHeight"]) * scale)
        if value.get("type") == "tokenRow":
            if "size" in value:
                value["size"] = max(2.0, float(value["size"]) * scale)
            if "gap" in value:
                value["gap"] = max(0.0, float(value["gap"]) * sx)
        if "strokeWidth" in value:
            value["strokeWidth"] = max(0.5, float(value["strokeWidth"]) * scale)
        return value

    def _reflow_components(self, args: dict[str, Any]) -> dict[str, Any]:
        state = self.backend.state
        if not state.scene or not state.contract or not state.critic_reports:
            return {"ok": False, "error": "scene, contract and current visual critic are required"}
        latest = state.critic_reports[-1]
        if int(latest.get("_revision") or -1) != state.revision:
            return {"ok": False, "error": "render and visually inspect the current revision before reflow"}
        failing = {
            str(item.get("region_id"))
            for item in latest.get("failing_regions", [])
            if isinstance(item, dict)
        }
        targets = {str(value) for value in args.get("target_region_ids", [])}
        if not targets or not targets <= failing:
            return {"ok": False, "error": "reflow targets must be current critic-named failing regions", "failing_regions": sorted(failing)}

        contract = json.loads(json.dumps(state.contract))
        scene = json.loads(json.dumps(state.scene))
        regions = {str(item.get("id")): item for item in contract.get("regions", []) if isinstance(item, dict)}
        contract_components = {
            str(item.get("id")): item for item in contract.get("components", []) if isinstance(item, dict)
        }
        scene_components = {
            str(item.get("id")): item for item in scene.get("components", []) if isinstance(item, dict)
        }
        changes = []
        for transform in args.get("transforms", []):
            if not isinstance(transform, dict):
                continue
            component_id = str(transform.get("component_id") or "")
            component = contract_components.get(component_id)
            scene_component = scene_components.get(component_id)
            if not component or not scene_component:
                return {"ok": False, "error": f"unknown component: {component_id}"}
            region_id = str(component.get("region_id") or "")
            if region_id not in targets:
                return {"ok": False, "error": f"component is outside requested failing regions: {component_id}"}
            old_box = [float(value) for value in component.get("bbox", [])]
            new_raw = transform.get("bbox")
            if len(old_box) != 4 or not isinstance(new_raw, list) or len(new_raw) != 4:
                return {"ok": False, "error": f"invalid old/new bbox for {component_id}"}
            new_box = [float(value) for value in new_raw]
            if new_box[2] <= 0 or new_box[3] <= 0:
                return {"ok": False, "error": f"non-positive bbox for {component_id}"}
            region_box = [float(value) for value in regions[region_id].get("bbox", [])]
            if len(region_box) != 4 or not self._inside(new_box, region_box):
                return {"ok": False, "error": f"new bbox escapes parent region for {component_id}"}
            component["bbox"] = new_box
            scene_component["bbox"] = new_box
            for index, element in enumerate(scene.get("elements", [])):
                if str(element.get("component_id")) != component_id:
                    continue
                if str(element.get("layout_role") or "") == "cross_region_connector":
                    continue
                scene["elements"][index] = self._transform_element(element, old_box, new_box)
            changes.append({"component_id": component_id, "old_bbox": old_box, "new_bbox": new_box})
        if not changes:
            return {"ok": False, "error": "no component transforms supplied"}

        original_contract = state.contract
        state.contract = contract
        scene = self.backend._normalize_scene(scene)
        errors = self.backend._validate_scene(scene)
        if errors:
            state.contract = original_contract
            return {"ok": False, "errors": errors[:40]}
        state.scene = scene
        state.revision += 1
        self.backend._invalidate_render_state()
        (self.run_dir / "figure_contract.json").write_text(
            json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (self.run_dir / "scene.json").write_text(
            json.dumps(scene, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        self._append_constraint_history({"type": "component_reflow", "changes": changes})
        return {"ok": True, "revision": state.revision, "changes": changes}

    def _request_capability(self, args: dict[str, Any]) -> dict[str, Any]:
        records = []
        if self.capability_path.is_file():
            try:
                value = json.loads(self.capability_path.read_text(encoding="utf-8"))
                if isinstance(value, list):
                    records = value
            except (OSError, json.JSONDecodeError):
                pass
        record = {
            "id": f"capability_{len(records) + 1:03d}",
            "time": datetime.now(timezone.utc).isoformat(),
            "figure_revision": self.backend.state.revision,
            "component_type": str(args.get("component_type") or ""),
            "missing_capability": str(args.get("missing_capability") or ""),
            "evidence": str(args.get("evidence") or ""),
            "fallback": str(args.get("safe_fallback") or "preserve current best candidate"),
            "status": "requested",
        }
        if not record["component_type"] or not record["missing_capability"] or not record["evidence"]:
            return {"ok": False, "error": "component_type, missing_capability and evidence are required"}
        records.append(record)
        self.capability_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {
            "ok": True,
            "request": record,
            "instruction": "Do not approximate repeatedly. Preserve the best candidate or use an existing safe native primitive.",
        }

    def _repair_with_hard_gate_priority(self, handler: Any, args: dict[str, Any]) -> dict[str, Any]:
        """Allow localized repair when pixels pass but an executable invariant still fails.

        The V3 backend freezes mutation after visual acceptance. V4 keeps that protection when all hard checks pass,
        but a visual PASS cannot suppress a current containment/overlap/connector error. The critic record itself is
        preserved; only the legacy handler's transient permission check is bypassed.
        """
        state = self.backend.state
        latest = state.critic_reports[-1] if state.critic_reports else None
        hard_failure = bool(state.diagnostics and state.diagnostics.get("passed") is not True)
        acceptance_failure = bool(
            state.acceptance
            and state.acceptance.get("_revision") == state.revision
            and state.acceptance.get("accepted") is not True
        )
        if not latest or latest.get("accepted") is not True or not (hard_failure or acceptance_failure):
            return handler(args)
        accepted = latest.get("accepted")
        latest["accepted"] = False
        try:
            result = handler(args)
        finally:
            latest["accepted"] = accepted
        if result.get("ok") is True:
            result["hard_gate_override"] = {
                "reason": (
                    "current executable invariant failed despite visual acceptance"
                    if hard_failure else "independent final acceptance found a localized blocking defect"
                ),
                "critic_revision": latest.get("_revision"),
            }
        return result

    def _patch_scene_adaptive(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._repair_with_hard_gate_priority(self.backend._patch_scene, args)

    def _rebuild_components_adaptive(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._repair_with_hard_gate_priority(self.backend._rebuild_components, args)

    def _blind_visual_critic(self, _: dict[str, Any]) -> dict[str, Any]:
        state = self.backend.state
        if not state.preview or not state.contract:
            return {"ok": False, "error": "render and contract are required"}
        reviewer = self.backend._new_review_session(BLIND_VISUAL_CRITIC_SYSTEM)
        regions = [
            {key: item.get(key) for key in ("id", "label", "role", "bbox")}
            for item in state.contract.get("regions", []) if isinstance(item, dict)
        ]
        text = (
            "USER FIGURE REQUEST:\n" + state.prompt
            + "\nREGION IDS FOR LOCALIZED REPORTING:\n" + json.dumps(regions, ensure_ascii=False)
            + "\nJudge visible evidence only. No deterministic diagnostics are supplied in this pass."
        )
        images: list[tuple[str, Path]] = []
        source = self._source_observation_path()
        if source:
            images.append((self._source_observation_label(), source))
        images.append(("CURRENT CANDIDATE", state.preview))
        best_path = None
        if state.best_revision is not None and int(state.best_revision) != state.revision:
            candidate = self.run_dir / "candidates" / f"revision_{int(state.best_revision):03d}" / "final.png"
            if candidate.is_file():
                best_path = candidate
                images.append(("DURABLE BEST CANDIDATE", candidate))
        montage = self.backend._region_montage()
        if montage:
            images.append(("SOURCE VERSUS CURRENT BY REGION", montage))
        report = reviewer.ask(text, images, stage=f"v4.blind_visual_critic_r{state.revision}")
        report["_revision"] = state.revision
        report["review_mode"] = "blind_pixels_first"
        report["render_fingerprint"] = self._file_fingerprint(state.preview)
        # Reconcile only after the pixels-first review. This preserves critic
        # independence while still making hard executable failures actionable
        # by the localized repair tools.
        report["visual_failing_regions"] = json.loads(json.dumps(report.get("failing_regions") or []))
        component_regions = {
            str(item.get("id")): str(item.get("region_id"))
            for item in state.contract.get("components", []) if isinstance(item, dict)
        }
        reconciled = []
        named_regions = {
            str(item.get("region_id"))
            for item in report.get("failing_regions", []) if isinstance(item, dict)
        }
        for issue in (state.diagnostics or {}).get("issues", []):
            if not isinstance(issue, dict) or issue.get("severity") != "error":
                continue
            region_id = str(issue.get("region_id") or component_regions.get(str(issue.get("component_id") or "")) or "")
            if not region_id or region_id in named_regions:
                continue
            entry = {
                "region_id": region_id,
                "severity": "blocking",
                "failure_types": ["deterministic_geometry"],
                "evidence": f"Current executable diagnostic: {issue.get('code')}",
                "repair_scope": "Repair only the named component/element; preserve the parent region and topology.",
                "provenance": "post_blind_diagnostic_reconciliation",
            }
            report.setdefault("failing_regions", []).append(entry)
            named_regions.add(region_id)
            reconciled.append(entry)
        report["reconciled_diagnostic_regions"] = reconciled
        state.critic_reports.append(report)
        report_path = self.run_dir / f"visual_critic_r{state.revision}.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        candidate_dir = self.run_dir / "candidates" / f"revision_{state.revision:03d}"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report_path, candidate_dir / "visual_critic.json")

        preference = report.get("preferred_candidate")
        score = float(report.get("score") or 0)
        if state.best_revision is None or best_path is None or preference == "current":
            state.best_revision = state.revision
            state.best_score = score
            (self.run_dir / "best_candidate.json").write_text(
                json.dumps({
                    "revision": state.revision,
                    "score": score,
                    "accepted": report.get("accepted"),
                    "selection_basis": "pairwise_visual_preference" if best_path else "first_candidate",
                }, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        elif preference == "best" and best_path is not None:
            report["candidate_rollback"] = self.backend._restore_best_candidate()
            if report["candidate_rollback"].get("restored") and state.critic_reports:
                state.critic_reports[-1]["render_fingerprint"] = self._file_fingerprint(state.preview)
                state.critic_reports[-1]["review_mode"] = "blind_pixels_first_restored_candidate"
        elif (
            preference == "tie"
            and best_path is not None
            and score < float(state.best_score) - 3.0
        ):
            report["candidate_rollback"] = self.backend._restore_best_candidate()
            report["candidate_rollback"]["reason"] = (
                "pairwise tie with a materially lower stochastic score; preserve the complete hard-passing durable best"
            )
            if report["candidate_rollback"].get("restored") and state.critic_reports:
                state.critic_reports[-1]["render_fingerprint"] = self._file_fingerprint(state.preview)
                state.critic_reports[-1]["review_mode"] = "blind_pixels_first_restored_candidate"
        else:
            report["candidate_retained_for_repair"] = {
                "reason": "pairwise reviewer found no clear regression; scalar score alone cannot force rollback",
                "preference": preference,
                "current_score": score,
                "durable_best_score": state.best_score,
            }
        self.backend.last_extra_images = images
        self._append_constraint_history({
            "type": "blind_visual_review",
            "candidate_revision": report.get("_revision"),
            "preference": preference,
            "score": score,
            "accepted": report.get("accepted"),
        })
        return {"ok": True, "report": report}

    def _independent_acceptance(self, _: dict[str, Any]) -> dict[str, Any]:
        state = self.backend.state
        if not state.preview or not state.exported or not state.critic_reports:
            return {"ok": False, "error": "render, pixels-first critic and editable exports are required"}
        if not state.diagnostics or state.diagnostics.get("passed") is not True:
            return {"ok": False, "error": "executable invariant diagnostics must pass before final acceptance"}
        reviewer = self.backend._new_review_session(FINAL_ACCEPTANCE_SYSTEM)
        regions = [
            {key: item.get(key) for key in ("id", "label", "role", "bbox")}
            for item in (state.contract or {}).get("regions", []) if isinstance(item, dict)
        ]
        hard_issues = [
            item for item in state.diagnostics.get("issues", [])
            if isinstance(item, dict) and item.get("severity") == "error"
        ]
        scene = state.scene or {}
        evidence = {
            "region_catalog": regions,
            "hard_diagnostic_issues": hard_issues,
            "hard_diagnostics_passed": True,
            "editable_scene_counts": {
                "native_text": sum(1 for item in scene.get("elements", []) if item.get("type") == "text"),
                "native_connectors": sum(1 for item in scene.get("elements", []) if item.get("type") == "connector"),
                "native_chart_marks": sum(
                    1 for item in scene.get("elements", [])
                    if item.get("type") in {"rect", "ellipse", "polygon", "tokenRow"}
                ),
                "local_raster_visuals": sum(1 for item in scene.get("elements", []) if item.get("type") == "image"),
            },
            "exports": {"svg": True, "pptx": True},
        }
        text = (
            "USER FIGURE REQUEST:\n" + state.prompt
            + "\nCURRENT EXECUTABLE INVARIANT EVIDENCE:\n" + json.dumps(evidence, ensure_ascii=False)
            + "\nAdvisory preference warnings are intentionally omitted. Judge visible material defects yourself."
        )
        images: list[tuple[str, Path]] = []
        source = self._source_observation_path()
        if source:
            images.append((self._source_observation_label(), source))
        images.append(("FINAL RASTERIZED SVG", state.preview))
        ppt_preview = self.run_dir / "final_ppt.png"
        if ppt_preview.is_file():
            images.append(("EDITABLE PPT EXPORT PREVIEW", ppt_preview))
        report = reviewer.ask(text, images, stage=f"v4.independent_acceptance_r{state.revision}")
        report["_revision"] = state.revision
        report["review_mode"] = "hard_invariants_plus_pixels"
        report["artifact_fingerprint"] = self._artifact_fingerprint()
        state.acceptance = report
        acceptance_path = self.run_dir / "acceptance.json"
        acceptance_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        # Feed localized final failures back into the repair action space. This
        # is a provenance-tagged reconciliation, not a rewrite of the visual
        # critic's original pixels-first observations.
        if report.get("accepted") is not True:
            latest = state.critic_reports[-1]
            named = {
                str(item.get("region_id"))
                for item in latest.get("failing_regions", []) if isinstance(item, dict)
            }
            reconciled = []
            for item in report.get("blocking_regions", []):
                if not isinstance(item, dict):
                    continue
                region_id = str(item.get("region_id") or "")
                if not region_id or region_id in named:
                    continue
                entry = {
                    "region_id": region_id,
                    "severity": "blocking",
                    "failure_types": item.get("failure_types") or ["final_acceptance"],
                    "evidence": str(item.get("evidence") or "Final acceptance localized a visible defect."),
                    "repair_scope": str(item.get("repair_scope") or "Repair only this parent region."),
                    "provenance": "final_acceptance_reconciliation",
                }
                latest.setdefault("failing_regions", []).append(entry)
                reconciled.append(entry)
                named.add(region_id)
            report["reconciled_into_repair_regions"] = reconciled
            acceptance_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.backend.last_extra_images = images
        return {"ok": True, "report": report}

    def _phase(self) -> str:
        """Keep hard executable failures in the repair loop even if pixels look acceptable."""
        state = self.backend.state
        if not state.contract:
            return "contract"
        if not state.scene:
            return "assets_and_build"
        if not state.preview:
            return "render"
        if state.diagnostics_revision != state.revision:
            return "diagnostics"
        latest = state.critic_reports[-1] if state.critic_reports else None
        if not latest or int(latest.get("_revision") or -1) != state.revision:
            return "visual_review"
        if state.diagnostics and state.diagnostics.get("passed") is not True:
            return "local_repair"
        if latest.get("accepted") is not True:
            return "local_repair"
        if not state.exported:
            return "export"
        if not state.acceptance or state.acceptance.get("_revision") != state.revision:
            return "acceptance"
        if state.acceptance.get("accepted") is not True:
            return "local_repair"
        return "finish"

    def _tool_defs(self) -> dict[str, ToolDef]:
        definitions = super()._tool_defs()
        obj = self._object_schema
        bbox = {
            "type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
            "description": "Absolute canvas coordinates [x, y, width, height].",
        }
        definitions["run_diagnostics"] = ToolDef(
            "run_diagnostics",
            "Run deterministic diagnostics and classify structural errors separately from revisable visual preferences.",
            obj({}),
            self._adaptive_diagnostics,
        )
        definitions["request_visual_critic"] = ToolDef(
            "request_visual_critic",
            "Run a pixels-first critic without priming it with deterministic metrics; pairwise compare durable best when available.",
            obj({}),
            self._blind_visual_critic,
        )
        definitions["request_acceptance"] = ToolDef(
            "request_acceptance",
            "Run an independent final pixels-and-hard-invariants gate without advisory preference diagnostics.",
            obj({}),
            self._independent_acceptance,
        )
        original_patch = definitions["patch_scene"]
        definitions["patch_scene"] = ToolDef(
            original_patch.name,
            original_patch.description
            + " A current hard diagnostic may still be repaired after a pixels-only visual acceptance.",
            original_patch.schema,
            self._patch_scene_adaptive,
        )
        original_rebuild = definitions["rebuild_components"]
        definitions["rebuild_components"] = ToolDef(
            original_rebuild.name,
            original_rebuild.description
            + " A current hard diagnostic may still be repaired after a pixels-only visual acceptance.",
            original_rebuild.schema,
            self._rebuild_components_adaptive,
        )
        definitions["revise_constraints"] = ToolDef(
            "revise_constraints",
            "Revise only preference/revisable constraints when current raster or tool evidence contradicts an old estimate.",
            obj({
                "updates": {
                    "type": "array",
                    "minItems": 1,
                    "items": obj({
                        "constraint_id": {"type": "string"},
                        "action": {"type": "string", "enum": ["disable", "soften", "update"]},
                        "reason": {"type": "string"},
                        "evidence": {"type": "string"},
                        "parameters": {"type": "object", "additionalProperties": True},
                    }, ["constraint_id", "action", "reason", "evidence"]),
                },
            }, ["updates"]),
            self._revise_constraints,
        )
        definitions["reflow_components"] = ToolDef(
            "reflow_components",
            "Move/resize compound components inside critic-named failed regions and affinely preserve their editable atoms.",
            obj({
                "target_region_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "transforms": {
                    "type": "array", "minItems": 1,
                    "items": obj({"component_id": {"type": "string"}, "bbox": bbox}, ["component_id", "bbox"]),
                },
            }, ["target_region_ids", "transforms"]),
            self._reflow_components,
        )
        definitions["request_capability"] = ToolDef(
            "request_capability",
            "Record a missing generic typed-component capability instead of repeating lossy approximations.",
            obj({
                "component_type": {"type": "string"},
                "missing_capability": {"type": "string"},
                "evidence": {"type": "string"},
                "safe_fallback": {"type": "string"},
            }, ["component_type", "missing_capability", "evidence"]),
            self._request_capability,
        )
        return definitions

    def _available_names(self) -> list[str]:
        names = super()._available_names()
        if self._phase() == "local_repair":
            names.extend(["revise_constraints", "reflow_components", "request_capability"])
        return list(dict.fromkeys(names))

    def _stage_prompt(self) -> str:
        return V4_RUNTIME_GUIDANCE + "\n" + super()._stage_prompt()

    def _state_summary(self) -> dict[str, Any]:
        summary = super()._state_summary()
        ledger = self._refresh_constraint_ledger()
        summary["constraint_ledger"] = {
            "revision": ledger.get("revision"),
            "counts": {
                category: sum(
                    1 for item in ledger.get("constraints", [])
                    if isinstance(item, dict) and item.get("class") == category and item.get("status") == "active"
                )
                for category in ("invariant", "revisable", "preference")
            },
            "path": str(self.constraint_path),
        }
        summary["capability_requests"] = str(self.capability_path) if self.capability_path.is_file() else None
        return summary

    def _write_memory(self) -> dict[str, Any]:
        memory = super()._write_memory()
        memory["constraint_ledger"] = self._refresh_constraint_ledger()
        memory["evidence_priority"] = [
            "current source sketch",
            "current rasterized render",
            "current deterministic structural diagnostics",
            "current blind visual review",
            "historical memory and prior numeric preferences",
        ]
        self.memory_path.write_text(json.dumps(memory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return memory


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the adaptive native-tool gpt-5.6-sol scientific figure harness v4")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--sketch", type=Path)
    parser.add_argument("--reference", action="append", default=[], type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-turns", type=int, default=72)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    payload = json.loads(args.input.resolve().read_text(encoding="utf-8"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output.resolve() if args.output else ROOT / "runs" / f"{stamp}_sol_native_harness_v4"
    result = AdaptiveSolFigureHarness(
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
