"""Opt-in, run-bound execution of feedback policies during local repair.

This is an execution boundary, not a score or acceptance gate.  It can reuse
recorded observations, prevent an unchanged failed action, or abstain from
further repair.  Rendering, independent review, and delivery keep their
existing implementations.  Missing execution_control leaves the old path
untouched.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Mapping


SCHEMA = "scifig-execution-control/v1"
STATE_SCHEMA = "scifig-execution-control-state/v1"
INSPECTIONS = {"inspect_contract", "inspect_scene", "inspect_regions"}
REPAIR_MUTATIONS = {"patch_scene", "rebuild_components", "reflow_components",
                    "replace_region_assembly", "compose_component"}
CONTROLLED = INSPECTIONS | REPAIR_MUTATIONS | {"generate_icon"}
_CREATION_LOCK = threading.RLock()


def validate_execution_control(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("execution_control must be an object")
    keys = {"schema", "phase", "inspect_cache", "reuse_successful_slot_icons",
            "reject_identical_failed_calls", "max_icon_attempts_per_slot", "single_region_patch",
            "max_consecutive_blocked_calls", "stop_repair_on_exhaustion"}
    if set(value) != keys:
        raise ValueError("execution_control fields must be exactly " + ", ".join(sorted(keys)))
    if value["schema"] != SCHEMA or value["phase"] != "local_repair":
        raise ValueError("execution_control supports only scifig-execution-control/v1 local_repair")
    for key in ("inspect_cache", "reuse_successful_slot_icons", "reject_identical_failed_calls",
                "single_region_patch", "stop_repair_on_exhaustion"):
        if type(value[key]) is not bool:
            raise ValueError(f"execution_control.{key} must be boolean")
    for key, maximum in (("max_icon_attempts_per_slot", 4), ("max_consecutive_blocked_calls", 6)):
        if type(value[key]) is not int or not 1 <= value[key] <= maximum:
            raise ValueError(f"execution_control.{key} must be an integer in [1, {maximum}]")
    return copy.deepcopy(dict(value))


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), default=str).encode()).hexdigest()


def _file_ref(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
            if path.is_file() else None}


def evidence_fingerprint(agent: Any) -> str:
    """Do not reuse an observation after content, critic, or image bytes change."""
    state = agent.backend.state
    reports = getattr(state, "critic_reports", [])
    assets = {str(key): _file_ref(path) for key, path in getattr(state, "selected_assets", {}).items()}
    return _digest({"revision": state.revision, "contract": state.contract,
                    "scene": state.scene, "diagnostics": state.diagnostics,
                    "critic": reports[-1] if reports else None,
                    "acceptance": getattr(state, "acceptance", None), "assets": assets,
                    "preview": _file_ref(state.preview) if getattr(state, "preview", None) else None,
                    "source": _file_ref(agent.sketch) if getattr(agent, "sketch", None) else None})


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".experience-control-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def control_for(agent: Any) -> "ExperienceControl | None":
    """Validate the frozen packet on every use, including restart and stop checks."""
    from scientific_fig_agent.automation.evolution_runtime import active_policy, PolicyError
    policy = active_policy()
    if not policy or not policy["memory"].get("experience_file"):
        return None
    from scientific_fig_agent.automation.experience_store import load_packet
    expected = policy["memory"]["experience_sha256"]
    path = os.environ.get("SCIFIG_HARNESS_EXPERIENCE_JSON")
    if not path or os.environ.get("SCIFIG_HARNESS_EXPERIENCE_SHA256") != expected:
        raise PolicyError("missing or mismatched run-bound execution-control snapshot")
    packet = load_packet(path, expected_sha256=expected, allow_legacy=False)
    config = packet.get("execution_control")
    if config is None:
        return None
    config = validate_execution_control(config)
    with _CREATION_LOCK:
        current = getattr(agent, "_experience_execution_control", None)
        if current is None:
            current = ExperienceControl(agent.run_dir, config, expected)
            agent._experience_execution_control = current
        elif current.binding != {"experience_sha256": expected, "control_sha256": _digest(config)}:
            raise ValueError("execution-control binding changed during a run")
        return current


def repair_stop_requested(agent: Any) -> bool:
    control = control_for(agent)
    return bool(control and control.state["stop_requested"])


def request_context(agent: Any, tool_specs: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    phase = agent._phase()
    # Every tool call returned by this request belongs to the same repair
    # turn, even if an earlier mutation in its batch advances the live phase.
    agent._experience_control_request_phase = phase
    if phase != "local_repair":
        return "", tool_specs
    control = control_for(agent)
    if control is None:
        return "", tool_specs
    with control.lock:
        cap = control.config["max_icon_attempts_per_slot"]
        exhausted = sorted(slot for slot, count in control.state["icon_attempts"].items() if count >= cap)
        slots = {str(slot.get("id")) for slot in (agent.backend.state.contract or {}).get("visual_slots", [])
                 if isinstance(slot, dict) and slot.get("strategy") == "image2_icon"}
        # A successful cached result remains callable even when its attempt
        # budget is used up. It returns the existing asset ID, never an alias.
        reusable = {record.get("visual_slot_id") for record in control.state["icons"].values()
                    if control._record_valid(record)}
        if slots and slots.issubset(set(exhausted) - reusable):
            tool_specs = [item for item in tool_specs if item["function"]["name"] != "generate_icon"]
        lines = ["Executable feedback control for local repair (not an acceptance verdict):"]
        if control.config["inspect_cache"]:
            lines.append("Identical inspections of unchanged revision/evidence return the saved exact observation; use that evidence to act.")
        if control.config["reuse_successful_slot_icons"]:
            lines.append("After a successful local-repair icon generation, the same slot/family/variant returns its existing asset ID; do not invent a new binding.")
        if control.config["single_region_patch"]:
            lines.append("Each patch_scene transaction must target exactly one region. Several edits within that region are allowed.")
        if control.config["reject_identical_failed_calls"]:
            lines.append("A failed call cannot be repeated with identical arguments and unchanged evidence. Read its real error and correct the arguments.")
        lines.append(f"At most {cap} local-repair generate_icon attempts per slot, across context rotations/restarts. Exhausted slots: {exhausted}.")
        if control.config["stop_repair_on_exhaustion"]:
            lines.append(f"After {control.config['max_consecutive_blocked_calls']} blocked calls without a successful new action, the harness abstains from further repair and uses its existing retention/export path. Cached observations are not new progress.")
        lines.append("Use existing assets for layout/text/connector corrections; use only tools in this request. Rendering/review/delivery remain under the existing harness.")
        control._event(agent, "selected", tool=None, call_id=None,
                       exhausted_slots=exhausted, selected_tools=[x["function"]["name"] for x in tool_specs])
        return "\n".join(lines), tool_specs


def execute_call(agent: Any, tool: Any, call_id: str, arguments: str,
                 invoke: Callable[..., tuple[dict[str, Any], list[tuple[str, Path]]]]
                 ) -> tuple[dict[str, Any], list[tuple[str, Path]]]:
    if tool.name not in CONTROLLED:
        return invoke(tool, call_id, arguments)
    control = control_for(agent)
    if control is None:
        return invoke(tool, call_id, arguments)
    # Already queued mutations in the same assistant turn cannot bypass an
    # abstention merely because it has changed the current phase to export.
    if (agent._phase() != "local_repair"
            and getattr(agent, "_experience_control_request_phase", None) != "local_repair"
            and not control.state["stop_requested"]):
        return invoke(tool, call_id, arguments)
    try:
        args = json.loads(arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError("not an object")
    except (ValueError, TypeError):
        return invoke(tool, call_id, arguments)
    with control.lock:
        return control.execute(agent, tool, call_id, arguments, args, invoke)


class ExperienceControl:
    def __init__(self, run_dir: str | Path, config: Mapping[str, Any], experience_sha256: str):
        self.run_dir = Path(run_dir).resolve()
        self.config = validate_execution_control(config)
        self.binding = {"experience_sha256": experience_sha256, "control_sha256": _digest(self.config)}
        self.lock = threading.RLock()
        self.path = self.run_dir / "experience_control.json"
        if self.path.is_file():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
            if (self.state.get("schema") != STATE_SCHEMA or self.state.get("binding") != self.binding
                    or self.state.get("run_dir") != str(self.run_dir)):
                raise ValueError("persisted execution-control state has a different run/packet binding")
            required = {"observations", "icons", "failed", "pending", "icon_attempts",
                        "consecutive_blocked_calls", "stop_requested"}
            if not required.issubset(self.state):
                raise ValueError("persisted execution-control state is incomplete")
        else:
            self.state = {"schema": STATE_SCHEMA, "binding": self.binding, "run_dir": str(self.run_dir),
                          "observations": {}, "icons": {}, "failed": {}, "pending": {},
                          "icon_attempts": {}, "consecutive_blocked_calls": 0, "stop_requested": False}

    def _save(self):
        _atomic_json(self.path, self.state)

    def _event(self, agent: Any, event: str, *, tool: str | None, call_id: str | None, **extra):
        agent.events.append("experience_control", {"event": event, "tool": tool, "call_id": call_id,
            "phase": "local_repair", "revision": agent.backend.state.revision,
            **self.binding, **extra})

    def _record_valid(self, record: dict[str, Any]) -> bool:
        return all(reference["sha256"] is not None and _file_ref(reference["path"]) == reference
                   for reference in record.get("file_refs", []))

    def _record(self, result, images, *, icon=False):
        files = {str(Path(path).resolve()) for _, path in images}
        if icon:
            path = result.get("path") or result.get("scene_src")
            if not path:
                return None  # A claimed success with no real asset is not reusable.
            path = Path(path)
            files.add(str((path if path.is_absolute() else self.run_dir / path).resolve()))
        return {"result": copy.deepcopy(result), "images": [[label, str(Path(path).resolve())]
                 for label, path in images], "file_refs": [_file_ref(path) for path in sorted(files)]}

    @staticmethod
    def _icon_key(args):
        from scientific_fig_agent.generation.academic_icon_pool import normalize_icon_key
        slot = str(args.get("visual_slot_id") or "").strip()
        return _digest([slot, normalize_icon_key(args.get("family_key")),
                        normalize_icon_key(args.get("variant_key"))])

    def _icon_contract_matches(self, agent, args):
        """A cache must not bypass the live representation ledger's identity."""
        from scientific_fig_agent.generation.academic_icon_pool import normalize_icon_key
        slot_id = str(args.get("visual_slot_id") or "").strip()
        slots = (agent.backend.state.contract or {}).get("visual_slots", [])
        slot = next((item for item in slots if isinstance(item, dict) and item.get("id") == slot_id), None)
        return bool(slot and slot.get("strategy") == "image2_icon"
                    and normalize_icon_key(slot.get("family_key")) == normalize_icon_key(args.get("family_key"))
                    and normalize_icon_key(slot.get("variant_key")) == normalize_icon_key(args.get("variant_key")))

    def _replay(self, agent, tool, call_id, args, record, fingerprint, *, icon=False):
        result = copy.deepcopy(record["result"])
        result["experience_control"] = {"decision": "reused", "original_call_id": record["call_id"],
                                         "evidence_fingerprint": fingerprint}
        if icon:
            result.update(reused=True, reuse_scope="local_repair_success", generation=None)
            # The original selected asset remains authoritative; a requested
            # new asset_id is not silently fabricated or inserted in the ledger.
            result["next_action"] = "Use the returned original asset_id and scene_src in the scene."
        else:
            inspected = getattr(agent, "_evolution_inspected", {})
            inspected[("local_repair", agent.backend.state.revision)] = getattr(agent, "_evolution_request_index", 0)
            agent._evolution_inspected = inspected
        self._event(agent, "reused", tool=tool.name, call_id=call_id,
                    evidence_fingerprint=fingerprint, original_call_id=record["call_id"],
                    reuse_kind="icon" if icon else "inspection", handler_called=False)
        agent.events.append("tool_result", {"call_id": call_id, "tool": tool.name, "arguments": args,
                                            "result": result, "latency_seconds": 0, "handler_called": False})
        return result, [(label, Path(path)) for label, path in record["images"]]

    def _block(self, agent, tool, call_id, args, fingerprint, reason, *, original=None):
        self.state["consecutive_blocked_calls"] += 1
        if (self.config["stop_repair_on_exhaustion"] and self.state["consecutive_blocked_calls"]
                >= self.config["max_consecutive_blocked_calls"] and not self.state["stop_requested"]):
            self.state["stop_requested"] = True
            self.state["stop_evidence"] = {"reason": reason, "revision": agent.backend.state.revision,
                "call_id": call_id, "evidence_fingerprint": fingerprint,
                "consecutive_blocked_calls": self.state["consecutive_blocked_calls"]}
            self._event(agent, "stopped", tool=tool.name, call_id=call_id,
                        **{k: v for k, v in self.state["stop_evidence"].items() if k not in {"call_id", "revision"}},
                        action="abstain_from_repair_use_existing_retention_and_export")
        self._save()
        next_action = ("Repair policy has abstained. The harness will now use its existing candidate retention/export path; do not issue more mutations."
            if self.state["stop_requested"] else
            "Use the recorded evidence to correct these arguments, or make a valid single-region layout/text/connector repair with existing assets. Do not repeat this call unchanged.")
        result = {"ok": False, "error": reason, "policy_blocked": True,
                  "experience_control": {"decision": "blocked", "stop_requested": self.state["stop_requested"]},
                  "next_action": next_action}
        if original:
            result["previous_result"] = copy.deepcopy(original)
        self._event(agent, "blocked", tool=tool.name, call_id=call_id, reason=reason,
                    evidence_fingerprint=fingerprint, handler_called=False,
                    stop_requested=self.state["stop_requested"])
        agent.events.append("tool_result", {"call_id": call_id, "tool": tool.name, "arguments": args,
                                            "result": result, "latency_seconds": 0, "handler_called": False})
        return result, []

    @staticmethod
    def _patch_error(agent, args):
        targets = args.get("target_region_ids")
        if not isinstance(targets, list) or len(targets) != 1 or not isinstance(targets[0], str):
            return "feedback policy requires exactly one target_region_ids entry per patch_scene transaction"
        target = targets[0]
        elements = {str(item.get("id")): item for item in (agent.backend.state.scene or {}).get("elements", [])
                    if isinstance(item, dict)}
        for op in args.get("ops", []):
            if not isinstance(op, dict):
                continue  # The existing validator reports malformed operations.
            value = op.get("value") if isinstance(op.get("value"), dict) else {}
            old = elements.get(str(op.get("id") or value.get("id") or ""))
            if op.get("op") in {"remove", "replace"} and old and str(old.get("region_id")) != target:
                return "patch_scene operation modifies an element outside its single target region"
            if op.get("op") in {"add", "replace"} and value and str(value.get("region_id")) != target:
                return "patch_scene replacement/addition must remain inside its single target region"
        return None

    def execute(self, agent, tool, call_id, arguments, args, invoke):
        fingerprint = evidence_fingerprint(agent)
        signature = _digest([tool.name, args, agent.backend.state.revision, fingerprint])
        self._event(agent, "selected", tool=tool.name, call_id=call_id,
                    evidence_fingerprint=fingerprint, arguments_sha256=_digest(args))
        if self.state["stop_requested"]:
            return self._block(agent, tool, call_id, args, fingerprint, "local repair already abstained")
        if tool.name in INSPECTIONS and self.config["inspect_cache"]:
            record = self.state["observations"].get(signature)
            if record and self._record_valid(record):
                return self._replay(agent, tool, call_id, args, record, fingerprint)
        icon_key = self._icon_key(args) if tool.name == "generate_icon" else None
        if icon_key and self.config["reuse_successful_slot_icons"]:
            record = self.state["icons"].get(icon_key)
            if record and self._record_valid(record) and self._icon_contract_matches(agent, args):
                return self._replay(agent, tool, call_id, args, record, fingerprint, icon=True)
        if self.config["reject_identical_failed_calls"] and signature in self.state["failed"]:
            return self._block(agent, tool, call_id, args, fingerprint,
                               "identical failed call with unchanged evidence is suppressed",
                               original=self.state["failed"][signature]["result"])
        # A dispatch interrupted between durable reservation and result has
        # unknown outcome. Do not spend again by replaying the identical action.
        if tool.name not in INSPECTIONS and signature in self.state["pending"]:
            return self._block(agent, tool, call_id, args, fingerprint,
                               "identical earlier action has an unresolved dispatch outcome; inspect existing state")
        if tool.name == "patch_scene" and self.config["single_region_patch"]:
            error = self._patch_error(agent, args)
            if error:
                return self._block(agent, tool, call_id, args, fingerprint, error)
        slot = str(args.get("visual_slot_id") or "").strip()
        if icon_key:
            attempts = self.state["icon_attempts"].get(slot, 0)
            if attempts >= self.config["max_icon_attempts_per_slot"]:
                return self._block(agent, tool, call_id, args, fingerprint,
                                   f"local-repair icon attempt budget exhausted for slot {slot!r}; reuse its existing asset")
            self.state["icon_attempts"][slot] = attempts + 1
        self.state["pending"][signature] = {"tool": tool.name, "call_id": call_id,
                                            "evidence_fingerprint": fingerprint}
        self._save()
        before_revision = agent.backend.state.revision
        before_diagnostics = copy.deepcopy(agent.backend.state.diagnostics)
        self._event(agent, "allowed", tool=tool.name, call_id=call_id,
                    evidence_fingerprint=fingerprint, handler_dispatched=False,
                    meaning="feedback control allowed; existing tool prerequisites still apply")
        dispatched = False
        def observed_handler(values):
            nonlocal dispatched
            dispatched = True
            return tool.handler(values)
        result, images = invoke(replace(tool, handler=observed_handler), call_id, arguments)
        self.state["pending"].pop(signature, None)
        if not dispatched and icon_key:
            self.state["icon_attempts"][slot] -= 1
        if not dispatched:
            # The legacy boundary may reject malformed/prerequisite calls
            # before emitting a tool_result. Do not count those as actions or
            # permanently suppress a mutation awaiting a required inspection.
            agent.events.append("tool_result", {"call_id": call_id, "tool": tool.name, "arguments": args,
                                                "result": result, "latency_seconds": 0, "handler_called": False})
        if result.get("ok") is True:
            self.state["consecutive_blocked_calls"] = 0
            record = self._record(result, images, icon=bool(icon_key))
            if record:
                record.update(call_id=call_id, evidence_fingerprint=fingerprint,
                              visual_slot_id=slot if icon_key else None)
                if tool.name in INSPECTIONS and self.config["inspect_cache"]:
                    self.state["observations"][signature] = record
                if icon_key and self.config["reuse_successful_slot_icons"]:
                    self.state["icons"][icon_key] = record
        elif dispatched:
            self.state["failed"][signature] = {"result": copy.deepcopy(result), "call_id": call_id}
        self._save()
        self._event(agent, "outcome", tool=tool.name, call_id=call_id,
                    evidence_fingerprint=fingerprint, ok=result.get("ok"),
                    revision_before=before_revision, revision_after=agent.backend.state.revision,
                    diagnostics_before=before_diagnostics, diagnostics_after=agent.backend.state.diagnostics,
                    rollback_reported="rolled back" in str(result.get("error", "")).lower(),
                    error=result.get("error"), handler_dispatched=dispatched)
        return result, images
