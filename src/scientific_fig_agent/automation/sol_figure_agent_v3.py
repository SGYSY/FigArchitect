from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import signal
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI
from PIL import Image

from scientific_fig_agent.automation.sol_figure_agent import SolFigureAgent
from scientific_fig_agent.automation.visual_observation_proxy import prepare_provider_images
from scientific_fig_agent.api.multimodel_client import UsageLedger
from scientific_fig_agent.core.config import load_config, load_local_env


ROOT = Path(__file__).resolve().parents[1]


class ControllerIncompleteStream(RuntimeError):
    """The SDK iterator ended without the required terminal finish message."""

    _scifig_stream_interruption = "eof"


class ControllerTransportFailure(RuntimeError):
    """A dispatched native-controller request ended without a complete stream."""

    def __init__(self, evidence: dict[str, Any]):
        self.evidence = evidence
        super().__init__("controller_transport_failed: " + evidence["exception"]["type"])


@contextmanager
def _controller_wall_clock_deadline(seconds: float, *, phase: str):
    """Bound a controller stream by a total wall-clock deadline."""
    duration = float(seconds)
    if duration <= 0:
        raise ValueError("Controller request deadline must be positive")
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)

    def expired(_signum, _frame):
        from scientific_fig_agent.api.internal_json_transport import InternalJSONLocalLimitError
        raise InternalJSONLocalLimitError(
            "request_budget_exhausted",
            f"controller {phase} stream exceeded {duration:g}s total deadline",
        )

    signal.signal(signal.SIGALRM, expired)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, duration)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def controller_transport_error(exc: Exception) -> dict[str, Any] | None:
    """Recognize transport types, including only SDK wrappers with real causes."""
    from scientific_fig_agent.api.internal_json_transport import InternalJSONStreamError
    # The guarded JSON reviewer uses the same durable controller dispatches.
    # Its exact base error denotes missing terminal finish; subclasses denote
    # model output or local limits and must retain their existing handling.
    if isinstance(exc, ControllerIncompleteStream) or type(exc) is InternalJSONStreamError:
        entry = {"module": type(exc).__module__, "type": type(exc).__name__}
        return {**entry, "cause_chain": [entry], "kind": "incomplete_stream_protocol"}
    import httpx
    from openai import APIConnectionError
    remote = (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError, ConnectionResetError)
    current, seen = exc, set()
    while isinstance(current, APIConnectionError) and id(current) not in seen and len(seen) < 8:
        seen.add(id(current))
        current = current.__cause__
    if isinstance(current, httpx.PoolTimeout) or not isinstance(current, remote):
        return None
    current, chain, seen = exc, [], set()
    while isinstance(current, BaseException) and id(current) not in seen and len(chain) < 8:
        seen.add(id(current))
        chain.append({"module": type(current).__module__, "type": type(current).__name__})
        current = current.__cause__
    return {**chain[0], "cause_chain": chain, "kind": "request_transport_error"}


def _controller_evidence_bytes(path: Path, content: bytes) -> dict[str, Any]:
    """Publish exact diagnostic bytes atomically; never append to model history."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".transport-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists() and path.read_bytes() != content:
            raise ValueError("Controller failure evidence hash collision")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}


def persist_controller_transport_failure(run_dir: Path, *, record: dict[str, Any],
        receipt_path: Path, ledger_path: Path, phase: str, policy_sha256: str | None,
        exception: dict[str, Any], content_parts: list[str], calls: dict[int, dict[str, str]],
        usage: dict[str, Any], transport: dict[str, Any]) -> dict[str, Any]:
    """Save incomplete SDK-visible fragments; these are neither HTTP nor runnable tools."""
    directory = run_dir / "controller_failures"
    content = "".join(content_parts).encode("utf-8", "surrogatepass")
    fragments = [{"index": index, **value} for index, value in sorted(calls.items())]
    encoded = json.dumps(fragments, ensure_ascii=False, sort_keys=True).encode("utf-8", "surrogatepass")
    decode_failure = exception.get("kind") == "stream_decode_error"
    if decode_failure:
        # Malformed protocol evidence is untrusted. Keep only bounded sanitized
        # diagnostics and hashes; never dump a bad event or partial model text.
        content_ref = {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content), "raw_saved": False}
        tools_ref = {"sha256": hashlib.sha256(encoded).hexdigest(), "bytes": len(encoded), "raw_saved": False}
    else:
        content_ref = _controller_evidence_bytes(directory / (hashlib.sha256(content).hexdigest() + ".content.txt"), content)
        tools_ref = _controller_evidence_bytes(directory / (hashlib.sha256(encoded).hexdigest() + ".tools.json"), encoded)
    canonical = lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    receipt = json.loads(receipt_path.read_text())
    ledger = json.loads(ledger_path.read_text())
    matches = [value for value in ledger["calls"] if value.get("request_id") == record["request_id"]]
    if len(matches) != 1 or matches[0] != record or receipt != {"schema": "scifig-controller-dispatch/v2", **record}:
        raise ValueError("Controller transport receipt/ledger changed before diagnostic persistence")
    document = {"schema": "scifig-controller-transport-document/v1", "request_id": record["request_id"],
        "request_sha256": record["request_sha256"], "phase": phase, "stage": record["stage"],
        "model": record["model"], "policy_sha256": policy_sha256, "exception": exception,
        "failure_class": "transport_interrupted", "dispatch_attempted": True,
        "transport": transport, "usage_known": record["usage_known"], "usage": usage,
        "response_state": "malformed_stream_event" if decode_failure else "incomplete_protocol" if exception["kind"] == "incomplete_stream_protocol" else "incomplete_transport", "operation_complete": False,
        "content": {**content_ref, "characters": len("".join(content_parts)), "encoding": "utf-8/surrogatepass"},
        "tool_fragments": {**tools_ref, "count": len(fragments), "encoding": "utf-8/surrogatepass"},
        "fragment_presence": "present" if content or fragments else "empty" if transport["stream_created"] else "unavailable",
        "content_scope": "Hashes and lengths only; redacted stream decode diagnostic" if decode_failure else "Accumulated SDK delta.content and tool-call id/name/arguments only; not raw HTTP or reasoning",
        "fragments_executable": False, "assistant_turn_committed": False,
        "receipt_binding": {"path": str(receipt_path.resolve()), "sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest()},
        "ledger_binding": {"path": str(ledger_path.resolve()), "request_id": record["request_id"],
                           "record_sha256": hashlib.sha256(canonical(record)).hexdigest()}}
    body = canonical(document)
    evidence = _controller_evidence_bytes(directory / (hashlib.sha256(body).hexdigest() + ".json"), body)
    return {"schema": "scifig-controller-transport-failure/v1", "reason": "controller_transport_failed",
        **{key: document[key] for key in ("request_id", "request_sha256", "phase", "stage", "model", "policy_sha256",
                                        "exception", "failure_class", "dispatch_attempted", "operation_complete", "transport", "usage_known")},
        "receipt_path": str(receipt_path.resolve()), "ledger_path": str(ledger_path.resolve()),
        "output_evidence": {"status": "saved", **evidence}}


V3_CORE_SYSTEM = """
You are the lead scientific-figure engineer inside a durable visual-production harness. Work like a careful senior
agent, not a one-shot SVG generator. Continue using tools until the requested editable figure is genuinely complete.

OPERATING METHOD
- Inspect before editing. Maintain the task plan and use tool evidence rather than guessing from memory.
- Establish scientific topology, a hierarchical figure contract and a composition grammar before atomic drawing.
- Treat the source sketch/reference as authoritative for geometry, hierarchy and topology, but never embed it as a
  whole-image shortcut. Reconstruct the figure from editable native parts and reviewed local scientific visuals.
- Visible words, formulas, axes, legends, tables and captions are native editable text/vector elements. Raster assets
  are only local icons, apparatus, organisms, scene fragments or explicitly uploaded photos.
- Use 2-7 first-level narrative regions. Each region contains 1-6 second-level compound components. Atomic pieces live
  inside those components. Never flatten dozens of labels or photo slots into peer regions.
- A first-level region is a main narrative unit, not every large background rectangle. In a coordinated swimlane,
  roadmap or repeated-stage figure, the stage columns/main modules are normally the first-level regions. Lane
  backgrounds, title bands, legends and shared rails are global layout frames; do not make them parent regions that
  swallow all stages. Use the exact field names in the save_contract tool schema; do not invent aliases.
- Build an executable layout system: shared tracks, alignment groups, repeated scale groups, density targets and clean
  connector corridors. Repeated stages must look like members of one system, not unrelated mini-posters.
- Optimize for signal, not element count. Prefer one dominant visual and concise labels. Remove or consolidate weak
  micro-annotations before shrinking text. Body labels should normally be at least 11 px on a 1400x768 canvas.
- After each mutation, render and inspect the actual raster. Use deterministic diagnostics and the independent visual
  critic. Repair only failing parent regions; preserve passed regions, global topology and protected anchors.
- Preserve the best accepted candidate. Do not continue editing an accepted visual merely to add detail.
- Finish only after SVG and PPT exports exist, deterministic diagnostics pass, visual critic accepts the current
  revision and independent final acceptance passes.

TOOL DISCIPLINE
- Keep exactly one plan item in progress while work remains.
- Read-only tools may be called together. Mutating tools are serialized by the harness.
- If a tool reports a failure, inspect the evidence and change the strategy. Do not repeat the same call unchanged.
- Tool results and session memory are durable. A context rotation is not permission to restart the design.
"""


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    read_only: bool = False

    def api_spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema,
            },
        }


@dataclass
class NativeToolCall:
    id: str
    name: str
    arguments: str

    @property
    def function(self) -> Any:
        return type("Function", (), {"name": self.name, "arguments": self.arguments})()

    def model_dump(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass
class NativeChoice:
    content: str | None
    tool_calls: list[NativeToolCall]
    finish_reason: str | None
    usage: dict[str, Any]
    protocol_errors: list[dict[str, Any]] | None = None
    response_evidence: dict[str, Any] | None = None
    request_id: str | None = None

    @property
    def message(self) -> Any:
        return type("Message", (), {"content": self.content, "tool_calls": self.tool_calls})()


class EventLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event_type: str, payload: dict[str, Any]) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            "payload": payload,
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


class NativeSolFigureHarness:
    def __init__(
        self,
        *,
        input_payload: dict[str, Any],
        sketch: Path | None,
        references: list[Path],
        run_dir: Path,
        max_turns: int = 72,
        resume: bool = False,
        image_model: str | None = None,
    ) -> None:
        load_local_env(ROOT)
        cfg = load_config(ROOT / "config.yaml")
        self.model = str(cfg["model_routing"]["intent"]["model"])
        self.base_url = str(cfg["model_routing"]["openai_base_url"]).rstrip("/")
        key = os.environ.get("SCIFIG_API_KEY")
        if not key:
            raise RuntimeError("SCIFIG_API_KEY is not configured")
        self.client = OpenAI(base_url=self.base_url, api_key=key, timeout=900, max_retries=1)
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.resume = resume
        self.max_turns = max_turns
        self.input_payload = input_payload
        self.sketch = sketch
        self.references = references
        self.ledger = UsageLedger(run_dir / "model_usage_v3.json")
        self.events = EventLog(run_dir / "transcript.jsonl")
        self.backend = SolFigureAgent(
            input_payload=input_payload,
            sketch=sketch,
            reference_images=references,
            run_dir=run_dir,
            max_steps=1,
            resume=resume,
            image_model=image_model,
        )
        self.plan_path = run_dir / "task_plan.json"
        self.memory_path = run_dir / "session_memory.json"
        self.messages_path = run_dir / "active_messages.json"
        self.turn = 0
        self.tool_signatures: list[str] = []
        self.plan = self._load_or_create_plan()
        self.messages = self._load_messages() if resume else []
        if not self.messages:
            self.messages = [self._initial_user_message()]
            self._persist_messages()
        self.events.append("harness_started", {
            "model": self.model,
            "resume": resume,
            "sketch": str(sketch) if sketch else None,
        })

    def _source_coordinate_context(self) -> dict[str, Any]:
        """Describe the source frame used by V10's shared stage prompt.

        V3 and V10 share the contract/work-order prompt in a few compatibility
        paths.  Keep the frame description available on both harness objects so
        those paths cannot fail before a provider call merely because a helper
        was defined on the newer class.
        """
        source_size = None
        sketch = getattr(self, "sketch", None)
        if sketch and Path(sketch).is_file():
            with Image.open(sketch) as image:
                source_size = list(image.size)
        return {
            "source_dimensions": source_size,
            "reference_crop_coordinates": "original source pixels [x,y,width,height] or fully normalized [0,1]",
            "scene_coordinates": "regions/components/visual-slot bbox use the separately declared scene canvas",
            "conversion_policy": "Never use scene/proxy pixel coordinates as original-source crop pixels. Choose crop coordinates in the stated source frame before saving the contract; no automatic conversion is performed.",
        }

    @staticmethod
    def _object_schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": properties,
            "required": required or [],
            "additionalProperties": False,
        }

    def _load_or_create_plan(self) -> list[dict[str, str]]:
        if self.plan_path.is_file():
            return json.loads(self.plan_path.read_text(encoding="utf-8"))
        plan = [
            {"step": "Inspect prompt, sketch and references", "status": "in_progress"},
            {"step": "Save hierarchical figure and composition contract", "status": "pending"},
            {"step": "Retrieve or generate local scientific visual assets", "status": "pending"},
            {"step": "Assemble editable SceneSpec", "status": "pending"},
            {"step": "Render and run deterministic composition diagnostics", "status": "pending"},
            {"step": "Run visual critic and locally repair failing regions", "status": "pending"},
            {"step": "Export editable SVG and PPT", "status": "pending"},
            {"step": "Pass independent acceptance", "status": "pending"},
        ]
        self.plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return plan

    def _initial_user_message(self) -> dict[str, Any]:
        required = self.input_payload.get("required_regions") or []
        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": (
                "Complete this scientific-figure production job autonomously. Begin by inspecting the input and updating "
                "the task plan, then save the hierarchical figure contract.\n\nTITLE:\n"
                + str(self.input_payload.get("title") or "Scientific figure")
                + "\n\nFIGURE TYPE:\n" + str(self.input_payload.get("figure_type") or "scientific_figure")
                + "\n\nREQUIRED REGIONS:\n" + json.dumps(required, ensure_ascii=False)
                + "\n\nPROMPT:\n" + str(self.input_payload.get("prompt") or self.input_payload.get("figure_description") or "")
            ),
        }]
        for label, path in self._prepare_provider_images(
            self._observation_images(include_preview=False)
        ):
            content.extend(self._image_content(label, path))
        return {"role": "user", "content": content}

    @staticmethod
    def _image_content(label: str, path: Path) -> list[dict[str, Any]]:
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return [
            {"type": "text", "text": label},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
        ]

    def _observation_images(self, *, include_preview: bool = True) -> list[tuple[str, Path]]:
        values: list[tuple[str, Path]] = []
        source = self._source_observation_path()
        if source and source.is_file():
            values.append((self._source_observation_label(), source))
        values.extend((f"OPTIONAL REFERENCE {index}", path) for index, path in enumerate(self.references, 1) if path.is_file())
        if include_preview and self.backend.state.preview and self.backend.state.preview.is_file():
            values.append((f"CURRENT RENDER REVISION {self.backend.state.revision}", self.backend.state.preview))
        return values

    def _source_observation_path(self) -> Path | None:
        """Provider-bound source image; subclasses may return a faithful proxy."""
        return self.sketch

    def _source_observation_label(self) -> str:
        return "AUTHORITATIVE SOURCE SKETCH"

    def _prepare_provider_images(
        self, images: list[tuple[str, Path]]
    ) -> list[tuple[str, Path]]:
        if not images:
            return []
        return prepare_provider_images(
            images,
            self.run_dir / "visual_sources" / "provider_payloads",
        )

    def _load_messages(self) -> list[dict[str, Any]]:
        if not self.messages_path.is_file():
            return []
        try:
            values = json.loads(self.messages_path.read_text(encoding="utf-8"))
            return values if isinstance(values, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _persist_messages(self) -> None:
        self.messages_path.write_text(json.dumps(self.messages, ensure_ascii=False) + "\n", encoding="utf-8")

    def _phase(self) -> str:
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
        if latest.get("accepted") is not True:
            return "local_repair"
        if not state.exported:
            return "export"
        if not state.acceptance or state.acceptance.get("_revision") != state.revision:
            return "acceptance"
        if state.acceptance.get("accepted") is not True:
            return "local_repair"
        return "finish"

    def _state_summary(self) -> dict[str, Any]:
        state = self.backend.state
        latest = state.critic_reports[-1] if state.critic_reports else None
        return {
            "phase": self._phase(),
            "revision": state.revision,
            "best_revision": state.best_revision,
            "best_score": state.best_score,
            "contract_saved": bool(state.contract),
            "scene_elements": len((state.scene or {}).get("elements", [])),
            "selected_assets": sorted(state.selected_assets),
            "diagnostics": state.diagnostics,
            "latest_critic": latest,
            "exported": state.exported,
            "acceptance": state.acceptance,
            "plan": self.plan,
        }

    def _stage_prompt(self) -> str:
        phase = self._phase()
        guidance = {
            "contract": (
                "Inspect the sketch and prompt. Update the plan, then save a strict hierarchical contract and executable "
                "layout system using the exact tool schema. For coordinated swimlanes/roadmaps, use stage columns or main "
                "narrative modules as top-level regions; title/lane frames/shared rails belong to the global layout system."
            ),
            "assets_and_build": "Inspect the contract. Retrieve/generate only needed local visuals, then author the complete editable SceneSpec.",
            "render": "Render the current revision before making any further design judgment.",
            "diagnostics": "Run deterministic diagnostics on the freshly rendered revision. Repair geometry only if evidence requires it.",
            "visual_review": "Request the independent visual critic on the current raster and source sketch.",
            "local_repair": "Inspect the named failing regions. Rebuild compound components or patch locally; prefer consolidation over adding atoms.",
            "export": "Preserve the accepted candidate and export editable SVG and PPT outputs.",
            "acceptance": "Request independent final acceptance for the exported current revision.",
            "finish": "Call finish with a concise factual summary. Do not modify the accepted visual.",
        }[phase]
        return (
            f"CURRENT PHASE: {phase}\n{guidance}\n"
            "The durable state and plan are available through inspect_state. Use the smallest useful tool set for this phase."
        )

    def _evolution_failures(self) -> tuple[list[str], list[str]]:
        """Read evidence selectors from the current critic, never task IDs."""
        reports = getattr(self.backend.state, "critic_reports", [])
        latest = reports[-1] if reports and isinstance(reports[-1], dict) else {}
        types, regions = set(), set()
        for item in latest.get("failing_regions", []):
            if not isinstance(item, dict):
                continue
            types.update(str(value) for value in item.get("failure_types", []) if value)
            region = item.get("region_id") or item.get("id")
            if region:
                regions.add(str(region))
        return sorted(types), sorted(regions)

    def _evolution_task_features(self) -> dict[str, Any]:
        """Observable structural features for task-conditioned context."""
        state = self.backend.state
        raw_contract = getattr(state, "contract", None)
        raw_scene = getattr(state, "scene", None)
        raw_reports = getattr(state, "critic_reports", None)
        contract = raw_contract if isinstance(raw_contract, dict) else {}
        scene = raw_scene if isinstance(raw_scene, dict) else {}
        reports = raw_reports if isinstance(raw_reports, list) else []
        latest = reports[-1] if reports and isinstance(reports[-1], dict) else {}
        def count(mapping, key):
            value = mapping.get(key, [])
            return len(value) if isinstance(value, list) else 0
        return {
            "region_count": max(count(contract, "regions"), count(scene, "regions")),
            "component_count": max(count(contract, "components"), count(scene, "components")),
            "element_count": count(scene, "elements"),
            "visual_slot_count": count(contract, "visual_slots"),
            "failing_region_count": count(latest, "failing_regions"),
            "revision": getattr(state, "revision", 0),
            "diagnostics_passed": bool((getattr(state, "diagnostics", None) or {}).get("passed")) if isinstance(getattr(state, "diagnostics", None), dict) else False,
        }

    def _evolution_inspection_requirement(self) -> set[str]:
        from scientific_fig_agent.automation.evolution_runtime import active_policy
        policy = active_policy()
        if not policy:
            return set()
        phase = self._phase()
        key = (phase, self.backend.state.revision)
        inspected = getattr(self, "_evolution_inspected", {})
        if inspected.get(key, float("inf")) < getattr(self, "_evolution_request_index", 0):
            return set()
        if phase == "local_repair" and (policy["repair"]["inspection"] == "named_region_first"
                                        or policy["verification"]["schedule"] == "inspect_before_mutation"):
            return {"inspect_scene", "inspect_regions"}
        if phase == "assets_and_build" and policy["verification"]["schedule"] == "inspect_before_mutation":
            return {"inspect_contract"}
        return set()

    def _evolution_request_context(self, tools: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        """Shared provider boundary: subclasses cannot accidentally skip experience."""
        from scientific_fig_agent.automation.evolution_runtime import active_policy, stage_guidance
        if not active_policy():
            return "", tools
        self._evolution_request_index = getattr(self, "_evolution_request_index", 0) + 1
        failure_types, regions = self._evolution_failures()
        context = stage_guidance(self._phase(), failure_types=failure_types,
                                 available_tools=[tool["function"]["name"] for tool in tools
                                                  if isinstance(tool, dict)
                                                  and isinstance(tool.get("function"), dict)
                                                  and tool["function"].get("name")],
                                 task_features_override=self._evolution_task_features())
        required = self._evolution_inspection_requirement()
        if required:
            available = {tool["function"]["name"] for tool in tools}
            if not required.intersection(available):
                raise RuntimeError("policy inspection prerequisite has no available inspection tool")
            tools = [tool for tool in tools if tool["function"]["name"] in required | {"inspect_state", "update_plan"}]
        context["text"] += ("\nCritic-named region IDs: " + ", ".join(regions)) if regions else ""
        from scientific_fig_agent.automation.experience_control import request_context
        executable_context, tools = request_context(self, tools)
        if executable_context:
            context["text"] += "\n" + executable_context
        self.events.append("experience_guidance_applied", {
            "phase": self._phase(), "revision": self.backend.state.revision,
            "request_index": self._evolution_request_index,
            "experience_sha256": context["experience_sha256"], "rule_ids": context["rule_ids"],
            "failure_types": failure_types, "strategies": context["strategies"],
            "selected_tools": [tool["function"]["name"] for tool in tools],
            "required_inspection": sorted(required), "guidance_kind": "advisory",
            "guidance_sha256": hashlib.sha256(context["text"].encode()).hexdigest(),
            "guidance_text": context["text"],
        })
        return context["text"], tools

    def _update_plan(self, args: dict[str, Any]) -> dict[str, Any]:
        values = args.get("plan")
        if not isinstance(values, list) or not values:
            return {"ok": False, "error": "plan must be a non-empty list"}
        normalized = []
        for item in values:
            if not isinstance(item, dict):
                return {"ok": False, "error": "each plan item must be an object"}
            status = str(item.get("status") or "")
            if status not in {"pending", "in_progress", "completed"}:
                return {"ok": False, "error": f"invalid plan status: {status}"}
            normalized.append({"step": str(item.get("step") or "").strip(), "status": status})
        active = sum(1 for item in normalized if item["status"] == "in_progress")
        remaining = any(item["status"] != "completed" for item in normalized)
        if remaining and active != 1:
            return {"ok": False, "error": "exactly one plan item must be in_progress while work remains"}
        self.plan = normalized
        self.plan_path.write_text(json.dumps(normalized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"ok": True, "plan": normalized}

    def _inspect_state(self, _: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, **self._state_summary()}

    def _contract_inspection_schema(self) -> dict[str, Any]:
        if not self._draft_patch_enabled():
            return self._object_schema({})
        return self._object_schema({
            "paths": {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 256},
                "description": "Optional JSON Pointer paths, e.g. /visual_slots or /semantic_relations; empty means the whole contract."},
            "cursor": {"type": "string", "maxLength": 8192,
                "description": "Return next_cursor unchanged to read the next page of the same immutable contract selection."},
            "page_chars": {"type": "integer", "minimum": 512, "maximum": 8000,
                "description": "Optional upper bound on serialized JSON fragment characters; the response is also bounded after escaping."},
        })

    @staticmethod
    def _contract_pointer(value: Any, pointer: str) -> Any:
        if pointer == "":
            return value
        if not pointer.startswith("/"):
            raise ValueError("JSON Pointer must start with /")
        for raw in pointer[1:].split("/"):
            if "~" in raw.replace("~0", "").replace("~1", ""):
                raise ValueError("Invalid JSON Pointer escape")
            key = raw.replace("~1", "/").replace("~0", "~")
            if isinstance(value, dict) and key in value:
                value = value[key]
            elif isinstance(value, list) and key.isascii() and key.isdigit() and str(int(key)) == key and int(key) < len(value):
                value = value[int(key)]
            else:
                raise ValueError("Path does not exist")
        return value

    def _inspect_contract(self, args: dict[str, Any]) -> dict[str, Any]:
        contract = self.backend.state.contract
        legacy = {"ok": bool(contract), "contract": contract}
        if not self._draft_patch_enabled() or not contract:
            return legacy
        # Small default results remain byte-for-byte compatible. Large results
        # must not become a path-only placeholder in _compact_tool_result.
        if not args and len(json.dumps(legacy, ensure_ascii=False)) <= 12000:
            return legacy
        canonical = json.dumps(contract, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        index = [{"path": "/" + str(key).replace("~", "~0").replace("/", "~1"),
                  "type": "object" if isinstance(value, dict) else "array" if isinstance(value, list) else type(value).__name__,
                  "size": len(value) if isinstance(value, (dict, list, str)) else 1}
                 for key, value in contract.items()]
        try:
            cursor = args.get("cursor")
            state = None
            if cursor:
                if not isinstance(cursor, str) or len(cursor) > 8192:
                    raise ValueError("Invalid inspection cursor")
                state = json.loads(base64.urlsafe_b64decode(cursor.encode()).decode())
                if not isinstance(state, dict) or state.get("sha256") != digest:
                    raise ValueError("Contract changed or inspection cursor is stale")
            paths = (state["paths"] if state else args.get("paths")) or [""]
            if (not isinstance(paths, list) or len(paths) > 8
                    or any(not isinstance(p, str) or len(p) > 256 for p in paths)):
                raise ValueError("Use at most eight JSON Pointer paths of at most 256 characters")
            paths = list(dict.fromkeys(paths))
            if state and "paths" in args and (args["paths"] or [""]) != paths:
                raise ValueError("Cursor and requested paths disagree")
            requested_size = state["page_chars"] if state else args.get("page_chars", 8000)
            if not isinstance(requested_size, int) or isinstance(requested_size, bool) or not 512 <= requested_size <= 8000:
                raise ValueError("page_chars must be an integer between 512 and 8000")
            if state and "page_chars" in args and args["page_chars"] != requested_size:
                raise ValueError("Keep page_chars unchanged when following a cursor")
            selected, missing = {}, []
            for path in paths:
                try:
                    selected[path] = self._contract_pointer(contract, path)
                except ValueError as exc:
                    missing.append({"path": path, "error": str(exc)})
            document = {"selected": selected}
            # Unusually large field names must not make even the index
            # unpageable. Their complete index then lives in the paged document.
            external_index = index
            index_in_document = len(json.dumps(index, ensure_ascii=False)) > 2500
            if index_in_document:
                document["index"] = index
                external_index = {"field_count": len(index), "location": "paged document.index"}
            serialized = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            offset = state["offset"] if state else 0
            if not isinstance(offset, int) or isinstance(offset, bool) or not 0 <= offset < len(serialized):
                raise ValueError("Invalid inspection page offset")

            def result(end: int) -> dict[str, Any]:
                next_cursor = None
                if end < len(serialized):
                    next_state = {"sha256": digest, "paths": paths, "offset": end, "page_chars": requested_size}
                    next_cursor = base64.urlsafe_b64encode(json.dumps(next_state, separators=(",", ":")).encode()).decode()
                return {"ok": bool(selected), "inspection_mode": "paged_json", "contract_sha256": digest,
                    "index": external_index, "index_in_document": index_in_document, "paths": paths,
                    "missing_paths": missing,
                    "page": {"encoding": "json_fragment", "offset": offset, "end": end,
                             "total_characters": len(serialized), "text": serialized[offset:end]},
                    "next_cursor": next_cursor, "complete": next_cursor is None,
                    "next_arguments": {"cursor": next_cursor} if next_cursor else None,
                    "reading_guide": "Read requested paths or follow next_cursor. Concatenate page.text in offset order for this contract hash, then parse the JSON document.selected mapping. Fragments may end inside a string; no scientific content is omitted."}

            # Bound the actual outer JSON, including escaped quotes/backslashes,
            # metadata and cursor. A single very long string remains retrievable.
            low, high = offset + 1, min(len(serialized), offset + requested_size)
            best = None
            while low <= high:
                end = (low + high) // 2
                candidate = result(end)
                if len(json.dumps(candidate, ensure_ascii=False)) <= 12000:
                    best, low = candidate, end + 1
                else:
                    high = end - 1
            if best is None:
                raise ValueError("Inspection metadata is too large; request the root or fewer shorter paths")
            return best
        except (ValueError, TypeError, KeyError, UnicodeError) as exc:
            retry_arguments = None
            if str(exc) == "Keep page_chars unchanged when following a cursor":
                # The cursor already encodes a validated page size. Give an
                # exact correction instead of sending the model to page zero.
                retry_arguments = {"cursor": cursor}
            return {"ok": False, "inspection_mode": "paged_json", "contract_sha256": digest,
                    "error": str(exc)[:300], "retry_arguments": retry_arguments,
                    "hint": "Use retry_arguments if provided. Otherwise use valid JSON Pointer paths or a fresh inspection; never reuse a stale cursor."}

    def _inspect_scene(self, args: dict[str, Any]) -> dict[str, Any]:
        scene = self.backend.state.scene
        if not scene:
            return {"ok": False, "error": "no scene"}
        region_ids = {str(value) for value in args.get("region_ids", [])}
        component_ids = {str(value) for value in args.get("component_ids", [])}
        from scientific_fig_agent.automation.evolution_runtime import active_policy
        policy = active_policy()
        scoped = bool(policy and self._phase() == "local_repair" and policy["repair"]["context_scope"] == "named_region")
        if scoped:
            _, named = self._evolution_failures()
            if not named:
                return {"ok": False, "error": "named_region inspection requires critic region evidence"}
            region_ids = set(named) if not region_ids else region_ids.intersection(named)
            if not region_ids:
                return {"ok": False, "error": "requested regions are outside the current critic evidence"}
        elements = [
            item for item in scene.get("elements", [])
            if (not region_ids or str(item.get("region_id")) in region_ids)
            and (not component_ids or str(item.get("component_id")) in component_ids)
        ]
        result = {
            "ok": True,
            "regions": [item for item in scene.get("regions", []) if not region_ids or str(item.get("id")) in region_ids],
            "components": [item for item in scene.get("components", []) if not component_ids or str(item.get("id")) in component_ids],
            "elements": elements,
        }
        if scoped:
            ids = {str(item.get("id")) for item in elements}
            adjacent = []
            for item in scene.get("elements", []):
                if item in elements:
                    continue
                # Connector schemas vary; keep any relation whose endpoint
                # names a scoped element/component. Do not alter geometry.
                endpoints = [item.get(key) for key in ("source_id", "target_id", "from_id", "to_id", "source", "target", "from", "to")]
                endpoint_ids = {str(value.get("id") or value.get("element_id") or value.get("component_id"))
                                if isinstance(value, dict) else str(value) for value in endpoints if value is not None}
                local_components = {str(value.get("component_id")) for value in elements if value.get("component_id")}
                if endpoint_ids.intersection(ids | local_components | region_ids):
                    adjacent.append(item)
            result["boundary_connectors"] = adjacent
            result["components"] = [item for item in result["components"] if str(item.get("region_id")) in region_ids]
            result["inspection_scope"] = "critic_named_regions_and_boundary_connectors"
        return result

    def _inspect_regions(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self.backend.state.preview or not self.backend.state.contract:
            return {"ok": False, "error": "render and contract required"}
        requested = {str(value) for value in args.get("region_ids", [])}
        montage = self.backend._region_montage()
        if not montage:
            return {"ok": False, "error": "could not build region montage"}
        self.backend.last_extra_images = [("REGION SKETCH VERSUS CURRENT RENDER", montage)]
        return {"ok": True, "region_ids": sorted(requested), "montage": str(montage)}

    def _tool_defs(self) -> dict[str, ToolDef]:
        obj = self._object_schema
        bbox = {
            "type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
            "description": "Absolute canvas coordinates [x, y, width, height].",
        }
        region_schema = obj({
            "id": {"type": "string"},
            "label": {"type": "string"},
            "role": {"type": "string"},
            "bbox": bbox,
            "level": {"type": "integer", "enum": [1]},
        }, ["id", "label", "role", "bbox", "level"])
        component_schema = obj({
            "id": {"type": "string"},
            "region_id": {"type": "string", "description": "ID of exactly one first-level region."},
            "parent_component_id": {"type": ["string", "null"]},
            "type": {"type": "string"},
            "bbox": bbox,
            "importance": {"type": "string", "enum": ["primary", "secondary", "supporting"]},
            "render_strategy": {
                "type": "string", "enum": ["native", "image2_icon", "uploaded_photo", "hybrid"],
            },
        }, ["id", "region_id", "parent_component_id", "type", "bbox", "importance", "render_strategy"])
        relation_schema = {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "source": {"type": "string"},
                "target": {"type": "string"},
                "type": {"type": "string"},
                "label": {"type": "string"},
            },
            "required": ["id", "source", "target", "type"],
            "additionalProperties": True,
        }
        alignment_group_schema = obj({
            "id": {"type": "string"},
            "component_ids": {"type": "array", "items": {"type": "string"}, "minItems": 2},
            "axis": {
                "type": "string",
                "enum": ["left", "center_x", "right", "top", "center_y", "bottom", "width", "height"],
            },
            "tolerance": {"type": "number", "minimum": 0},
        }, ["id", "component_ids", "axis", "tolerance"])
        scale_group_schema = obj({
            "id": {"type": "string"},
            "component_ids": {"type": "array", "items": {"type": "string"}, "minItems": 2},
            "metric": {"type": "string", "enum": ["area", "width", "height", "dominant_visual_area"]},
            "ratio_limit": {"type": "number", "minimum": 1},
        }, ["id", "component_ids", "metric", "ratio_limit"])
        corridor_schema = obj({
            "id": {"type": "string"},
            "bbox": bbox,
            "purpose": {"type": "string"},
        }, ["id", "bbox", "purpose"])
        density_schema = obj({
            "component_id": {"type": "string"},
            "target": {
                "type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                "minItems": 2, "maxItems": 2,
                "description": "Minimum and maximum occupied-area ratio [min, max].",
            },
        }, ["component_id", "target"])
        layout_schema = obj({
            "primary_axis": {"type": "string", "enum": ["horizontal", "vertical", "layered", "radial", "freeform"]},
            "alignment_groups": {"type": "array", "items": alignment_group_schema},
            "scale_groups": {"type": "array", "items": scale_group_schema},
            "connector_corridors": {"type": "array", "items": corridor_schema},
            "component_density_targets": {"type": "array", "items": density_schema},
            "reduction_policy": {"type": "string", "minLength": 1},
        }, [
            "primary_axis", "alignment_groups", "scale_groups", "connector_corridors",
            "component_density_targets", "reduction_policy",
        ])
        contract_schema = {
            "type": "object",
            "properties": {
                "canvas": obj({
                    "width": {"type": "number", "minimum": 1},
                    "height": {"type": "number", "minimum": 1},
                    "background": {"type": "string"},
                }, ["width", "height"]),
                "reading_order": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                "regions": {
                    "type": "array", "items": region_schema, "minItems": 2, "maxItems": 7,
                    "description": (
                        "Main narrative units. For coordinated swimlanes or repeated-stage roadmaps, use stage "
                        "columns/main modules here; do not use title bands or whole-lane backgrounds as regions."
                    ),
                },
                "components": {
                    "type": "array", "items": component_schema, "minItems": 2,
                    "description": "Each region must own 1-6 compound components via region_id.",
                },
                "semantic_relations": {"type": "array", "items": relation_schema},
                "palette": {"type": "object", "additionalProperties": {"type": "string"}},
                "typography": {"type": "object", "additionalProperties": True},
                "asset_queries": {"type": "array", "items": {"type": "string"}},
                "protected_anchors": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
                "layout_system": layout_schema,
            },
            "required": [
                "canvas", "reading_order", "regions", "components", "semantic_relations", "palette",
                "typography", "asset_queries", "protected_anchors", "layout_system",
            ],
            "additionalProperties": True,
        }
        scene_region_schema = obj({
            "id": {"type": "string"},
            "label": {"type": "string"},
            "bbox": bbox,
            "level": {"type": "integer", "enum": [1]},
        }, ["id", "label", "bbox", "level"])
        scene_component_schema = obj({
            "id": {"type": "string"},
            "region_id": {"type": "string"},
            "type": {"type": "string"},
            "bbox": bbox,
            "render_strategy": {
                "type": "string", "enum": ["native", "image2_icon", "uploaded_photo", "hybrid"],
            },
        }, ["id", "region_id", "type", "bbox", "render_strategy"])
        point_array = {
            "type": "array",
            "items": {
                "type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
            },
            "minItems": 2,
        }
        element_schema = {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "type": {
                    "type": "string", "enum": ["rect", "ellipse", "text", "image", "connector", "tokenRow", "polygon"],
                    "description": (
                        "Use connector for every straight/polyline/path-like line. Use polygon for filled polygonal "
                        "marks. Complex curved scientific objects must use reviewed local image assets, not SVG path."
                    ),
                },
                "region_id": {"type": "string", "description": "Must exactly match a contract region ID."},
                "component_id": {"type": "string", "description": "Must exactly match a component in the same region."},
                "z": {"type": "number"},
                "layout_role": {
                    "type": "string",
                    "enum": [
                        "content", "canvas_background", "global_title", "lane_frame", "region_frame",
                        "cross_region_connector",
                    ],
                },
                "x": {"type": "number"}, "y": {"type": "number"},
                "w": {"type": "number", "exclusiveMinimum": 0},
                "h": {"type": "number", "exclusiveMinimum": 0},
                "rx": {"type": "number", "minimum": 0},
                "fill": {"type": "string"}, "stroke": {"type": "string"},
                "strokeWidth": {"type": "number", "minimum": 0},
                "text": {"type": "string"},
                "lines": {"type": "array", "items": {"type": "string"}},
                "runs": {"type": "array", "minItems": 1, "description":
                    "One single-line editable label; include spaces explicitly, attach sub/superscripts with baselineShift. "
                    "Do not split a label and its symbol into independent positioned elements.",
                    "items": {"type": "object", "required": ["text"], "additionalProperties": False,
                              "properties": {"text": {"type": "string"},
                                  "baselineShift": {"type": "string", "enum": ["baseline", "sub", "super"]},
                                  "fontScale": {"type": "number", "minimum": 0.35, "maximum": 2},
                                  "bold": {"type": "boolean"}, "italic": {"type": "boolean"},
                                  "fill": {"type": "string"}}}},
                "fontFamily": {"type": "string"},
                "fontSize": {"type": "number", "minimum": 8},
                "bold": {"type": "boolean"},
                "align": {"type": "string", "enum": ["left", "middle", "right"]},
                "lineHeight": {"type": "number", "minimum": 8},
                "src": {"type": "string", "description": "Run-relative reviewed asset path such as assets/asset_03.png."},
                "fit": {"type": "string", "enum": ["contain", "cover"]},
                "points": point_array,
                "dash": {"type": "string"},
                "arrow": {"type": "boolean"},
                "marker": {"type": "string"},
                "count": {"type": "integer", "minimum": 1},
                "size": {"type": "number", "exclusiveMinimum": 0},
                "gap": {"type": "number", "minimum": 0},
                "shape": {"type": "string", "enum": ["rect", "circle"]},
                "semantic_concept": {"type": "string"},
                "role": {"type": "string"},
            },
            "required": ["id", "type", "region_id", "component_id", "z", "layout_role"],
            # Enforce the geometry fields described below at the schema level
            # for image/rect/ellipse/text elements.  Previously this was only
            # prose, so an image could omit ``w`` and later be interpreted by
            # the V10 slot validator as a zero-size asset.
            "allOf": [
                {"if": {"properties": {"type": {"const": "image"}}},
                 "then": {"required": ["x", "y", "w", "h", "src", "fit"]}},
                {"if": {"properties": {"type": {"enum": ["rect", "ellipse", "text"]}}},
                 "then": {"required": ["x", "y", "w", "h"]}},
                {"if": {"properties": {"type": {"enum": ["connector", "polygon"]}}},
                 "then": {"required": ["points"]}},
            ],
            "additionalProperties": False,
            "description": (
                "Type-specific requirements: rect/ellipse/text/image need x,y,w,h; text also needs native text and "
                "fontSize; image needs src and fit; connector/polygon need points; tokenRow needs x,y,count,size,gap,shape."
            ),
        }
        scene_schema = obj({
            "canvas": obj({
                "width": {"type": "number", "minimum": 1},
                "height": {"type": "number", "minimum": 1},
                "background": {"type": "string"},
            }, ["width", "height", "background"]),
            "metadata": {"type": "object", "additionalProperties": True},
            "regions": {
                "type": "array", "items": scene_region_schema, "minItems": 2, "maxItems": 7,
                "description": "Copy every contract region exactly once with the same ID and bbox.",
            },
            "components": {
                "type": "array", "items": scene_component_schema, "minItems": 2,
                "description": "Copy every contract component exactly once with the same ID, region_id and bbox.",
            },
            "elements": {"type": "array", "items": element_schema, "minItems": 1},
            "markerColors": {"type": "object", "additionalProperties": {"type": "string"}},
        }, ["canvas", "metadata", "regions", "components", "elements", "markerColors"])
        defs = {
            "update_plan": ToolDef("update_plan", "Persist the current task plan; exactly one item is in progress while work remains.", obj({
                "plan": {"type": "array", "items": {"type": "object", "properties": {
                    "step": {"type": "string"}, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                }, "required": ["step", "status"], "additionalProperties": False}},
            }, ["plan"]), self._update_plan),
            "inspect_state": ToolDef("inspect_state", "Read the durable figure state, diagnostics, latest critic and task plan.", obj({}), self._inspect_state, True),
            "inspect_contract": ToolDef("inspect_contract", "Read the complete saved figure/composition contract."
                + (" Large contracts have a field index and bounded JSON pages; use paths or next_cursor until all needed scientific fields are read." if self._draft_patch_enabled() else ""),
                self._contract_inspection_schema(), self._inspect_contract, True),
            "inspect_scene": ToolDef("inspect_scene", "Read selected scene regions/components and their editable atomic elements.", obj({
                "region_ids": {"type": "array", "items": {"type": "string"}},
                "component_ids": {"type": "array", "items": {"type": "string"}},
            }), self._inspect_scene, True),
            "inspect_regions": ToolDef("inspect_regions", "Create and observe a sketch-versus-render regional montage.", obj({
                "region_ids": {"type": "array", "items": {"type": "string"}},
            }), self._inspect_regions),
            "save_contract": ToolDef("save_contract", (
                "Save the hierarchical scientific and executable composition contract. Use exact schema field names. "
                "Every top-level region needs 1-6 components. In coordinated swimlane/roadmap figures, stage columns "
                "are regions while title/lane frames/shared rails remain global layout frames."
            ), obj({
                "contract": contract_schema,
            }, ["contract"]), self.backend._save_contract),
            "search_assets": ToolDef("search_assets", "Search reviewed Image2/pool assets and return a contact sheet.", obj({
                "queries": {"type": "array", "items": {"type": "string"}},
                "limit_per_query": {"type": "integer", "minimum": 1, "maximum": 12},
            }, ["queries"]), self.backend._search_assets),
            "generate_icon": ToolDef("generate_icon", "Generate one no-text local Image2 scientific icon for a missing slot.", obj({
                "asset_id": {"type": "string"}, "concept": {"type": "string"},
                "reference_crop_bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            }, ["asset_id", "concept"]), self.backend._generate_icon),
            "write_scene": ToolDef("write_scene", (
                "Write the complete editable SceneSpec using only the exposed canonical primitives. Copy contract "
                "regions/components exactly. Every element, including global frames and connectors, carries a valid "
                "region_id, component_id, z and layout_role. Use x/y/w/h, never width/height; use connector points "
                "instead of line/polyline/path; inline text styling rather than a named style table."
            ), obj({
                "scene": scene_schema,
            }, ["scene"]), self.backend._write_scene),
            "render_scene": ToolDef("render_scene", "Render the current SceneSpec to editable SVG and a raster observation.", obj({}), self.backend._render_scene),
            "run_diagnostics": ToolDef("run_diagnostics", "Run geometry, text, containment, density, alignment and scale diagnostics.", obj({}), self.backend._run_diagnostics),
            "request_visual_critic": ToolDef("request_visual_critic", "Run the independent strong visual critic on source versus current raster.", obj({}), self.backend._request_visual_critic),
            "patch_scene": ToolDef("patch_scene", (
                "Apply atomic edits only inside critic-named failing regions. Replacement/addition values use the "
                "same canonical element schema as write_scene: no path/line/polyline, named styles or width/height aliases."
            ), obj({
                "target_region_ids": {"type": "array", "items": {"type": "string"}},
                "ops": {"type": "array", "items": obj({
                    "op": {"type": "string", "enum": ["add", "replace", "remove"]},
                    "id": {"type": "string"},
                    "value": element_schema,
                }, ["op"])},
            }, ["target_region_ids", "ops"]), self.backend._patch_scene),
            "rebuild_components": ToolDef("rebuild_components", (
                "Atomically rebuild failed compound components while preserving parent geometry and global topology. "
                "Use only canonical editable element primitives from write_scene and keep every new atom inside its "
                "parent component bbox unless it is an explicitly declared global/cross-region layout role."
            ), obj({
                "target_region_ids": {"type": "array", "items": {"type": "string"}},
                "components": {"type": "array", "items": obj({
                    "component_id": {"type": "string"},
                    "elements": {"type": "array", "items": element_schema, "minItems": 1},
                }, ["component_id", "elements"])},
            }, ["target_region_ids", "components"]), self.backend._rebuild_components),
            "export_outputs": ToolDef("export_outputs", "Export current accepted revision as editable SVG and PPT with previews.", obj({}), self.backend._export_outputs),
            "request_acceptance": ToolDef("request_acceptance", "Run independent final semantic, visual and editability acceptance.", obj({}), self.backend._request_acceptance),
            "finish": ToolDef("finish", "Finish only after all current-revision gates and exports pass.", obj({
                "summary": {"type": "string"},
            }, ["summary"]), self.backend._finish),
        }
        return defs

    def _available_names(self) -> list[str]:
        phase = self._phase()
        shared = ["inspect_state", "update_plan"]
        return shared + {
            "contract": ["save_contract"],
            "assets_and_build": ["inspect_contract", "search_assets", "generate_icon", "write_scene"],
            "render": ["inspect_contract", "inspect_scene", "render_scene"],
            "diagnostics": ["inspect_scene", "run_diagnostics"],
            "visual_review": ["inspect_scene", "inspect_regions", "request_visual_critic"],
            "local_repair": ["inspect_contract", "inspect_scene", "inspect_regions", "search_assets", "generate_icon", "patch_scene", "rebuild_components"],
            "export": ["inspect_state", "export_outputs"],
            "acceptance": ["inspect_state", "request_acceptance"],
            "finish": ["inspect_state", "finish"],
        }[phase]

    def _compact_tool_result(self, call_id: str, result: dict[str, Any]) -> str:
        raw = json.dumps(result, ensure_ascii=False)
        if len(raw) <= 14000:
            return raw
        directory = self.run_dir / "tool_outputs"
        directory.mkdir(exist_ok=True)
        path = directory / f"{call_id}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if result.get("mode") == "draft_patch_v1" or result.get("contract_edit_mode") == "draft_patch_v1":
            # Inspection progress is recorded when a page is returned. Replacing
            # that page with a list of keys would falsely count unseen fields as
            # read and remove the inspection tool before a model could repair it.
            # ContractDraftStore already bounds selected fields and error pages;
            # retain those and the complete compact index even above this soft
            # generic limit. Full contracts remain only in the durable store.
            compact = dict(result)
            getter = getattr(self, "_contract_draft_store", None)
            if result.get("contract_edit_mode") == "draft_patch_v1" and callable(getter):
                current_summary = getter().summary()
                # Multiple serialized mutations may share one assistant turn.
                # A later mutation's head must never relabel this earlier result.
                if current_summary.get("draft_sha256") == result.get("draft_sha256"):
                    compact.update(current_summary)
                    compact.pop("representation_errors", None)
                    compact.pop("errors", None)
            for key in ("region_ids", "component_ids", "repair_guidance"):
                compact.pop(key, None)  # Already in durable-draft session memory.
            if isinstance(compact.get("repair_context"), dict):
                context = dict(compact["repair_context"])
                context["related_fields"] = {p: v for p, v in context.get("related_fields", {}).items()
                    if p not in compact.get("selected", {})}
                compact["repair_context"] = context
            compact.update(full_output_path=str(path),
                compact_scope="Complete error index and returned inspection page preserved; registries/guidance are in durable session memory.")
            return json.dumps(compact, ensure_ascii=False)
        summary = {
            "ok": result.get("ok"),
            "truncated": True,
            "full_output_path": str(path),
            "keys": sorted(result),
            "counts": {
                key: len(value) for key, value in result.items() if isinstance(value, list)
            },
        }
        return json.dumps(summary, ensure_ascii=False)

    def _execute_call(self, tool: ToolDef, call_id: str, arguments: str) -> tuple[dict[str, Any], list[tuple[str, Path]]]:
        from scientific_fig_agent.automation.experience_control import execute_call
        return execute_call(self, tool, call_id, arguments, self._execute_call_uncontrolled)

    def _tool_loop_signature(self, tool: ToolDef, args: dict[str, Any]) -> str:
        signature = tool.name + ":" + json.dumps(args, sort_keys=True, ensure_ascii=False)
        # These two parameterless tools advance code-owned durable cursors.
        # Equal JSON arguments can therefore request different evidence pages.
        # Bind only an actually pending page to its current identity/cursor;
        # completed, stalled, malformed and ordinary tools keep the old guard.
        if tool.name not in {"read_repair_context", "read_repair_state"} or args:
            return signature
        getter = getattr(self, "_repair_progress", None)
        if not callable(getter):
            return signature
        progress = getter()
        if tool.name == "read_repair_context":
            cursor = progress.data.get("offset")
            pending = progress.data.get("read_complete") is False
            generation = None
        else:
            refresh = progress.data.get("state_refresh") or {}
            packet = refresh.get("packet") or {}
            cursor = refresh.get("offset")
            pending = (refresh.get("required") is True and refresh.get("read_complete") is False
                       and packet.get("state_identity") == progress.key
                       and packet.get("revision") == progress.revision)
            generation = refresh.get("generation")
        if (not pending or type(cursor) is not int or cursor < 0 or
                not isinstance(progress.key, str) or not progress.key):
            return signature
        return signature + ":durable_page:" + json.dumps({
            "identity": progress.key, "revision": progress.revision,
            "cursor": cursor, "generation": generation,
        }, sort_keys=True, ensure_ascii=False)

    def _execute_call_uncontrolled(self, tool: ToolDef, call_id: str, arguments: str) -> tuple[dict[str, Any], list[tuple[str, Path]]]:
        try:
            args = json.loads(arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("tool arguments must be an object")
            from scientific_fig_agent.automation.evolution_runtime import active_policy, validate_numeric_enums
            if active_policy() and str(getattr(self, "_evolution_last_request_model", self.model)).startswith("gemini-"):
                validate_numeric_enums(tool.schema, args)
        except Exception as exc:
            return {"ok": False, "error": f"invalid tool arguments: {exc}"}, []
        mutation_tools = {"write_scene", "patch_scene", "patch_scene_draft", "rebuild_components", "compose_component", "replace_region_assembly", "reflow_components"}
        required = self._evolution_inspection_requirement()
        if required and tool.name in mutation_tools:
            result = {"ok": False, "error": "policy requires inspection in a prior tool turn before mutation",
                      "required_tools": sorted(required), "policy_blocked": True}
            self.events.append("policy_tool_blocked", {"tool": tool.name, "call_id": call_id, **result})
            return result, []
        if required and self._phase() == "local_repair" and tool.name in {"inspect_scene", "inspect_regions"}:
            _, named_regions = self._evolution_failures()
            if named_regions:
                requested = {str(item) for item in args.get("region_ids", [])}
                if requested and not requested.issubset(named_regions):
                    return {"ok": False, "error": "inspection must address current critic-named regions"}, []
                args["region_ids"] = sorted(requested or set(named_regions))
        signature = self._tool_loop_signature(tool, args)
        repeated = sum(1 for value in self.tool_signatures[-5:] if value == signature)
        self.tool_signatures.append(signature)
        if repeated >= 2:
            return {
                "ok": False,
                "error": "doom-loop guard: identical tool call repeated three times; inspect state and choose a different strategy",
            }, []
        started = time.perf_counter()
        try:
            result = tool.handler(args)
        except Exception as exc:
            if getattr(exc, "_scifig_stream_recovery_child_failure", False):
                # A failed replacement already consumed its bounded recovery
                # allowance. Ordinary tool feedback must not authorize another
                # controller turn for that interrupted operation.
                raise
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if tool.name in required and result.get("ok") is True:
            inspected = getattr(self, "_evolution_inspected", {})
            inspected[(self._phase(), self.backend.state.revision)] = getattr(self, "_evolution_request_index", 0)
            self._evolution_inspected = inspected
        images = list(self.backend.last_extra_images)
        self.backend.last_extra_images = []
        self.events.append("tool_result", {
            "call_id": call_id, "tool": tool.name, "arguments": args,
            "result": result, "latency_seconds": round(time.perf_counter() - started, 3),
        })
        # Native tool calls previously bypassed the backend event list, so
        # context rotation forgot concrete errors although transcripts had them.
        if not hasattr(self.backend.state, 'tool_events'):
            self.backend.state.tool_events = []
        self.backend.state.tool_events.append({'action': tool.name, 'result': {
            key: result[key] for key in ('ok', 'error', 'errors', 'visual_slot_binding_errors', 'draft_sha256')
            if key in result}})
        self.backend.state.save_state()
        return result, images

    def _execute_calls(self, calls: list[Any], definitions: dict[str, ToolDef]) -> tuple[list[dict[str, Any]], list[tuple[str, Path]]]:
        outputs: dict[str, tuple[dict[str, Any], list[tuple[str, Path]]]] = {}
        read_calls = [call for call in calls if definitions[call.function.name].read_only]
        write_calls = [call for call in calls if not definitions[call.function.name].read_only]
        if read_calls:
            with ThreadPoolExecutor(max_workers=min(4, len(read_calls))) as pool:
                futures = {
                    pool.submit(self._execute_call, definitions[call.function.name], call.id, call.function.arguments): call
                    for call in read_calls
                }
                for future in as_completed(futures):
                    outputs[futures[future].id] = future.result()
        for call in write_calls:
            outputs[call.id] = self._execute_call(
                definitions[call.function.name], call.id, call.function.arguments
            )
        messages = []
        images: list[tuple[str, Path]] = []
        for call in calls:
            result, extra = outputs[call.id]
            messages.append({
                "role": "tool", "tool_call_id": call.id,
                "content": self._compact_tool_result(call.id, result),
            })
            images.extend(extra)
        return messages, images

    def _write_memory(self) -> dict[str, Any]:
        state = self._state_summary()
        failures = []
        for event in self.backend.state.tool_events[-20:]:
            result = event.get("result") or {}
            if result.get("ok") is False:
                failures.append({"action": event.get("action"), "error": result.get("error") or result.get("errors")})
        memory = {
            "schema": "scientific_figure_session_memory/v1",
            "current_state": state,
            "task_specification": {
                "title": self.input_payload.get("title"),
                "figure_type": self.input_payload.get("figure_type"),
                "prompt": self.input_payload.get("prompt"),
            },
            "files_and_artifacts": {
                "contract": str(self.run_dir / "figure_contract.json"),
                "scene": str(self.run_dir / "scene.json"),
                "render": str(self.run_dir / "final.png"),
                "svg": str(self.run_dir / "final.svg"),
                "pptx": str(self.run_dir / "final.pptx"),
            },
            "errors_and_corrections": failures[-8:],
            "rules_to_preserve": [
                "source sketch geometry/topology is authoritative",
                "visible text/charts/connectors remain native and editable",
                "only local scientific visuals use raster assets",
                "repair only critic-named failing parent regions",
                "preserve the best accepted candidate",
            ],
        }
        self.memory_path.write_text(json.dumps(memory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return memory

    def _estimated_context_chars(self) -> int:
        def estimate(value: Any) -> int:
            if isinstance(value, str):
                if value.startswith("data:image/"):
                    return 6000
                return len(value)
            if isinstance(value, list):
                return sum(estimate(item) for item in value)
            if isinstance(value, dict):
                return sum(len(str(key)) + estimate(item) for key, item in value.items())
            return len(str(value))
        return estimate(self.messages)

    def _draft_patch_enabled(self) -> bool:
        from scientific_fig_agent.automation.evolution_runtime import active_policy
        return (os.environ.get("SCIFIG_CONTRACT_EDIT_MODE") == "draft_patch_v1"
                and bool(active_policy()))

    def _repairable_contract_draft(self) -> dict[str, Any] | None:
        if not self._draft_patch_enabled() or self._phase() != "contract":
            return None
        getter = getattr(self, "_contract_draft_store", None)
        if not callable(getter):
            return None
        summary = getter().summary()
        return summary if summary.get("draft_sha256") and summary.get("status") == "rejected" else None

    def _compact_contract_draft(self, reason: str, *, force: bool = False) -> bool:
        summary = self._repairable_contract_draft()
        if summary is None:
            return False
        signature = hashlib.sha256(json.dumps(summary, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if not force and signature == getattr(self, "_contract_context_signature", None):
            # Keep the most recent inspect tool result until the candidate changes.
            return False
        memory = self._write_memory()
        memory["contract_draft"] = summary
        self.memory_path.write_text(json.dumps(memory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Reuse the subclass's complete, effective source/semantic specification.
        # Do not substitute a text summary for its source image or truncate its
        # scientific requirements. In V10 this also preserves source authority.
        original = self._initial_user_message()
        parts = original.get("content", [])
        content = ([{"type": "text", "text": parts}] if isinstance(parts, str) else list(parts))
        seen_images: set[str] = set()
        deduplicated = []
        for part in content:
            if part.get("type") == "image_url":
                key = json.dumps(part.get("image_url"), sort_keys=True)
                if key in seen_images:
                    continue
                seen_images.add(key)
            deduplicated.append(part)
        deduplicated.append({"type": "text", "text": (
            "Continue from the durable rejected contract draft below; do not restart the figure. "
            "The full candidate is preserved on disk. Use inspect_contract_draft to read the failing fields, "
            "then patch_contract with the exact base_draft_sha256. Preserve all unmodified scientific content. "
            "The validation_errors preview is not the full error list: validation_error_index covers all failures; "
            "use next_error_offset to page full errors and next_paths for unreturned fields. Follow repair_guidance "
            "for joint field constraints. Once the needed failing fields are available, patch them rather than "
            "inspecting unrelated fields. Preserve "
            "regions, topology, IDs and source geometry. Do not rewrite the complete contract merely to fix "
            "one validation error. Previous full contract/tool transcripts were removed from this request, "
            "not from the audit history.\nDURABLE SESSION MEMORY:\n" + json.dumps(memory, ensure_ascii=False)
        )})
        self.messages = [{"role": "user", "content": deduplicated}]
        self._contract_context_signature = signature
        self.events.append("context_rotated", {"reason": reason, "mode": "draft_patch_v1",
            "phase": "contract", "draft_sha256": summary["draft_sha256"],
            "context_sha256": signature, "source_images": len(seen_images),
            "validation_errors": summary.get("validation_errors", [])})
        self._persist_messages()
        return True

    def _controller_recovery_guard(self, wait_seconds: float = 0) -> None:
        """Transport recovery spends the existing case budget, never a new one."""
        from scientific_fig_agent.automation.execution_limits import model_call_count
        from scientific_fig_agent.automation.evolution_runtime import active_policy, effective_limits
        limits = effective_limits(active_policy())
        call_limit = int(getattr(self, "max_model_calls", limits["calls"]))
        from scientific_fig_agent.automation.call_budget_policy import call_budget_limit_reached
        if call_budget_limit_reached(self.run_dir, call_limit, phase=self._phase(), source="controller_recovery"):
            raise RuntimeError("Controller recovery blocked: model_call_limit_reached")
        guard = getattr(self, "_execution_guard_reason", None)
        reason = guard() if callable(guard) else None
        if reason:
            raise RuntimeError("Controller recovery blocked: " + reason)
        begun = getattr(self, "_execution_started", None)
        minutes = getattr(self, "max_runtime_minutes", None)
        from scientific_fig_agent.api.completion_wait import completion_wait_policy
        if completion_wait_policy() is None and begun is not None and minutes is not None:
            if time.monotonic() - begun + wait_seconds >= float(minutes) * 60:
                raise RuntimeError("Controller recovery blocked: runtime_limit_reached")

    def _claim_controller_request(self, request: dict[str, Any]) -> tuple[str, Path, int, str]:
        """At most two separately billed attempts for one logical request.

        Only hashes and dispatch state are stored, never prompts or image URLs.
        Strict legacy mode requires a confirmed HTTP failure. The explicit
        bounded-replay profile also accepts a persisted interrupted-response
        failure; attempt 2 must use the original group, model and request.
        """
        from scientific_fig_agent.api.request_replay import bounded_replay_enabled, parse_retry_headers, INTERNAL_HEADERS
        replay = bounded_replay_enabled()
        replay_meta = parse_retry_headers(request.get("extra_headers") or {}) if replay else None
        if replay_meta is not None and (replay_meta["retry_kind"] != "language" or replay_meta["retry_attempt"] > 2):
            raise ValueError("Controller accepts at most two language request attempts")
        logical = deepcopy(request)
        if replay_meta is not None:
            headers = {key: value for key, value in (logical.get("extra_headers") or {}).items()
                       if key.lower() not in INTERNAL_HEADERS}
            if headers:
                logical["extra_headers"] = headers
            else:
                logical.pop("extra_headers", None)
        digest = hashlib.sha256(json.dumps(logical, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        directory = self.run_dir / "controller_requests"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{digest}.json"
        number = 1
        if replay_meta is not None:
            number = replay_meta["retry_attempt"]
            if number == 1 and path.exists():
                raise RuntimeError("Unchanged controller request already dispatched; no new replay group allowed")
            if number == 2:
                if not path.exists():
                    raise RuntimeError("Controller replay has no durable first-attempt receipt")
                previous = json.loads(path.read_text(encoding="utf-8"))
                if (previous.get("request_sha256") != digest or previous.get("status") != "failed"
                        or previous.get("automatic_retry_eligible") is not True
                        or previous.get("retry_group") != replay_meta["retry_group"]):
                    raise RuntimeError("Controller replay requires a matching retryable terminal receipt")
                path = directory / f"{digest}.attempt-2.json"
            self._controller_recovery_guard()
        elif path.exists():
            if os.environ.get('SCIFIG_RETRY_OWNER') == 'gateway':
                raise RuntimeError('Unchanged controller request already dispatched; gateway owns retries')
            previous = json.loads(path.read_text(encoding="utf-8"))
            second = directory / f"{digest}.attempt-2.json"
            if (previous.get("request_sha256") != digest or previous.get("status") != "failed"
                    or previous.get("http_status") not in {502, 503, 504}
                    or previous.get("automatic_retry_eligible") is not True or second.exists()):
                raise RuntimeError("Unchanged controller request already dispatched; no safe retry remains")
            deadline = previous.get("retry_not_before_epoch")
            if not isinstance(deadline, (int, float)) or isinstance(deadline, bool) or not 0 < deadline < float("inf"):
                raise RuntimeError("Controller retry receipt has no valid persisted backoff deadline")
            wait_seconds = max(0., deadline - time.time())
            if wait_seconds > 16:
                raise RuntimeError("Controller retry deadline is still in the future; automatic recovery deferred")
            self._controller_recovery_guard(wait_seconds)
            if wait_seconds:
                self.events.append("provider_retry_wait", {"request_sha256": digest,
                    "next_attempt": 2, "retry_not_before_epoch": deadline, "wait_seconds": wait_seconds})
                time.sleep(wait_seconds)
            # Clock movement or a interrupted sleep must not bypass the receipt.
            if time.time() + 0.01 < deadline:
                raise RuntimeError("Controller retry deadline has not arrived")
            self._controller_recovery_guard()
            path, number = second, 2
        else:
            self._controller_recovery_guard()
        request_id = f"controller-{digest}-attempt-{number}"
        record = {"schema": "scifig-controller-dispatch/v2", "request_sha256": digest,
            "request_id": request_id, "attempt_number": number,
            "max_attempts": 2 if replay_meta else 1 if os.environ.get('SCIFIG_RETRY_OWNER') == 'gateway' else 2,
            **(replay_meta or {}),
            "phase": self._phase(), "model": request["model"], "status": "started", "usage_known": False}
        try:
            with path.open("x", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError as exc:
            raise RuntimeError("Unchanged controller request already dispatched; resume requires new evidence or a changed request") from exc
        return digest, path, number, request_id

    def _persist_controller_usage(self, record: dict[str, Any], index: int | None = None) -> int:
        """Atomically reserve or finalize one ledger row without double counting.

        The product lock serializes this controller. Shared UsageLedger behavior
        remains untouched; its existing totals calculation writes a temporary
        snapshot which replaces this controller's ledger only when complete.
        """
        records = list(self.ledger.records)
        if index is None:
            index = len(records)
            records.append(record)
        else:
            if records[index].get("request_id") != record.get("request_id"):
                raise RuntimeError("Controller ledger reservation identity changed")
            records[index] = record
        self.ledger.output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=".controller-usage-", suffix=".json", dir=self.ledger.output.parent)
        os.close(descriptor)
        temporary = Path(name)
        try:
            staged = UsageLedger(temporary, records=records[:-1])
            staged.add(records[-1])
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, self.ledger.output)
            self.ledger.records = records
        finally:
            temporary.unlink(missing_ok=True)
        return index

    @staticmethod
    def _finish_controller_request(path: Path, record: dict[str, Any]) -> None:
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    def _rotate_context(self, reason: str) -> None:
        if self._compact_contract_draft(reason, force=True):
            return
        memory = self._write_memory()
        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": (
                "Continue this existing job from durable session memory. Do not restart. Recent provider/tool messages "
                "were compacted, but the authoritative artifacts remain on disk.\nCOMPACTION REASON: " + reason
                + "\nSESSION MEMORY:\n" + json.dumps(memory, ensure_ascii=False)
            ),
        }]
        for label, path in self._prepare_provider_images(
            self._observation_images(include_preview=True)
        ):
            content.extend(self._image_content(label, path))
        self.messages = [{"role": "user", "content": content}]
        self.events.append("context_rotated", {"reason": reason, "memory": memory})
        self._persist_messages()

    def _request(self, tools: list[dict[str, Any]]) -> NativeChoice:
        self._compact_contract_draft("rejected contract: scoped durable-draft repair")
        from scientific_fig_agent.api.request_replay import (
            bounded_replay_enabled, new_retry_group, retry_headers, retryable_language_error,
        )
        actual_base = getattr(self.client, "base_url", None)
        replay_enabled = bounded_replay_enabled(str(actual_base) if actual_base is not None else None)
        guarded_dispatch = self._draft_patch_enabled() or replay_enabled
        replay_group = new_retry_group() if replay_enabled else None
        replay_wire = None
        phase = self._phase()
        system = V3_CORE_SYSTEM + "\n\n" + self._stage_prompt()
        evolution_context, tools = self._evolution_request_context(tools)
        if evolution_context:
            system += "\n\n" + evolution_context
        output_budget = {
            "contract": 12000,
            "assets_and_build": 16000,
            "render": 4000,
            "diagnostics": 4000,
            "visual_review": 8000,
            "local_repair": 12000,
            "export": 4000,
            "acceptance": 8000,
            "finish": 2000,
        }[phase]
        if phase == "assets_and_build":
            # Explicit manual experiment setting, never automatic escalation.
            # Large editable scenes can exceed the historical 16k allowance.
            configured_budget = os.environ.get("SCIFIG_ASSEMBLY_OUTPUT_TOKENS")
            if configured_budget is not None:
                try:
                    assembly_budget = int(configured_budget)
                except ValueError:
                    raise ValueError("Invalid SCIFIG_ASSEMBLY_OUTPUT_TOKENS") from None
                if not 16000 <= assembly_budget <= 64000:
                    raise ValueError("SCIFIG_ASSEMBLY_OUTPUT_TOKENS must be between 16000 and 64000")
                output_budget = assembly_budget
        # GPT-6 can emit a large, source-grounded contract/tool call. Allow a
        # bounded per-phase override for gateway experiments without changing
        # the normal V10 budget or its persisted call limits.
        if self.model == "gpt-6-astra":
            override = os.environ.get(f"SCIFIG_ASTRA_BUDGET_{phase.upper()}")
            if override:
                try:
                    output_budget = max(output_budget, int(override))
                except ValueError:
                    pass
        if self.model == "gpt-6-astra" and os.environ.get("SCIFIG_ASTRA_TRANSPORT", "responses") != "chat_completions":
            if replay_enabled:
                raise ValueError("Bounded language replay requires chat_completions transport for the selected model")
            from scientific_fig_agent.automation.evolution_runtime import route_for_phase
            route = getattr(self, "_evolution_selected_route", None) or route_for_phase(phase)
            if route:
                actual_effort = route["reasoning_effort"]
                if actual_effort == "inherit":
                    actual_effort = os.environ.get("SCIFIG_ASTRA_REASONING_EFFORT", "high").strip().lower()
                    if actual_effort not in {"low", "medium", "high", "xhigh", "max"}:
                        actual_effort = "high"
                self.events.append("policy_request_routed", {"phase": phase, "model": self.model,
                    "reasoning_effort": actual_effort, "protocol": "responses", "tool_choice": route.get("tool_choice", "required"), "policy_route": route})
            from scientific_fig_agent.api.astra_controller import request_astra
            return request_astra(self, tools, system, output_budget)
        started = time.perf_counter()
        completed: NativeChoice | None = None
        last_error: Exception | None = None
        attempt_delays = list((0, 0) if guarded_dispatch else (0, 2, 6, 14))
        recovery_wire = None
        for schedule_index, delay in enumerate(attempt_delays, 1):
            attempt = schedule_index
            recovery_dispatch = recovery_wire is not None
            if delay:
                time.sleep(delay)
            stream = None
            usage: dict[str, Any] = {}
            dispatched = False
            request_sha256 = None
            request_receipt = None
            request_id = None
            usage_reservation = None
            finish_reason: str | None = None
            received_chunk = False
            content_parts: list[str] = []
            calls: dict[int, dict[str, str]] = {}
            transport_failure = None
            operation, stream_ended, chunks, first_chunk_seconds = "prepare", False, 0, None
            first_payload_seconds, first_reasoning_seconds, reasoning_characters = None, None, 0
            refusal_received = False
            protocol_errors: list[dict[str, Any]] = []
            normalized_arguments: dict[int, str] = {}
            response_evidence = None
            attempt_started = time.perf_counter()
            try:
                # Some OpenAI-compatible gateways reject an assistant message
                # whose ``tool_calls`` field is present but empty.  Older
                # checkpoints may already contain that representation, so
                # normalize a copy at the provider boundary as well as when
                # appending new turns.  This preserves resumability across
                # provider implementations without mutating durable history.
                if recovery_wire is None:
                    provider_messages: list[dict[str, Any]] = []
                    for stored in self.messages:
                        normalized = dict(stored)
                        if normalized.get("role") == "assistant" and not normalized.get("tool_calls"):
                            normalized.pop("tool_calls", None)
                        if normalized.get("role") == "assistant" and normalized.get("content") is None:
                            normalized["content"] = ""
                        provider_messages.append(normalized)
                    request_kwargs: dict[str, Any] = {
                        "model": self.model,
                        "messages": [{"role": "system", "content": system}, *provider_messages],
                        "tools": tools,
                        "tool_choice": "required",
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    strict_reasoning_model = str(self.model).startswith("gpt-5.6") or self.model == "gpt-6-astra"
                    request_kwargs[
                        "max_completion_tokens" if strict_reasoning_model else "max_tokens"
                    ] = output_budget
                    # Claude Sonnet 5 and GPT-5.6 reject temperature at the
                    # provider boundary. Keep this as a provider-capability
                    # adaptation rather than a figure- or benchmark-specific branch.
                    if not str(self.model).startswith("claude-sonnet-5") and not strict_reasoning_model:
                        request_kwargs["temperature"] = 0
                    from scientific_fig_agent.automation.evolution_runtime import apply_request_policy
                    applied_route = apply_request_policy(request_kwargs, phase,
                        selected_route=getattr(self, "_evolution_selected_route", None))
                    from scientific_fig_agent.api.request_capacity import apply_completion_capacity
                    capacity_audit = apply_completion_capacity(request_kwargs, phase=phase)
                    if capacity_audit is not None:
                        output_budget = request_kwargs["max_tokens"]
                    if applied_route:
                        self._evolution_last_request_model = request_kwargs["model"]
                else:
                    # The helper already prepared a legal replacement request.
                    # Keep the original route/capacity/context; do not compact,
                    # append partial assistant messages, or reroute this step.
                    request_kwargs = deepcopy(recovery_wire)
                if replay_enabled:
                    if replay_wire is None:
                        replay_wire = deepcopy(request_kwargs)
                    else:
                        # Replacement of the whole uncommitted response. Do
                        # not append partial text/tool arguments to history.
                        request_kwargs = deepcopy(replay_wire)
                    request_kwargs["extra_headers"] = {
                        **(request_kwargs.get("extra_headers") or {}),
                        **retry_headers(replay_group, schedule_index, "language", cause="transport_interrupted" if schedule_index == 2 else None),
                    }
                # Resolve the case/phase window before reserving a paid
                # dispatch, and apply that same window to the actual SDK.
                # Its legacy 900s client timeout must not truncate a 1200s
                # phase, or outlive a shorter remaining case window.
                from scientific_fig_agent.api.internal_json_transport import internal_request_deadline
                request_budget = internal_request_deadline(phase)
                from scientific_fig_agent.api.completion_wait import completion_wait_policy, ProgressDeadline, progress_alarm, require_main_thread_alarm
                wait = completion_wait_policy()
                if wait is not None:
                    require_main_thread_alarm()
                progress_deadline = ProgressDeadline(wait) if wait is not None else None
                if guarded_dispatch:
                    request_sha256, request_receipt, attempt, request_id = self._claim_controller_request(request_kwargs)
                if applied_route:
                    self.events.append("policy_request_routed", {"phase": phase, "model": request_kwargs["model"],
                        "reasoning_effort": request_kwargs.get("reasoning_effort", (request_kwargs.get("extra_body") or {}).get("reasoning_effort", "provider_default")),
                        "tool_choice": request_kwargs.get("tool_choice"), "policy_route": applied_route,
                        "protocol": "chat_completions", "attempt": attempt})
                    self.events.append("provider_request_attempt", {"phase": phase, "model": request_kwargs["model"],
                        "attempt": attempt, "request_index": self._evolution_request_index, "usage_known": False,
                        **({"request_sha256": request_sha256, "request_id": request_id} if guarded_dispatch else {})})
                provider = self.client
                if hasattr(provider, "with_options"):
                    # This loop owns auditable transport retries for opt-in
                    # controllers; avoid an additional invisible SDK retry.
                    sdk_timeout = max(wait.first_progress_seconds, wait.idle_seconds) if wait is not None else request_budget["timeout_seconds"]
                    provider = provider.with_options(max_retries=0, timeout=sdk_timeout)
                if guarded_dispatch:
                    usage_reservation = self._persist_controller_usage({
                        "provider": "openai", "model": request_kwargs["model"], "stage": f"v3.{phase}",
                        "status": "started", "usage_known": False, "input_tokens": None, "output_tokens": None,
                        "request_sha256": request_sha256, "request_id": request_id,
                        "attempt_number": attempt, "transport_attempts": 1, "dispatch_uncertain": True,
                        **({"capacity_audit": capacity_audit} if capacity_audit else {}),
                        **({"wait_policy": wait.record()} if wait else {})})
                dispatched = True
                operation = "create"
                try:
                    def progress_error(evidence):
                        from scientific_fig_agent.api.internal_json_transport import InternalJSONLocalLimitError
                        error = InternalJSONLocalLimitError("model_progress_timeout", f"controller {phase} made no model progress within its wait window")
                        error._scifig_completion_wait = evidence
                        return error
                    window = (progress_alarm(progress_deadline, progress_error) if progress_deadline is not None
                              else _controller_wall_clock_deadline(request_budget["timeout_seconds"], phase=phase))
                    with window as observe_progress:
                        stream = provider.chat.completions.create(**request_kwargs)
                        operation = "iterate"
                        first_chunk = True
                        for chunk in stream:
                            if progress_deadline is not None:
                                observe_progress(chunk)
                            received_chunk = True
                            chunks += 1
                            if first_chunk:
                                first_chunk_seconds = round(time.perf_counter() - attempt_started, 3)
                                self.events.append("provider_first_chunk", {
                                    "phase": phase,
                                    "latency_seconds": round(time.perf_counter() - started, 3),
                                })
                                first_chunk = False
                            if chunk.usage and hasattr(chunk.usage, "model_dump"):
                                usage = chunk.usage.model_dump()
                            if not chunk.choices:
                                continue
                            item = chunk.choices[0]
                            if item.finish_reason:
                                finish_reason = item.finish_reason
                            delta = item.delta
                            refusal = getattr(delta, "refusal", None)
                            if isinstance(refusal, str) and refusal.strip():
                                refusal_received = True
                            reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                            if isinstance(reasoning, str) and reasoning:
                                reasoning_characters += len(reasoning)
                                if first_reasoning_seconds is None:
                                    first_reasoning_seconds = round(time.perf_counter() - attempt_started, 3)
                            has_payload = bool(delta.content) or any(
                                tc.function and tc.function.arguments for tc in delta.tool_calls or [])
                            if has_payload and first_payload_seconds is None:
                                first_payload_seconds = round(time.perf_counter() - attempt_started, 3)
                            if delta.content:
                                content_parts.append(delta.content)
                            for tool_call in delta.tool_calls or []:
                                record = calls.setdefault(tool_call.index, {"id": "", "name": "", "arguments": ""})
                                if tool_call.id:
                                    record["id"] += tool_call.id
                                if tool_call.function and tool_call.function.name:
                                    record["name"] += tool_call.function.name
                                if tool_call.function and tool_call.function.arguments:
                                    record["arguments"] += tool_call.function.arguments
                except Exception as deadline_error:
                    from scientific_fig_agent.api.internal_json_transport import InternalJSONLocalLimitError
                    if isinstance(deadline_error, InternalJSONLocalLimitError):
                        deadline_error._scifig_dispatch_attempted = dispatched
                        deadline_error._scifig_partial_response = type("ControllerPartial", (), {
                            "_scifig_transport": {
                                "mode": "stream", "dispatch_attempts": int(dispatched),
                                "chunks": chunks, "stream_created": stream is not None,
                                "stream_ended": False, "first_content_seconds": first_chunk_seconds,
                                "elapsed_seconds": round(time.perf_counter() - attempt_started, 3),
                                "finish_reason": finish_reason,
                                "received_characters": sum(map(len, content_parts)),
                                "request_budget": request_budget,
                                **({"completion_wait": progress_deadline.record()} if progress_deadline is not None else {}),
                            }
                        })()
                    raise
                stream_ended = True
                operation = "validate"
                if guarded_dispatch and finish_reason is not None:
                    from scientific_fig_agent.automation.controller_tool_protocol import (
                        inspect_complete_tool_calls, persist_complete_response,
                    )
                    normalized_arguments, protocol_errors = inspect_complete_tool_calls(calls, request_kwargs["tools"])
                    # Keep SDK-visible complete response evidence before either
                    # terminal rejection or ordinary tool-error correction. Do
                    # not save private reasoning or append invalid calls to the
                    # model's executable assistant history.
                    response_evidence = persist_complete_response(self.run_dir,
                        request_id=request_id, request_sha256=request_sha256, phase=phase,
                        content="".join(content_parts), calls=calls,
                        allowed_names=[item["function"]["name"] for item in request_kwargs["tools"]],
                        finish_reason=finish_reason, usage=usage, protocol_errors=protocol_errors,
                        refusal=refusal_received)
                if guarded_dispatch:
                    if finish_reason is None:
                        raise ControllerIncompleteStream("controller stream ended before terminal finish")
                    if finish_reason not in {"stop", "tool_calls", "function_call"}:
                        from scientific_fig_agent.api.internal_json_transport import InternalJSONOutputError
                        kind = "output_truncated" if finish_reason == "length" else "output_refused" if finish_reason in {"content_filter", "refusal"} else "output_invalid"
                        raise InternalJSONOutputError(kind, f"Controller output ended with {finish_reason}")
                    if not calls and not "".join(content_parts).strip():
                        from scientific_fig_agent.api.internal_json_transport import InternalJSONOutputError
                        raise InternalJSONOutputError("output_empty", "Controller produced neither text nor a tool call")
                    if recovery_dispatch or replay_enabled:
                        # A recovery is one complete replacement, never an
                        # invitation to execute or repair partial tool JSON.
                        # Domain/quality validation remains with the original
                        # tools; reject incomplete syntax before any tool runs.
                        from scientific_fig_agent.api.internal_json_transport import InternalJSONOutputError
                        if refusal_received:
                            raise InternalJSONOutputError("output_refused", "Controller recovery contained a refusal")
                        if recovery_dispatch and not replay_enabled and protocol_errors:
                            # Legacy checkpoint recovery keeps its original
                            # strict replacement contract. Bounded replay uses
                            # normal next-turn tool feedback for *complete*
                            # responses; transport failures stay separate.
                            raise InternalJSONOutputError("output_invalid",
                                "Controller recovery tool response is not a complete permitted JSON object")
                completed = NativeChoice(
                    # Some OpenAI-compatible providers reject null assistant
                    # content on a later turn even when the same message has
                    # valid tool calls. Preserve an empty string instead.
                    content="".join(content_parts),
                    tool_calls=[
                        NativeToolCall(
                            id=value["id"] or f"call_stream_{index}",
                            name=value["name"],
                            arguments=(normalized_arguments.get(index, value["arguments"])
                                if replay_enabled else value["arguments"] or "{}"),
                        )
                        for index, value in sorted(calls.items())
                    ],
                    finish_reason=finish_reason,
                    usage=usage,
                    protocol_errors=protocol_errors if replay_enabled else None,
                    response_evidence=response_evidence,
                    request_id=request_id,
                )
                break
            except Exception as exc:
                if recovery_dispatch:
                    exc._scifig_stream_recovery_child_failure = True
                last_error = exc
                from scientific_fig_agent.automation.evolution_runtime import provider_block_kind
                replay_retryable = (replay_enabled and dispatched and schedule_index == 1
                    and retryable_language_error(exc) and not refusal_received)
                retryable = (guarded_dispatch and dispatched and not recovery_dispatch and attempt == 1 and not received_chunk and not usage
                    and os.environ.get('SCIFIG_RETRY_OWNER') != 'gateway'
                    and getattr(exc, "status_code", None) in {502, 503, 504}
                    and provider_block_kind(exc) == "provider_unavailable"
                    and not getattr(exc, "_scifig_output_failure", None))
                if guarded_dispatch and dispatched:
                    external = controller_transport_error(exc) if operation in {"create", "iterate"} or isinstance(exc, ControllerIncompleteStream) else None
                    if external is None:
                        from scientific_fig_agent.automation.stream_decode_diagnostics import stream_decode_error_evidence
                        external = stream_decode_error_evidence(exc, operation=operation,
                            stream_created=stream is not None, chunks=chunks, stream_ended=stream_ended,
                            received_content_characters=sum(map(len, content_parts)),
                            received_tool_argument_characters=sum(len(v["arguments"]) for v in calls.values()),
                            response=getattr(stream, "response", None))
                    known = usage.get("usage_known") is not False and all(
                        isinstance(usage.get(key), int) and not isinstance(usage.get(key), bool) and usage[key] >= 0
                        for key in ("prompt_tokens", "completion_tokens"))
                    record = {"provider": "openai", "model": request_kwargs["model"], "stage": f"v3.{phase}",
                        "status": "failed", "usage_known": known, "request_sha256": request_sha256,
                        "request_id": request_id, "attempt_number": attempt,
                        "max_attempts": 2 if replay_enabled else 1 if recovery_dispatch or os.environ.get('SCIFIG_RETRY_OWNER') == 'gateway' else 2,
                        "automatic_retry_eligible": retryable or replay_retryable,
                        **({"retry_group": replay_group, "retry_attempt": schedule_index,
                            "retry_route": "primary" if schedule_index == 1 else "alternate",
                            "retry_kind": "language", "request_retry_profile": os.environ.get("SCIFIG_REQUEST_RETRY", "bounded_replay_v1")} if replay_enabled else {}),
                        "retry_not_before_epoch": time.time() + 15 if retryable else None,
                        "transport_attempts": 1, "http_status": getattr(exc, "status_code", None),
                        "error_type": type(exc).__name__, "finish_reason": finish_reason,
                        "failure_class": "transport_interrupted" if external else getattr(exc, "_scifig_output_failure", None),
                        "requested_output_tokens": output_budget,
                        **({"response_evidence": response_evidence, "tool_protocol_errors": protocol_errors}
                           if response_evidence is not None else {}),
                        "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
                        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                        "cache_read_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                        "latency_seconds": round(time.perf_counter() - attempt_started, 3)}
                    record["response_timing"] = {"first_chunk_seconds": first_chunk_seconds,
                        "first_payload_seconds": first_payload_seconds, "first_reasoning_seconds": first_reasoning_seconds,
                        "observed_reasoning_characters": reasoning_characters, "chunks": chunks}
                    if progress_deadline is not None:
                        record["completion_wait"] = progress_deadline.record()
                    if capacity_audit:
                        record["capacity_audit"] = capacity_audit
                    if getattr(exc, "_scifig_output_failure", None) == "request_budget_exhausted":
                        record["transport"] = {
                            "operation": operation, "stream_created": stream is not None,
                            "chunks": chunks, "received_chunk": received_chunk,
                            "first_chunk_seconds": first_chunk_seconds, "stream_ended": stream_ended,
                            "received_content_characters": sum(map(len, content_parts)),
                            "received_tool_argument_characters": sum(len(v["arguments"]) for v in calls.values()),
                            "elapsed_seconds": record["latency_seconds"],
                        }
                    if external:
                        transport = {"operation": operation, "dispatch_attempted": True,
                            "stream_created": stream is not None, "chunks": chunks, "received_chunk": received_chunk,
                            "first_chunk_seconds": first_chunk_seconds, "stream_ended": stream_ended,
                            "finish_reason": finish_reason, "elapsed_seconds": record["latency_seconds"]}
                        record.update(dispatch_attempted=True, exception=external, transport=transport)
                        record["failure_subtype"] = external["kind"]
                    try:
                        self._persist_controller_usage(record, usage_reservation)
                        self._finish_controller_request(request_receipt, {"schema": "scifig-controller-dispatch/v2", **record})
                    except Exception as accounting_error:
                        if recovery_dispatch:
                            accounting_error._scifig_stream_recovery_child_failure = True
                        raise
                    if external:
                        try:
                            from scientific_fig_agent.automation.evolution_runtime import active_policy, policy_hash
                            active = active_policy()
                            evidence = persist_controller_transport_failure(self.run_dir, record=record,
                                receipt_path=request_receipt, ledger_path=self.ledger.output, phase=phase,
                                policy_sha256=policy_hash(active) if active else None, exception=external,
                                content_parts=content_parts, calls=calls, usage=usage, transport=transport)
                            transport_failure = ControllerTransportFailure(evidence)
                        except Exception as diagnostic_error:
                            # A diagnostic write cannot replace the original transport error,
                            # silently resume, or create another paid request.
                            exc._scifig_controller_transport_evidence_error = {
                                "exception": external, "request_id": request_id, "phase": phase,
                                "status": "unavailable", "diagnostic_error_type": type(diagnostic_error).__name__}
                    from scientific_fig_agent.api.internal_json_transport import InternalJSONOutputError
                    if isinstance(exc, InternalJSONOutputError) and finish_reason is not None:
                        # Bind the terminal diagnosis to this already persisted
                        # paid call. No new request or retry allowance is created.
                        exc._scifig_output_evidence = {
                            "schema": "scifig-model-output-failure/v1",
                            "request_id": request_id, "request_sha256": request_sha256,
                            "receipt_path": str(request_receipt.resolve()),
                            "ledger_path": str(self.ledger.output.resolve()), "phase": phase,
                            "failure_class": record["failure_class"], "finish_reason": finish_reason,
                            "observed_at_epoch": time.time(),
                            "response_evidence": response_evidence,
                            "tool_protocol_errors": protocol_errors,
                        }
                from scientific_fig_agent.automation.evolution_runtime import active_policy
                if active_policy() and (dispatched or not guarded_dispatch):
                    status = getattr(exc, "status_code", None)
                    self.events.append("provider_api_error", {
                        "model": request_kwargs.get("model", self.model), "phase": phase, "http_status": status,
                        "error_type": type(exc).__name__,
                        "usage_known": known if guarded_dispatch else False,
                        "retryable": retryable if guarded_dispatch else status not in {400, 401, 403, 404, 405, 422},
                        **({"request_sha256": request_sha256, "request_id": request_id,
                            "automatic_retry": retryable} if guarded_dispatch else {}),
                    })
                    # Reissuing an unchanged invalid schema cannot help. Keep
                    # the old retry policy untouched for non-evolution V10.
                    if not guarded_dispatch and status in {400, 401, 403, 404, 405, 422}:
                        break
                if guarded_dispatch:
                    if replay_enabled:
                        if replay_retryable and not getattr(exc, "_scifig_controller_transport_evidence_error", None):
                            self.events.append("bounded_request_replay", {
                                "request_id": request_id, "retry_group": replay_group,
                                "next_attempt": 2, "model": request_kwargs["model"],
                                "discarded_partial_response": True, "alternate_key": True})
                            continue
                        if retryable_language_error(exc):
                            exc._scifig_request_replay_exhausted = {
                                "reason": "language_request_replay_failed", "retry_group": replay_group,
                                "attempts": schedule_index, "maximum_attempts": 2,
                                "request_id": request_id, "model": request_kwargs["model"],
                                "usage_known": known, "operation_complete": False}
                        if transport_failure is not None:
                            transport_failure._scifig_request_replay_exhausted = getattr(exc, "_scifig_request_replay_exhausted", None)
                            raise transport_failure from exc
                        raise
                    recovery_enabled = os.environ.get('SCIFIG_STREAM_RECOVERY') == 'checkpoint_v1'
                    if recovery_enabled:
                        from scientific_fig_agent.api.stream_recovery import prepare_stream_recovery, finish_stream_recovery
                        partial = {
                            'choices': [{'finish_reason': finish_reason, 'message': {
                                'content': ''.join(content_parts), 'tool_calls': [
                                    {'id': value['id'], 'type': 'function', 'function': {
                                        'name': value['name'], 'arguments': value['arguments']}}
                                    for _index, value in sorted(calls.items())]}}],
                            'usage': usage,
                            '_scifig_transport': {'operation': operation, 'stream_created': stream is not None,
                                'stream_ended': stream_ended, 'chunks': chunks,
                                'finish_reason': finish_reason,
                                'received_characters': sum(map(len, content_parts))
                                    + sum(len(value['arguments']) for value in calls.values()) + reasoning_characters,
                                'received_content_characters': sum(map(len, content_parts)),
                                'received_tool_argument_characters': sum(len(value['arguments']) for value in calls.values()),
                                'observed_reasoning_characters': reasoning_characters,
                                'refusal_observed': refusal_received,
                                **({'completion_wait': progress_deadline.record()} if progress_deadline is not None else {})},
                        }
                        if recovery_dispatch:
                            try:
                                finish_stream_recovery(request_kwargs, run_dir=self.run_dir,
                                    status='failed' if dispatched else 'not_dispatched', response=partial, error=exc,
                                    request_id=request_id)
                            except Exception as diagnostic_error:
                                exc._scifig_controller_transport_evidence_error = {
                                    'status': 'unavailable', 'phase': phase, 'request_id': request_id,
                                    'diagnostic_error_type': type(diagnostic_error).__name__,
                                    'stream_recovery_journal': True}
                        elif transport_failure is not None:
                            try:
                                # Original failed billing/receipt/output evidence
                                # is durable before the helper may grant a child.
                                self._controller_recovery_guard()
                                replacement = prepare_stream_recovery(request_kwargs, error=exc, phase=phase,
                                    run_dir=self.run_dir, request_id=request_id, partial_response=partial)
                            except Exception as recovery_error:
                                replacement = None
                                self.events.append('controller_stream_recovery_unavailable', {
                                    'request_id': request_id, 'error_type': type(recovery_error).__name__})
                            if replacement is not None:
                                recovery_wire = replacement
                                if schedule_index == len(attempt_delays):
                                    attempt_delays.append(0)
                                continue
                    if retryable:
                        continue
                    if transport_failure is not None:
                        if recovery_dispatch:
                            transport_failure._scifig_stream_recovery_child_failure = True
                        raise transport_failure from exc
                    raise
            finally:
                if guarded_dispatch and stream is not None and hasattr(stream, "close"):
                    try:
                        stream.close()
                    except Exception:
                        pass
        if completed is None:
            raise RuntimeError(f"provider request failed after retries: {last_error}")
        latency = time.perf_counter() - (attempt_started if guarded_dispatch else started)
        usage = completed.usage
        completed_record = {
            "provider": "openai", "model": request_kwargs.get("model", self.model), "stage": f"v3.{self._phase()}",
            **({"capacity_audit": capacity_audit} if capacity_audit else {}),
            **({"completion_wait": progress_deadline.record()} if progress_deadline is not None else {}),
            **({"policy_route": applied_route} if applied_route else {}),
            **({"reasoning_effort": request_kwargs.get("reasoning_effort", (request_kwargs.get("extra_body") or {}).get("reasoning_effort", "provider_default")),
                "transport_attempts": 1 if guarded_dispatch else attempt} if applied_route else {}),
            "input_tokens": usage.get("prompt_tokens", None if guarded_dispatch else 0),
            "output_tokens": usage.get("completion_tokens", None if guarded_dispatch else 0),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
            "cache_read_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
            "latency_seconds": round(latency, 3), "finish_reason": completed.finish_reason,
            "response_timing": {"first_chunk_seconds": first_chunk_seconds,
                "first_payload_seconds": first_payload_seconds, "first_reasoning_seconds": first_reasoning_seconds,
                "observed_reasoning_characters": reasoning_characters, "chunks": chunks},
            **({"response_evidence": completed.response_evidence,
                "tool_protocol_errors": completed.protocol_errors or []}
               if completed.response_evidence is not None else {}),
            **({"request_sha256": request_sha256, "status": "completed",
                "request_id": request_id, "attempt_number": attempt,
                "max_attempts": 1 if recovery_dispatch else 2,
                **({"retry_group": replay_group, "retry_attempt": schedule_index,
                    "retry_route": "primary" if schedule_index == 1 else "alternate",
                    "retry_kind": "language", "request_retry_profile": os.environ.get("SCIFIG_REQUEST_RETRY", "bounded_replay_v1")} if replay_enabled else {}),
                "usage_known": usage.get("usage_known") is not False and "prompt_tokens" in usage and "completion_tokens" in usage} if guarded_dispatch else {}),
        }
        try:
            if guarded_dispatch:
                self._persist_controller_usage(completed_record, usage_reservation)
            else:
                self.ledger.add(completed_record)
            if guarded_dispatch:
                self._finish_controller_request(request_receipt, {"schema": "scifig-controller-dispatch/v2", **completed_record})
        except Exception as accounting_error:
            if recovery_wire is not None:
                accounting_error._scifig_stream_recovery_child_failure = True
            raise
        if recovery_wire is not None:
            from scientific_fig_agent.api.stream_recovery import finish_stream_recovery
            try:
                finish_stream_recovery(request_kwargs, run_dir=self.run_dir, status='completed', request_id=request_id, response={
                    'choices': [{'finish_reason': completed.finish_reason, 'message': {
                        'content': completed.content, 'tool_calls': [call.model_dump() for call in completed.tool_calls]}}],
                    'usage': completed.usage})
            except Exception as diagnostic_error:
                diagnostic_error._scifig_stream_recovery_child_failure = True
                diagnostic_error._scifig_controller_transport_evidence_error = {
                    'status': 'unavailable', 'phase': phase, 'request_id': request_id,
                    'diagnostic_error_type': type(diagnostic_error).__name__, 'stream_recovery_journal': True}
                raise
        return completed

    def _handle_complete_tool_protocol(self, choice: NativeChoice, allowed: dict[str, ToolDef]) -> bool:
        """Withhold a rejected complete tool batch and bound ordinary correction."""
        if getattr(choice, "protocol_errors", None) is not None:
            from scientific_fig_agent.automation.controller_tool_protocol import correction_feedback
            feedback = correction_feedback(self.run_dir, phase=self._phase(),
                errors=choice.protocol_errors, allowed_names=list(allowed), evidence=choice.response_evidence)
            if feedback["rejected"]:
                # Invalid names/arguments are evidence, never executable
                # assistant calls. A safe ordinary next-turn feedback
                # avoids gateways rejecting malformed prior tool names.
                self.events.append("controller_tool_protocol_rejected", {"turn": self.turn,
                    "request_id": choice.request_id, **feedback})
                self.messages.append({"role": "user", "content": json.dumps(feedback, ensure_ascii=False)})
                self._persist_messages()
                if feedback["exhausted"]:
                    from scientific_fig_agent.api.internal_json_transport import InternalJSONOutputError
                    error = InternalJSONOutputError("controller_tool_protocol_exhausted",
                        "Three consecutive complete tool responses were rejected before tool execution")
                    error._scifig_output_evidence = {"reason": "controller_tool_protocol_exhausted",
                        "request_id": choice.request_id, "operation_complete": False,
                        "automatic_recovery_pending": False, **feedback}
                    raise error
                return True
        return False

    def run(self) -> dict[str, Any]:
        for turn in range(1, self.max_turns + 1):
            self.turn = turn
            if turn > 1 and (turn % 14 == 0 or self._estimated_context_chars() > 360000):
                self._rotate_context("bounded high-quality context window")
            definitions = self._tool_defs()
            allowed = {name: definitions[name] for name in dict.fromkeys(self._available_names())}
            choice = self._request([tool.api_spec() for tool in allowed.values()])
            if self._handle_complete_tool_protocol(choice, allowed):
                continue
            message = choice.message
            calls = list(message.tool_calls or [])
            assistant = {
                "role": "assistant",
                "content": message.content or "",
            }
            if calls:
                assistant["tool_calls"] = [call.model_dump() for call in calls]
            self.messages.append(assistant)
            self.events.append("assistant_turn", {
                "turn": turn, "phase": self._phase(), "finish_reason": choice.finish_reason,
                "content": message.content,
                "tool_calls": [call.model_dump() for call in calls],
            })
            if not calls:
                self.messages.append({
                    "role": "user",
                    "content": "No tool was called. Continue the current phase using one of the available tools.",
                })
                self._persist_messages()
                continue
            unknown = [call.function.name for call in calls if call.function.name not in allowed]
            if unknown:
                for call in calls:
                    self.messages.append({
                        "role": "tool", "tool_call_id": call.id,
                        "content": json.dumps({"ok": False, "error": f"tool unavailable in current phase: {call.function.name}"}),
                    })
                self._persist_messages()
                continue
            tool_messages, images = self._execute_calls(calls, allowed)
            self.messages.extend(tool_messages)
            if images:
                content: list[dict[str, Any]] = [{
                    "type": "text",
                    "text": "Visual observations produced by the completed tools. Inspect them before the next mutation.",
                }]
                seen: set[Path] = set()
                for label, path in self._prepare_provider_images(images):
                    if path in seen or not path.is_file():
                        continue
                    seen.add(path)
                    content.extend(self._image_content(label, path))
                self.messages.append({"role": "user", "content": content})
            self._write_memory()
            self._persist_messages()
            if any(call.function.name == "finish" for call in calls):
                last_results = [json.loads(item["content"]) for item in tool_messages if item["role"] == "tool"]
                if any(result.get("ok") for result in last_results):
                    result = {
                        "status": "complete", "turns": turn, "run_dir": str(self.run_dir),
                        "svg": str(self.run_dir / "final.svg"), "png": str(self.run_dir / "final.png"),
                        "pptx": str(self.run_dir / "final.pptx"), "acceptance": self.backend.state.acceptance,
                    }
                    (self.run_dir / "v3_result.json").write_text(
                        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    return result
        result = {
            "status": "incomplete_but_resumable", "turns": self.max_turns,
            "phase": self._phase(), "run_dir": str(self.run_dir),
        }
        (self.run_dir / "v3_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the native-tool gpt-5.6-sol scientific figure harness v3")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--sketch", type=Path)
    parser.add_argument("--reference", action="append", default=[], type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-turns", type=int, default=72)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    payload = json.loads(args.input.resolve().read_text(encoding="utf-8"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output.resolve() if args.output else ROOT / "runs" / f"{stamp}_sol_native_harness_v3"
    result = NativeSolFigureHarness(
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
