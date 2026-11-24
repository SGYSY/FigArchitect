from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import math
import json
import mimetypes
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from scientific_fig_agent.api.client import OpenAICompatibleClient
from scientific_fig_agent.api.multimodel_client import UsageLedger
from scientific_fig_agent.automation.evolution_phase_experience import usage_is_known
from scientific_fig_agent.automation.candidate_artifacts import (
    CandidateArtifactError, snapshot_candidate_assets, validate_candidate_assets,
    candidate_restore_payload, restore_candidate_assets, recover_candidate_transactions, json_bytes, digest,
)
from scientific_fig_agent.automation.visual_observation_proxy import prepare_provider_images
from scientific_fig_agent.core.config import load_config, load_local_env
from scientific_fig_agent.assembly.svg_rasterizer import render_svg, rasterization_matches, SvgRasterizationError


ROOT = Path(__file__).resolve().parents[1]
RENDERER = ROOT / "assembly" / "procedural_scene_renderer.mjs"
DIAGNOSTICS = ROOT / "assembly" / "scene_diagnostics.mjs"


def _extract_json(text: str) -> dict[str, Any]:
    value = str(text or "").strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        # Providers occasionally append a second action or a short explanation.
        # Decode the first complete object rather than greedily matching from the
        # first opening brace to the last closing brace.
        start = value.find("{")
        if start < 0:
            raise ValueError("Model response did not contain a JSON object.")
        try:
            parsed, _ = json.JSONDecoder().raw_decode(value[start:])
        except json.JSONDecodeError as exc:
            raise ValueError("Model response did not contain one complete JSON action.") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Model response must be one JSON object.")
    return parsed


def case_request_window_exhaustion(exc: Exception, *, phase: str, stage: str,
                                  receipt: Path, ledger: Path, record: dict,
                                  observation: dict | None) -> dict | None:
    """Describe a real paid timeout caused by the case's remaining window.

    This adds evidence only after the receipt, ledger and phase observation
    have been persisted. Fixed request caps and unstarted requests keep their
    original error classification and retry rules.
    """
    from scientific_fig_agent.api.internal_json_transport import InternalJSONLocalLimitError
    if (type(exc) is not InternalJSONLocalLimitError
            or getattr(exc, "_scifig_output_failure", None) != "request_budget_exhausted"
            or getattr(exc, "_scifig_dispatch_attempted", None) is not True
            or not observation):
        return None
    response = getattr(exc, "_scifig_partial_response", None)
    transport = getattr(response, "_scifig_transport", None) or {}
    budget = transport.get("request_budget") or {}
    try:
        duration, remaining, reserve, elapsed = (float(value) for value in (
            budget["timeout_seconds"], budget["case_remaining_seconds"],
            budget["reserved_delivery_seconds"], transport["elapsed_seconds"]))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if (not all(math.isfinite(value) for value in (duration, remaining, reserve, elapsed))
            or not 0 < duration < 300 or not 0 < reserve <= 60
            or not math.isclose(duration, remaining - reserve, rel_tol=1e-9, abs_tol=1e-6)
            or elapsed + .002 < duration
            or budget.get("source") != "case_remaining_and_phase_cap"
            or budget.get("phase") != phase or transport.get("dispatch_attempts") != 1
            or transport.get("finish_reason") is not None
            or record.get("dispatch_attempted") is not True
            or record.get("status") != "failed" or record.get("automatic_retry_eligible") is not False
            or record.get("failure_class") != "request_budget_exhausted"
            or record.get("http_status") is not None
            or observation.get("request_id") != record.get("request_id")
            or observation.get("request_sha256") != record.get("request_sha256")
            or observation.get("phase") != phase or observation.get("stage") != stage
            or not receipt.is_file() or not ledger.is_file()):
        return None
    return {"schema": "scifig-case-request-window-exhausted/v1",
            "reason": "case_request_window_exhausted", "failure_class": "request_budget_exhausted",
            "error_type": type(exc).__name__, "dispatch_attempted": True,
            "phase": phase, "stage": stage, "policy_sha256": observation.get("policy_sha256"),
            "request_id": record["request_id"], "request_sha256": record["request_sha256"],
            "receipt_path": str(receipt.resolve()), "ledger_path": str(ledger.resolve()),
            "phase_observation_id": observation["request_id"],
            "request_budget": budget, "transport": transport,
            "usage": observation.get("usage") or {}, "usage_known": record["usage_known"],
            "observed_epoch": time.time()}


def _image_block(label: str, path: Path) -> list[dict[str, Any]]:
    media_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return [
        {"type": "text", "text": label},
        {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded}"}},
    ]


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "asset"


def _tokens(value: str) -> set[str]:
    stop = {
        "scientific", "publication", "quality", "isolated", "editable", "style",
        "illustration", "icon", "visual", "object", "transparent", "white", "background",
        "with", "without", "from", "into", "text", "label", "labels", "small",
    }
    return {
        token for token in re.findall(r"[a-z0-9]+", value.lower())
        if len(token) > 2 and token not in stop | {"png", "jpg", "jpeg", "image", "asset"}
    }


@dataclass
class AgentState:
    run_dir: Path
    prompt: str
    title: str
    figure_type: str
    sketch: Path | None
    reference_images: list[Path]
    asset_roots: list[Path]
    contract: dict[str, Any] | None = None
    scene: dict[str, Any] | None = None
    preview: Path | None = None
    diagnostics: dict[str, Any] | None = None
    diagnostics_revision: int | None = None
    critic_reports: list[dict[str, Any]] = field(default_factory=list)
    acceptance: dict[str, Any] | None = None
    selected_assets: dict[str, Path] = field(default_factory=dict)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    revision: int = 0
    exported: bool = False
    best_score: float = -1.0
    best_revision: int | None = None

    def as_record(self) -> dict[str, Any]:
        return {
            "schema": "scientific_figure_sol_agent_state/v1",
            "prompt": self.prompt,
            "title": self.title,
            "figure_type": self.figure_type,
            "sketch": str(self.sketch) if self.sketch else None,
            "references": [str(path) for path in self.reference_images],
            "contract": self.contract,
            "scene_path": str(self.run_dir / "scene.json") if self.scene else None,
            "preview": str(self.preview) if self.preview else None,
            "diagnostics": self.diagnostics,
            "diagnostics_revision": self.diagnostics_revision,
            "critic_reports": self.critic_reports,
            "acceptance": self.acceptance,
            "selected_assets": {key: str(value) for key, value in self.selected_assets.items()},
            "revision": self.revision,
            "exported": self.exported,
            "best_score": self.best_score,
            "best_revision": self.best_revision,
        }
    def save_state(self) -> None:
        payload = self.as_record()
        (self.run_dir / "agent_state.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (self.run_dir / "tool_events.json").write_text(
            json.dumps(self.tool_events, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


class SolSession:
    """OpenAI-compatible multimodal session with persistent textual history.

    The proxy does not need to implement native function calling. The model
    emits one strict JSON action per turn and the runtime executes it. This
    keeps the same observe/act/inspect loop while remaining provider portable.
    """

    def __init__(self, *, model: str, base_url: str, ledger: UsageLedger, system: str) -> None:
        from openai import OpenAI

        key = os.environ.get("SCIFIG_API_KEY")
        if not key:
            raise RuntimeError("SCIFIG_API_KEY is not configured.")
        # Keep retries observable and budgeted by the harness.  A retry inside
        # the SDK can otherwise hold one worker for up to 30 minutes (two
        # 900-second attempts) without producing a ledger event.
        timeout = float(os.environ.get("SCIFIG_CONTROLLER_TIMEOUT_SECONDS", "180"))
        self.client = OpenAI(
            base_url=base_url.rstrip("/"),
            api_key=key,
            timeout=timeout,
            max_retries=0,
        )
        self.model = model
        self.ledger = ledger
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system}]

    def ask(self, text: str, images: list[tuple[str, Path]] | None = None, *, stage: str) -> dict[str, Any]:
        from scientific_fig_agent.automation.evolution_runtime import (
            active_policy, apply_request_policy, phase_for_stage, provider_block_kind, ProviderBlocked,
        )
        from scientific_fig_agent.automation.evolution_phase_experience import record_phase_observation
        policy = active_policy()
        provider = self.client.with_options(max_retries=0) if policy and hasattr(self.client, "with_options") else self.client
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        prepared_images = prepare_provider_images(
            list(images or []),
            self.ledger.output.parent / "visual_sources" / "provider_payloads",
        )
        for label, path in prepared_images:
            content.extend(_image_block(label, path))
        self.messages.append({"role": "user", "content": content})
        from scientific_fig_agent.automation.contract_drafts import edit_mode
        from scientific_fig_agent.api.request_replay import bounded_replay_enabled
        actual_base = getattr(self.client, "base_url", None)
        replay_enabled = bounded_replay_enabled(str(actual_base) if actual_base is not None else None)
        if replay_enabled and not policy:
            raise ValueError("Bounded language replay requires an explicit harness policy")
        if policy and (edit_mode() == "draft_patch_v1" or replay_enabled):
            return self._ask_guarded(stage, provider)
        parse_error: Exception | None = None
        for json_attempt in range(2):
            started = time.perf_counter()
            answer: str | None = None
            usage: dict[str, Any] = {}
            finish_reason: str | None = None
            last_error: Exception | None = None
            for attempt, delay in enumerate((0, 2, 6, 14), start=1):
                if delay:
                    time.sleep(delay)
                try:
                    request_kwargs: dict[str, Any] = {
                        "model": self.model,
                        "messages": self.messages,
                    }
                    strict_reasoning_model = str(self.model).startswith("gpt-5.6") or self.model == "gpt-6-astra"
                    request_kwargs[
                        "max_completion_tokens" if strict_reasoning_model else "max_tokens"
                    ] = 16000
                    if not str(self.model).startswith("claude-sonnet-5") and not strict_reasoning_model:
                        request_kwargs["temperature"] = 0
                    request_kwargs["stream"] = True
                    request_kwargs["stream_options"] = {"include_usage": True}
                    applied_route = apply_request_policy(request_kwargs, phase_for_stage(stage))
                    stream = provider.chat.completions.create(**request_kwargs)
                    content_parts: list[str] = []
                    stream_usage: dict[str, Any] = {}
                    stream_finish: str | None = None
                    for chunk in stream:
                        if chunk.usage and hasattr(chunk.usage, "model_dump"):
                            stream_usage = chunk.usage.model_dump()
                        if not chunk.choices:
                            continue
                        choice = chunk.choices[0]
                        if choice.finish_reason:
                            stream_finish = choice.finish_reason
                        if choice.delta.content:
                            content_parts.append(str(choice.delta.content))
                    answer = "".join(content_parts)
                    usage = stream_usage
                    finish_reason = stream_finish
                    break
                except Exception as exc:  # network/proxy failures are resumable
                    last_error = exc
                    record_phase_observation(request_kwargs, phase_for_stage(stage), stage=stage,
                                             error=exc, output_dir=self.ledger.output.parent)
                    blocked = provider_block_kind(exc) if policy else None
                    if blocked:
                        self.ledger.add({"provider": "openai", "model": request_kwargs.get("model", self.model),
                            "stage": stage, "failed": True, "usage_known": False,
                            "failure_class": blocked, "http_status": getattr(exc, "status_code", None),
                            "latency_seconds": round(time.perf_counter() - started, 3)})
                        raise ProviderBlocked(blocked, getattr(exc, "status_code", None)) from None
            if answer is None:
                if json_attempt == 0:
                    self.messages.pop()
                raise RuntimeError(f"Sol request failed after 4 attempts: {last_error}")
            latency = time.perf_counter() - started
            details = usage.get("completion_tokens_details") or {}
            self.ledger.add({
                "provider": "openai", "model": request_kwargs["model"],
                **({"policy_route": applied_route} if applied_route else {}),
                "stage": stage if json_attempt == 0 else f"{stage}.json_recovery",
                **({"usage_known": usage_is_known(usage)} if policy else {}),
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "reasoning_tokens": details.get("reasoning_tokens", 0) or 0,
                "cache_read_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                "latency_seconds": round(latency, 3),
                "finish_reason": finish_reason,
                "json_recovery": json_attempt == 1,
            })
            try:
                parsed = _extract_json(answer)
            except (ValueError, json.JSONDecodeError) as exc:
                parse_error = exc
                record_phase_observation(request_kwargs, phase_for_stage(stage), stage=stage,
                                         usage=usage, error=exc, output_dir=self.ledger.output.parent)
                self.messages.extend([
                    {"role": "assistant", "content": answer},
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was truncated or invalid JSON. Re-emit the same action as one "
                            "complete compact JSON object only. Do not add prose and do not expand the repair scope."
                        ),
                    },
                ])
                continue
            record_phase_observation(request_kwargs, phase_for_stage(stage), stage=stage,
                                     usage=usage, result=parsed, output_dir=self.ledger.output.parent)
            self.messages.append({"role": "assistant", "content": answer})
            return parsed
        raise ValueError("Model did not return complete JSON after one bounded recovery call.") from parse_error

    def _ask_guarded(self, stage: str, provider: Any) -> dict[str, Any]:
        # A granted child is terminal on *any* local/remote failure, including
        # errors before the collector or while publishing its successful bill.
        # Keep this boundary outside the existing request implementation so
        # ordinary, ungranted requests retain their original error behavior.
        recovery_state = {"request": None, "request_id": None,
                          "dispatch_state": "not_dispatched", "journal_complete": False}
        try:
            return self._ask_guarded_operation(stage, provider, recovery_state)
        except Exception as exc:
            request = recovery_state["request"]
            if request is not None:
                exc._scifig_stream_recovery_child_failure = True
                if not recovery_state["journal_complete"]:
                    try:
                        from scientific_fig_agent.api.stream_recovery import finish_stream_recovery
                        finish_stream_recovery(request, run_dir=self.ledger.output.parent,
                            status=("not_dispatched" if recovery_state["dispatch_state"] == "not_dispatched" else "failed"),
                            error=exc, request_id=recovery_state["request_id"])
                    except Exception as journal_error:
                        # Preserve the actual failure. Missing local evidence
                        # cannot authorize a new model/tool request or launch.
                        exc._scifig_stream_recovery_journal_error = {
                            "status": "unavailable", "error_type": type(journal_error).__name__,
                            "request_id": recovery_state["request_id"],
                            "dispatch_state": recovery_state["dispatch_state"]}
            raise

    def _ask_guarded_operation(self, stage: str, provider: Any, recovery_state: dict) -> dict[str, Any]:
        """Use the controller's durable dispatch/usage rules for internal reviews.

        The rendering/acceptance controller owns the same case budget. A review
        is a paid call too, so a crash must leave a reservation and an unchanged
        replay must not reset its two-attempt transport allowance.
        """
        from scientific_fig_agent.automation.sol_figure_agent_v3 import (
            NativeSolFigureHarness, EventLog, ControllerTransportFailure,
            controller_transport_error, persist_controller_transport_failure,
        )
        from scientific_fig_agent.automation.evolution_runtime import (
            active_policy, apply_request_policy, effective_limits, phase_for_stage,
            provider_block_kind, ProviderBlocked,
        )
        from scientific_fig_agent.automation.evolution_phase_experience import (
            record_phase_observation, persist_internal_json_failure,
        )
        from scientific_fig_agent.automation.execution_limits import model_call_count
        from scientific_fig_agent.api.internal_json_transport import (
            collect_json_stream, internal_request_deadline, InternalJSONCaseBudgetStop,
        )
        from scientific_fig_agent.api.stream_recovery import (
            prepare_stream_recovery, finish_stream_recovery, is_stream_recovery_request,
            complete_recovery_json,
        )

        phase = phase_for_stage(stage)
        run_dir = self.ledger.output.parent
        gateway_owned = os.environ.get("SCIFIG_RETRY_OWNER") == "gateway"
        from scientific_fig_agent.api.request_replay import (
            bounded_replay_enabled, new_retry_group, retry_headers, retryable_language_error,
        )
        actual_base = getattr(provider, "base_url", None)
        replay_enabled = bounded_replay_enabled(str(actual_base) if actual_base is not None else None)
        def guard(wait_seconds=0):
            owner_guard = getattr(self, "execution_guard", None)
            if owner_guard is not None:
                owner_guard(wait_seconds)
            else:
                from scientific_fig_agent.automation.call_budget_policy import call_budget_limit_reached
                if call_budget_limit_reached(run_dir, int(effective_limits(active_policy())["calls"]),
                                             phase=phase, source="review_recovery"):
                    raise RuntimeError("Review recovery blocked: model_call_limit_reached")
        dispatch = SimpleNamespace(run_dir=run_dir, ledger=self.ledger,
            events=EventLog(run_dir / "transcript.jsonl"), _phase=lambda: phase,
            _controller_recovery_guard=guard)
        for json_attempt in range(2):
            current_stage = stage if json_attempt == 0 else f"{stage}.json_recovery"
            request = {"model": self.model, "messages": self.messages,
                       "stream": True, "stream_options": {"include_usage": True}}
            strict = str(self.model).startswith("gpt-5.6") or self.model == "gpt-6-astra"
            request["max_completion_tokens" if strict else "max_tokens"] = 16000
            if not strict and not str(self.model).startswith("claude-sonnet-5"):
                request["temperature"] = 0
            route = apply_request_policy(request, phase)
            from scientific_fig_agent.api.request_capacity import apply_completion_capacity
            capacity = apply_completion_capacity(request, phase=phase)
            replay_group = new_retry_group() if replay_enabled else None
            replay_wire = copy.deepcopy(request) if replay_enabled else None
            # The extra iteration is reachable only through an explicitly
            # journalled replacement step after an interrupted stream. It is
            # neither another transport retry nor another product launch.
            for replay_index in range(1, 3 if replay_enabled else (1 if gateway_owned else 2) + 2):
                if replay_enabled:
                    request = copy.deepcopy(replay_wire)
                    request["extra_headers"] = {**(request.get("extra_headers") or {}),
                        **retry_headers(replay_group, replay_index, "language", cause="transport_interrupted" if replay_index == 2 else None),
                        }
                try:
                    internal_request_deadline(phase)  # stop before creating a paid reservation
                except InternalJSONCaseBudgetStop as exc:
                    observation = record_phase_observation(request, phase, stage=current_stage,
                        error=exc, output_dir=run_dir)
                    if observation is not None:
                        exc._scifig_phase_request_id = observation["request_id"]
                    raise
                request_hash, receipt, attempt, request_id = NativeSolFigureHarness._claim_controller_request(dispatch, request)
                if recovery_state["request"] is not None:
                    recovery_state["request_id"] = request_id
                record = {"provider": "openai", "model": request["model"], "stage": current_stage,
                    "policy_route": route, "request_sha256": request_hash, "request_id": request_id,
                    "attempt_number": attempt, "max_attempts": 2 if replay_enabled else 1 if gateway_owned else 2, "transport_attempts": 1,
                    **({"retry_group": replay_group, "retry_attempt": replay_index,
                        "retry_route": "primary" if replay_index == 1 else "alternate", "retry_kind": "language",
                        "request_retry_profile": os.environ.get("SCIFIG_REQUEST_RETRY")} if replay_enabled else {}),
                    "status": "started", "usage_known": False, "input_tokens": None,
                    "output_tokens": None, "dispatch_uncertain": True, "json_recovery": json_attempt == 1}
                if capacity is not None:
                    record["completion_capacity"] = capacity
                previous_usage = self.ledger.output.read_bytes() if self.ledger.output.exists() else None
                previous_records = list(self.ledger.records)
                reservation = NativeSolFigureHarness._persist_controller_usage(dispatch, record)
                started = time.perf_counter()
                response, usage, finish, chunks = None, {}, None, 0
                dispatch.events.append("provider_request_attempt", {
                    "phase": phase, "model": request["model"], "request_sha256": request_hash,
                    "request_id": request_id, "attempt": attempt, "stage": current_stage,
                    "usage_known": False})
                try:
                    budget = internal_request_deadline(phase)  # a retry backoff may have used the remaining window
                    if recovery_state["request"] is not None:
                        recovery_state["dispatch_state"] = "dispatch_uncertain"
                    response = collect_json_stream(provider, request,
                        timeout_seconds=budget["timeout_seconds"], request_budget=budget)
                    if recovery_state["request"] is not None:
                        recovery_state["dispatch_state"] = "response_complete"
                    usage = response.usage.model_dump() if response.usage is not None else {}
                    finish = response.choices[0].finish_reason
                    answer = response.choices[0].message.content
                except Exception as exc:
                    if is_stream_recovery_request(request):
                        exc._scifig_stream_recovery_child_failure = True
                    response = getattr(exc, "_scifig_partial_response", None)
                    if response is not None:
                        usage = response.usage.model_dump() if response.usage is not None else {}
                        finish = response.choices[0].finish_reason
                        chunks = (getattr(response, "_scifig_transport", None) or {}).get("chunks", 0)
                    dispatched = getattr(exc, "_scifig_dispatch_attempted", None) is not False
                    if recovery_state["request"] is not None and not dispatched:
                        recovery_state["dispatch_state"] = "not_dispatched"
                    stream_state = getattr(response, "_scifig_transport", None) or {}
                    external = (controller_transport_error(exc) if dispatched and
                        stream_state.get("mode") == "stream" and stream_state.get("dispatch_attempts") == 1 else None)
                    blocked = provider_block_kind(exc)
                    replay_retryable = (replay_enabled and dispatched and replay_index == 1
                        and retryable_language_error(exc))
                    retryable = (not gateway_owned and not is_stream_recovery_request(request)
                        and attempt == 1 and chunks == 0 and not usage
                        and getattr(exc, "status_code", None) in {502, 503, 504}
                        and blocked == "provider_unavailable"
                        and not getattr(exc, "_scifig_output_failure", None))
                    failed = {**record, "status": "failed" if dispatched else "not_dispatched",
                        "dispatch_attempted": dispatched, "dispatch_uncertain": False,
                        "usage_known": usage_is_known(usage),
                        "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
                        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                        "cache_read_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                        "finish_reason": finish, "http_status": getattr(exc, "status_code", None),
                        "error_type": type(exc).__name__, "failure_class": getattr(exc, "_scifig_output_failure", None) or blocked,
                        "automatic_retry_eligible": retryable or replay_retryable,
                        "retry_not_before_epoch": time.time() + 15 if retryable else None,
                        "latency_seconds": round(time.perf_counter() - started, 3)}
                    if external:
                        transport = {
                            "operation": "validate" if external["kind"] == "incomplete_stream_protocol"
                                else "iterate" if stream_state["stream_created"] else "create",
                            "dispatch_attempted": True, "stream_created": stream_state["stream_created"],
                            "chunks": chunks, "received_chunk": chunks > 0,
                            "first_chunk_seconds": stream_state.get("first_event_seconds"),
                            "stream_ended": stream_state["stream_ended"], "finish_reason": finish,
                            "elapsed_seconds": failed["latency_seconds"],
                        }
                        # A partial review is never JSON repair or an automatic
                        # transport retry, even if usage arrived before failure.
                        retryable = False
                        failed.update(failure_class="transport_interrupted", exception=external,
                            transport=transport, automatic_retry_eligible=replay_retryable, retry_not_before_epoch=None)
                    evidence = persist_internal_json_failure(request, phase, response=response, error=exc,
                        request_id=request_id, stage=current_stage, output_dir=run_dir,
                        receipt=receipt, receipt_record=failed, ledger=self.ledger.output)
                    if evidence is not None:
                        failed["output_evidence"] = evidence
                    if dispatched:
                        NativeSolFigureHarness._persist_controller_usage(dispatch, failed, reservation)
                    else:
                        self._rollback_undispatched_review(request_id, reservation, previous_records, previous_usage)
                    NativeSolFigureHarness._finish_controller_request(receipt, {"schema": "scifig-controller-dispatch/v2", **failed})
                    dispatch.events.append("provider_api_error", {
                        "phase": phase, "model": request["model"], "stage": current_stage,
                        "request_id": request_id, "request_sha256": request_hash, "http_status": failed["http_status"],
                        "error_type": failed["error_type"], "usage_known": failed["usage_known"],
                        "automatic_retry": retryable, "retryable": retryable, "dispatch_attempted": dispatched})
                    observation = record_phase_observation(request, phase, stage=current_stage,
                        usage=usage, response=response, error=exc, output_dir=run_dir,
                        request_id=request_id)
                    if observation is not None:
                        exc._scifig_phase_request_id = observation["request_id"]
                    window_exhaustion = case_request_window_exhaustion(exc, phase=phase,
                        stage=current_stage, receipt=receipt, ledger=self.ledger.output,
                        record=failed, observation=observation)
                    if window_exhaustion is not None:
                        exc._scifig_case_window_exhausted = window_exhaustion
                    finish_stream_recovery(request, run_dir=run_dir,
                        status="failed" if dispatched else "not_dispatched", response=response,
                        error=exc, request_id=request_id)
                    if external:
                        try:
                            from scientific_fig_agent.automation.evolution_runtime import policy_hash
                            evidence = persist_controller_transport_failure(run_dir, record=failed,
                                receipt_path=receipt, ledger_path=self.ledger.output, phase=phase,
                                policy_sha256=policy_hash(active_policy()), exception=external,
                                content_parts=[response.choices[0].message.content or ""], calls={},
                                usage=usage, transport=transport)
                        except Exception as diagnostic_error:
                            exc._scifig_controller_transport_evidence_error = {
                                "exception": external, "request_id": request_id, "phase": phase,
                                "status": "unavailable", "diagnostic_error_type": type(diagnostic_error).__name__}
                            raise exc
                        if replay_enabled:
                            if replay_retryable:
                                continue
                            stopped = ControllerTransportFailure(evidence)
                            stopped._scifig_request_replay_exhausted = {
                                "reason": "language_request_replay_failed", "retry_group": replay_group,
                                "attempts": replay_index, "maximum_attempts": 2,
                                "request_id": request_id, "operation_complete": False}
                            raise stopped from exc
                        recovered = prepare_stream_recovery(request, error=exc, phase=phase,
                            run_dir=run_dir, request_id=request_id, partial_response=response)
                        if recovered is not None:
                            # Record the durable grant before guard/claim/local
                            # evidence writes can fail outside the collector.
                            recovery_state.update(request=recovered, request_id=None,
                                dispatch_state="not_dispatched", journal_complete=False)
                            guard()
                            request = recovered
                            current_stage = stage + ".stream_recovery"
                            continue
                        stopped = ControllerTransportFailure(evidence)
                        if is_stream_recovery_request(request):
                            stopped._scifig_stream_recovery_child_failure = True
                        raise stopped from exc
                    if replay_enabled:
                        if replay_retryable:
                            if isinstance(evidence, dict) and evidence.get("status") == "unavailable":
                                raise RuntimeError("Language request replay blocked: local evidence persistence failed") from exc
                            continue
                        if retryable_language_error(exc):
                            exc._scifig_request_replay_exhausted = {
                                "reason": "language_request_replay_failed", "retry_group": replay_group,
                                "attempts": replay_index, "maximum_attempts": 2,
                                "request_id": request_id, "operation_complete": False}
                        raise
                    if retryable:
                        continue
                    if blocked:
                        if is_stream_recovery_request(request):
                            raise
                        raise ProviderBlocked(blocked, getattr(exc, "status_code", None)) from None
                    raise
                completed = {**record, "status": "completed", "dispatch_uncertain": False,
                    "usage_known": usage_is_known(usage),
                    "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "cache_read_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    "finish_reason": finish, "latency_seconds": round(time.perf_counter() - started, 3)}
                NativeSolFigureHarness._persist_controller_usage(dispatch, completed, reservation)
                NativeSolFigureHarness._finish_controller_request(receipt, {"schema": "scifig-controller-dispatch/v2", **completed})
                break
            try:
                parsed = (complete_recovery_json(answer) if is_stream_recovery_request(request)
                          else _extract_json(answer))
            except Exception as exc:
                if is_stream_recovery_request(request):
                    exc._scifig_stream_recovery_child_failure = True
                exc._scifig_json_parser_attempted = True
                finish_stream_recovery(request, run_dir=run_dir, status="failed",
                    response=response, error=exc, request_id=request_id)
                evidence = persist_internal_json_failure(request, phase, response=response, error=exc,
                    request_id=request_id, stage=current_stage, output_dir=run_dir,
                    receipt=receipt, receipt_record=completed, ledger=self.ledger.output)
                if evidence is not None:
                    try:
                        NativeSolFigureHarness._finish_controller_request(receipt,
                            {"schema": "scifig-controller-dispatch/v2", **completed, "output_evidence": evidence})
                    except OSError as diagnostic_error:
                        # The original completed receipt/bill already exists.
                        # Failure to add its diagnostic backlink must not turn
                        # this parse error into a different retry/exception.
                        evidence["receipt_reference_status"] = "unavailable"
                        evidence["receipt_reference_error_type"] = type(diagnostic_error).__name__
                record_phase_observation(request, phase, stage=current_stage, usage=usage, response=response,
                                         error=exc, output_dir=run_dir, request_id=request_id)
                if replay_enabled or not isinstance(exc, ValueError) or is_stream_recovery_request(request):
                    raise
                if json_attempt:
                    raise ValueError("Model did not return complete JSON after one bounded recovery call.") from exc
                self.messages.extend([{"role": "assistant", "content": answer}, {"role": "user", "content":
                    "Re-emit the same review as one complete compact JSON object only. Do not add prose or expand the review scope."}])
                continue
            record_phase_observation(request, phase, stage=current_stage, usage=usage, response=response,
                                     result=parsed, output_dir=run_dir, request_id=request_id)
            finish_stream_recovery(request, run_dir=run_dir, status="completed",
                response=response, request_id=request_id)
            if recovery_state["request"] is not None:
                recovery_state["journal_complete"] = True
            self.messages.append({"role": "assistant", "content": answer})
            return parsed
        raise RuntimeError("Internal review failed without a completed response")

    def _rollback_undispatched_review(self, request_id, index, records, snapshot):
        """Undo only the last unpaid reservation; preserve every earlier bill.

        The enclosing product lock serializes this ledger. Strong collector
        evidence that dispatch never began is required by the sole caller.
        """
        import tempfile
        if (index != len(records) or len(self.ledger.records) != index + 1
                or self.ledger.records[index].get("request_id") != request_id):
            raise RuntimeError("Undispatched review reservation changed; reconciliation required")
        if snapshot is None:
            self.ledger.output.unlink(missing_ok=True)
        else:
            descriptor, name = tempfile.mkstemp(prefix=".review-cancel-", dir=self.ledger.output.parent)
            temporary = Path(name)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(snapshot)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.ledger.output)
            finally:
                temporary.unlink(missing_ok=True)
        self.ledger.records = records


AGENT_SYSTEM = r"""
You are the autonomous lead scientific-figure engineer. You are not a one-shot SVG generator. You must operate
the supplied tools in an observe -> plan -> build -> render -> inspect -> local repair -> acceptance loop.

NON-NEGOTIABLE SCIENTIFIC FIGURE CONTRACT
1. Scientific logic and reading order come before decoration. Preserve the supplied sketch topology when present.
2. Use a strict hierarchy: 2-7 top-level narrative regions; each contains 1-6 second-level compound components;
   atomic labels, photos, icons, charts, token rows and arrows live inside components. Never flatten dozens of
   photo slots or labels into peer regions.
3. Literal visible words are native editable text elements. Never place titles, labels, captions, axes, legends,
   formulas, checklists, tables or prose inside raster images. Raster generation is allowed only for local
   scientific icons, apparatus, organisms, scenes or uploaded photo content.
4. Charts, tables, matrices, boxes, tokens, axes, arrows and connectors are native vector elements.
5. Every scene element has region_id, component_id and z. Every connector has a deliberate path. Backgrounds
   are behind content; connectors are behind nodes but above region backgrounds; labels are above visuals.
6. Respect real two-dimensional capacity: rendered text width/height, icon foreground size, minimum chart size,
   title safety zones, spacing and connector corridors. Do not use component count as a proxy for occupied area.
7. Generated icons must come from Image2 or the reviewed generated pool. Do not generate a whole figure bitmap.
8. After a critic identifies a bad region, you may reflow components only inside that parent region. Freeze passed
   top-level regions, global reading order, cross-region topology and major anchors.
9. Do not finish until the deterministic diagnostic has no errors, visual critic has inspected the final raster,
   independent acceptance passes, and editable SVG and PPT have been exported.
10. Before placing atoms, establish a composition grammar. Repeated narrative stages share a grid, equal frame
    treatment, header baseline and visual scale. Swimlanes share column boundaries. A feedback loop gets a reserved
    corridor and must not run through labels or nodes. Do not improvise each stage as an unrelated mini-poster.
11. Optimize for signal, not maximum element count. If a component is crowded, first shorten labels, merge repeated
    annotations, remove decorative atoms and retain one dominant visual. More recovered semantics do not justify
    fragmented micro-labels. A concise native label plus a clear visual is better than several 8-9 px labels.
12. Use visual roles consistently: title >= 28 px, stage/header 14-20 px, body labels >= 11 px, tiny annotations
    only when scientifically indispensable. Repeated icons and charts at the same hierarchy must have comparable
    foreground area, not merely equal PNG boxes.
13. Component bboxes are real containers. Keep their atomic content inside them. Only canvas backgrounds, global titles,
    lane/region frames and cross-region connectors may escape a component bbox, and those atoms must declare layout_role
    as canvas_background, global_title, lane_frame, region_frame or cross_region_connector.

Return exactly one JSON object per turn:
{"action":"tool_name","arguments":{...},"reason":"brief decision rationale"}

TOOLS
- save_contract: arguments.contract must include canvas, reading_order, regions[{id,label,role,bbox,level:1}],
  components[{id,region_id,parent_component_id,type,bbox,importance,render_strategy}], semantic_relations, palette, typography,
  asset_queries, protected_anchors, and layout_system. Bboxes are [x,y,w,h]. layout_system must define primary_axis,
  alignment_groups, scale_groups, connector_corridors, component_density_targets, and reduction_policy. Use component
  IDs in alignment/scale groups. This is the executable composition blueprint, not prose decoration advice.
- search_assets: {queries:[string], limit_per_query:int}. Returns candidates and a contact sheet.
- generate_icon: {asset_id, concept, reference_crop_bbox:[x,y,w,h] optional}. Creates one no-text Image2 icon.
- write_scene: {scene:{canvas,metadata,regions,components,elements,markerColors}}. Supported element types are rect,
  ellipse,text,image,connector,tokenRow,polygon. All text must use type=text. Image src must name a selected asset.
  For compound labels, use ONE text element with runs, e.g. [{text:"Motion cues F"},
  {text:"m",baselineShift:"sub",fontScale:0.7}]. Include word spaces explicitly. Never position the
  phrase, base symbol and subscript as three independent text boxes. runs describes one line; use separate
  whole-label elements for multiline formulas. fill/stroke may be solid colors or linear-gradient(angledeg,
  color percentage, color percentage); the renderer compiles these to SVG paint servers. Do not use url()
  references to undeclared gradients, radial gradients or CSS background declarations.
- render_scene: {}. Renders current SceneSpec and supplies the raster on the next turn.
- run_diagnostics: {}. Checks canvas/text/path geometry.
- request_visual_critic: {}. Invokes an independent strong visual critic on sketch versus current raster.
- patch_scene: {ops:[{op:"add",value:element}|{op:"replace",id:string,value:element}|{op:"remove",id:string}],
  target_region_ids:[string]}. Only failing parent regions may be patched after critic review.
- rebuild_components: {target_region_ids:[string],components:[{component_id:string,elements:[element,...]}]}.
  Atomically replaces all atomic elements inside named failing compound components while preserving their component
  bboxes, parent regions, other passed components and global topology. Prefer this for a broken chart, assay, gate,
  ranked-list, model block or other multi-element local module.
- export_outputs: {}. Exports editable SVG and PPT plus PNG previews.
- request_acceptance: {}. Invokes an independent final semantic and visual gate.
- finish: {summary:string}. Accepted only after all gates and exports pass.
"""


CRITIC_SYSTEM = r"""
You are an independent publication visual critic. Compare the authoritative prompt, source sketch/reference and
the actual rasterized render. Inspect every top-level region and its compound components. Catch title collisions,
tiny or rasterized text, clipped content, implausible whitespace, inconsistent scale, weak visual hierarchy,
connector mistakes, lost branches, wrong z-order, insufficient pictorial content and mismatch to the source.
Do not reward element count. Penalize a complete-but-fragmented figure when a smaller number of stronger compound
components would communicate better. Explicitly inspect: shared grid/column alignment, repeated header baselines,
same-tier icon foreground scale, minimum readable text, text broken into label fragments, occupied-area balance,
and whether feedback/cross-region connectors have a clean reserved corridor. A figure cannot pass merely because
all requested nouns are present. Do not redesign passed regions. Return only JSON:
{"accepted":boolean,"score":0..100,"failing_regions":[{"region_id":string,"severity":"blocking"|"major"|"minor",
"failure_types":[string],"evidence":string,"repair_scope":string}],"global_issues":[string],"reason":string}
"""


ACCEPTANCE_SYSTEM = r"""
You are the final independent acceptance gate for an editable scientific figure. Compare prompt, source sketch and
final raster. Fail if scientific stages/relations are wrong, visible text is missing or rasterized, key content is
unreadable, a major region is sparse/crowded, connectors are wrong, or the visual is not publication-ready. Also fail
when repeated stages do not share a clear grid, same-tier visuals have inconsistent scale, labels are unnecessarily
fragmented, or the figure is semantically complete but visually less coherent than a careful human reconstruction.
Return only JSON: {"accepted":boolean,"semantic_fidelity":0..100,"visual_quality":0..100,
"editability":0..100,"blocking_reasons":[string],"reason":string}.
"""


class SolFigureAgent:
    def __init__(self, *, input_payload: dict[str, Any], sketch: Path | None,
                 reference_images: list[Path], run_dir: Path, max_steps: int = 96,
                 resume: bool = False, image_model: str | None = None) -> None:
        load_local_env(ROOT)
        cfg = load_config(ROOT / "config.yaml")
        route = cfg["model_routing"]
        self.model = str(route["intent"]["model"])
        self.base_url = str(route["openai_base_url"])
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        recover_candidate_transactions(self.run_dir)
        self.ledger = UsageLedger(run_dir / "model_usage.json")
        self.max_steps = max_steps
        self.session_step_budget = 18
        self.input_payload = input_payload
        prompt = str(input_payload.get("prompt") or input_payload.get("figure_description") or "")
        self.state = AgentState(
            run_dir=run_dir,
            prompt=prompt,
            title=str(input_payload.get("title") or "Scientific figure"),
            figure_type=str(input_payload.get("figure_type") or "scientific_figure"),
            sketch=sketch,
            reference_images=reference_images,
            asset_roots=self._asset_roots(sketch),
        )
        if resume and (run_dir / "agent_state.json").is_file():
            self._restore_state()
        else:
            shutil.copy2(sketch, run_dir / "source_sketch.png") if sketch else None
            for index, reference in enumerate(reference_images, start=1):
                shutil.copy2(reference, run_dir / f"reference_{index}{reference.suffix.lower()}")
            (run_dir / "input.json").write_text(
                json.dumps(input_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        self.session = SolSession(
            model=self.model, base_url=self.base_url, ledger=self.ledger, system=AGENT_SYSTEM
        )
        image_api_config = {
            **cfg["api"], "chat_model": self.model, "base_url": self.base_url,
        }
        selected_image_model = image_model or os.environ.get("SCIFIG_IMAGE_MODEL")
        if selected_image_model:
            image_api_config["image_model"] = selected_image_model
        self.image_model = str(image_api_config["image_model"])
        self.image_client = OpenAICompatibleClient(image_api_config)
        self.last_extra_images: list[tuple[str, Path]] = []

    def _restore_state(self) -> None:
        payload = json.loads((self.run_dir / "agent_state.json").read_text(encoding="utf-8"))
        contract_path = self.run_dir / "figure_contract.json"
        scene_path = self.run_dir / "scene.json"
        self.state.contract = json.loads(contract_path.read_text(encoding="utf-8")) if contract_path.is_file() else payload.get("contract")
        self.state.scene = json.loads(scene_path.read_text(encoding="utf-8")) if scene_path.is_file() else None
        # An explicit null preview means the current revision has not been
        # rendered yet. Falling back to an older final.png in that case lets a
        # resumed critic inspect stale pixels while believing they belong to
        # the new SceneSpec revision. Keep the fallback only for legacy state
        # files that predate the preview field entirely.
        if "preview" in payload:
            preview = Path(str(payload["preview"])) if payload.get("preview") else None
        else:
            legacy_preview = self.run_dir / "final.png"
            preview = legacy_preview if legacy_preview.is_file() else None
        self.state.preview = preview if preview and preview.is_file() else None
        self.state.diagnostics = payload.get("diagnostics")
        self.state.diagnostics_revision = payload.get("diagnostics_revision")
        self.state.critic_reports = list(payload.get("critic_reports") or [])
        self.state.acceptance = payload.get("acceptance")
        self.state.revision = int(payload.get("revision") or 0)
        self.state.exported = bool(payload.get("exported"))
        if self.state.preview and not rasterization_matches(self.run_dir / "final.svg", self.state.preview):
            # A legacy/stale PNG is not a current observation on resume. The
            # existing render tool will regenerate it before any new review.
            self.state.preview = None
            self.state.acceptance = None
            self.state.exported = False
        self.state.best_score = float(payload.get("best_score") or -1)
        self.state.best_revision = payload.get("best_revision")
        event_path = self.run_dir / "tool_events.json"
        self.state.tool_events = json.loads(event_path.read_text(encoding="utf-8")) if event_path.is_file() else []
        for asset_id, raw_path in (payload.get("selected_assets") or {}).items():
            path = Path(str(raw_path))
            if path.is_file():
                self.state.selected_assets[str(asset_id)] = path
                if path.parent == self.run_dir / "assets" and not path.name.startswith("asset_"):
                    self._clean_icon_background(path)

    def _asset_roots(self, sketch: Path | None) -> list[Path]:
        roots = [ROOT / "data" / "generated_icon_pool", ROOT / "data" / "assets"]
        if sketch:
            roots.insert(0, sketch.parent)
            icon_family = sketch.parent / "generated_assets" / "icon_family"
            if icon_family.is_dir():
                roots.insert(0, icon_family)
        return [path for path in roots if path.exists()]

    def _initial_images(self) -> list[tuple[str, Path]]:
        images: list[tuple[str, Path]] = []
        if self.state.sketch:
            images.append(("AUTHORITATIVE IMAGE2 SKETCH / GEOMETRY REFERENCE", self.state.sketch))
        images.extend((f"OPTIONAL REFERENCE IMAGE {i}", path) for i, path in enumerate(self.state.reference_images, 1))
        return images

    def _resume_instruction(self, *, reason: str) -> tuple[str, list[tuple[str, Path]]]:
        latest = self.state.critic_reports[-1] if self.state.critic_reports else None
        instruction = (
            f"Continue the autonomous job in a fresh bounded context ({reason}). Do not restart or globally redesign. "
            "Use the persisted contract and current best candidate. Prefer deletion, consolidation and compound-component "
            "rebuilds over adding more atoms when density or consistency is the problem. Observe the current render before "
            "editing; then repair only failing parent regions, rerender, run diagnostics, re-critic, export and request "
            "acceptance. CURRENT STATE:\n"
            + json.dumps({
                "revision": self.state.revision,
                "best_revision": self.state.best_revision,
                "best_score": self.state.best_score,
                "contract": self.state.contract,
                "diagnostics": self.state.diagnostics,
                "latest_critic": latest,
                "exported": self.state.exported,
                "accepted": bool(self.state.acceptance and self.state.acceptance.get("accepted")),
            }, ensure_ascii=False)
        )
        images = self._initial_images()
        if self.state.preview:
            images.append((f"CURRENT RENDER REVISION {self.state.revision}", self.state.preview))
        return instruction, images

    def run(self) -> dict[str, Any]:
        required = self.input_payload.get("required_regions") or []
        if self.state.tool_events:
            instruction, images = self._resume_instruction(reason="persisted process resume")
        else:
            instruction = (
                "Begin the complete autonomous job. First inspect the prompt and supplied images, then save a hierarchical "
                "figure contract before writing any scene. The source sketch is authoritative for geometry/topology, not a "
                "bitmap to embed. Required semantic regions: " + json.dumps(required, ensure_ascii=False) + "\nPROMPT:\n" + self.state.prompt
            )
            images = self._initial_images()
        finished = False
        first_step = len(self.state.tool_events) + 1
        session_steps = 0
        for step in range(first_step, first_step + self.max_steps):
            if session_steps >= self.session_step_budget:
                self.session = SolSession(
                    model=self.model, base_url=self.base_url, ledger=self.ledger, system=AGENT_SYSTEM
                )
                instruction, images = self._resume_instruction(reason="automatic context rotation")
                session_steps = 0
            action = self.session.ask(instruction, images, stage=f"sol_agent.step_{step}")
            session_steps += 1
            images = []
            tool_name = str(action.get("action") or "")
            arguments = action.get("arguments") if isinstance(action.get("arguments"), dict) else {}
            result = self._execute(tool_name, arguments)
            event = {
                "step": step, "action": tool_name, "reason": action.get("reason"),
                "arguments_summary": self._summarize_arguments(arguments), "result": result,
            }
            self.state.tool_events.append(event)
            self.state.save_state()
            if tool_name == "finish" and result.get("ok"):
                finished = True
                break
            instruction = "TOOL RESULT\n" + json.dumps(result, ensure_ascii=False)
            images = self.last_extra_images
            self.last_extra_images = []
        if not finished:
            return {
                "status": "incomplete_but_resumable",
                "reason": f"safety cap reached after {self.max_steps} tool steps",
                "run_dir": str(self.run_dir),
                "revision": self.state.revision,
                "best_score": self.state.best_score,
                "resume_command": "rerun the same command with --resume",
            }
        return {
            "run_dir": str(self.run_dir), "scene": str(self.run_dir / "scene.json"),
            "svg": str(self.run_dir / "final.svg"), "png": str(self.run_dir / "final.png"),
            "acceptance": self.state.acceptance,
            "steps": len(self.state.tool_events),
        }

    @staticmethod
    def _summarize_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
        summary = dict(arguments)
        scene = summary.pop("scene", None)
        if isinstance(scene, dict):
            summary["scene_summary"] = {
                "regions": len(scene.get("regions", [])), "components": len(scene.get("components", [])),
                "elements": len(scene.get("elements", [])),
            }
        ops = summary.get("ops")
        if isinstance(ops, list):
            summary["ops"] = [{"op": op.get("op"), "id": op.get("id") or op.get("value", {}).get("id")} for op in ops]
        return summary

    def _execute(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "save_contract": self._save_contract,
            "search_assets": self._search_assets,
            "generate_icon": self._generate_icon,
            "write_scene": self._write_scene,
            "render_scene": self._render_scene,
            "run_diagnostics": self._run_diagnostics,
            "request_visual_critic": self._request_visual_critic,
            "patch_scene": self._patch_scene,
            "rebuild_components": self._rebuild_components,
            "export_outputs": self._export_outputs,
            "request_acceptance": self._request_acceptance,
            "finish": self._finish,
        }
        if action not in handlers:
            return {"ok": False, "error": f"Unknown action {action!r}", "allowed": sorted(handlers)}
        try:
            return handlers[action](args)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def _save_contract(self, args: dict[str, Any]) -> dict[str, Any]:
        contract = args.get("contract")
        if not isinstance(contract, dict):
            return {"ok": False, "error": "contract must be an object"}
        regions = [item for item in contract.get("regions", []) if isinstance(item, dict)]
        components = [item for item in contract.get("components", []) if isinstance(item, dict)]
        if not 2 <= len(regions) <= 7:
            return {"ok": False, "error": "contract requires 2-7 top-level regions"}
        region_ids = {str(item.get("id")) for item in regions}
        if any(str(item.get("region_id")) not in region_ids for item in components):
            return {"ok": False, "error": "every component must reference a top-level region"}
        allowed_strategies = {"native", "image2_icon", "uploaded_photo", "hybrid"}
        missing_strategy = [str(item.get("id")) for item in components if item.get("render_strategy") not in allowed_strategies]
        if missing_strategy:
            return {
                "ok": False,
                "error": "every component requires render_strategy: native, image2_icon, uploaded_photo, or hybrid",
                "components": missing_strategy,
            }
        counts = {rid: sum(1 for item in components if str(item.get("region_id")) == rid) for rid in region_ids}
        if any(count < 1 or count > 6 for count in counts.values()):
            return {"ok": False, "error": "each top-level region requires 1-6 second-level components", "counts": counts}
        canvas = contract.get("canvas") or {}
        try:
            canvas_w = float(canvas.get("width")); canvas_h = float(canvas.get("height"))
        except (TypeError, ValueError):
            return {"ok": False, "error": "contract canvas requires numeric width and height"}
        if canvas_w <= 0 or canvas_h <= 0:
            return {"ok": False, "error": "contract canvas width and height must be positive"}
        component_ids = {str(item.get("id")) for item in components}
        for item in regions + components:
            bbox = item.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                return {"ok": False, "error": f"{item.get('id')} requires bbox [x,y,w,h]"}
            try:
                x, y, w, h = [float(value) for value in bbox]
            except (TypeError, ValueError):
                return {"ok": False, "error": f"{item.get('id')} bbox must be numeric"}
            if w <= 0 or h <= 0 or x < -1 or y < -1 or x + w > canvas_w + 1 or y + h > canvas_h + 1:
                return {"ok": False, "error": f"{item.get('id')} bbox is invalid or outside canvas"}
        layout = contract.get("layout_system")
        required_layout_keys = {
            "primary_axis", "alignment_groups", "scale_groups", "connector_corridors",
            "component_density_targets", "reduction_policy",
        }
        if not isinstance(layout, dict) or not required_layout_keys <= set(layout):
            return {
                "ok": False,
                "error": "layout_system is incomplete",
                "required": sorted(required_layout_keys),
            }
        if str(layout.get("primary_axis")) not in {"horizontal", "vertical", "layered", "radial", "freeform"}:
            return {"ok": False, "error": "layout_system.primary_axis is invalid"}
        for group_key in ("alignment_groups", "scale_groups"):
            groups = layout.get(group_key)
            if not isinstance(groups, list):
                return {"ok": False, "error": f"layout_system.{group_key} must be a list"}
            for group in groups:
                members = {str(value) for value in (group or {}).get("component_ids", [])}
                unknown = sorted(members - component_ids)
                if unknown:
                    return {"ok": False, "error": f"{group_key} contains unknown components", "components": unknown}
        corridors = layout.get("connector_corridors")
        if not isinstance(corridors, list):
            return {"ok": False, "error": "layout_system.connector_corridors must be a list"}
        for corridor in corridors:
            bbox = (corridor or {}).get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                return {"ok": False, "error": "each connector corridor requires bbox [x,y,w,h]"}
        density = layout.get("component_density_targets")
        if not isinstance(density, (dict, list)):
            return {"ok": False, "error": "component_density_targets must be an object or list"}
        if not str(layout.get("reduction_policy") or "").strip():
            return {"ok": False, "error": "layout_system.reduction_policy must be explicit"}
        self.state.contract = contract
        (self.run_dir / "figure_contract.json").write_text(
            json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return {
            "ok": True, "regions": len(regions), "components": len(components),
            "component_counts": counts,
            "composition_blueprint": {
                "alignment_groups": len(layout.get("alignment_groups", [])),
                "scale_groups": len(layout.get("scale_groups", [])),
                "connector_corridors": len(layout.get("connector_corridors", [])),
            },
        }

    def _search_assets(self, args: dict[str, Any]) -> dict[str, Any]:
        queries = [str(item) for item in args.get("queries", []) if str(item).strip()]
        limit = max(1, min(12, int(args.get("limit_per_query") or 5)))
        files: list[Path] = []
        for root in self.state.asset_roots:
            files.extend(path for path in root.rglob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg"})
        excluded = {self.state.sketch.resolve()} if self.state.sketch else set()
        excluded.update(path.resolve() for path in self.state.reference_images)
        banned_stems = {
            "ours", "codex", "sketch", "preview", "slide", "final", "contact_sheet",
            # Harness QA artifacts are observations of a previous run, not
            # reusable semantic assets. Exposing them lets a full montage or
            # overlay masquerade as a local icon candidate.
            "region_montage", "layout_overlay", "source_model_observation",
            "visual_observation", "icon_mask_reference",
        }
        files = [
            path for path in files
            if path.resolve() not in excluded
            and not any(token in path.stem.lower() for token in banned_stems)
        ]
        selections: list[tuple[str, Path, float]] = []
        seen: set[Path] = set()
        # Run-local candidate assets are already controlled experimental inputs.
        # Always expose them before searching the global pool so a generic pool
        # filename cannot outrank the assets prepared for this exact sketch.
        if self.state.sketch:
            for path in files:
                if path.parent.resolve() == self.state.sketch.parent.resolve():
                    seen.add(path)
                    selections.append(("run-local candidate", path, 100.0))
        for query in queries:
            qtokens = _tokens(query)
            ranked = []
            for path in files:
                ptokens = _tokens(path.stem + " " + str(path.parent.name))
                overlap = len(qtokens & ptokens)
                phrase = 2.5 if query.lower().replace(" ", "_") in path.stem.lower() else 0
                prefix = sum(
                    1 for q in qtokens for p in ptokens
                    if min(len(q), len(p)) >= 5 and q[:5] == p[:5]
                )
                score = overlap * 2 + prefix * 1.5 + phrase
                lower_stem = path.stem.lower()
                if "no text" in query.lower() and any(token in lower_stem for token in ("manuscript", "paragraph", "text_lines")):
                    score -= 8
                if score > 0:
                    ranked.append((score, path))
            for score, path in sorted(ranked, key=lambda item: (-item[0], len(str(item[1]))))[:limit]:
                if path in seen:
                    continue
                seen.add(path)
                selections.append((query, path, score))
        asset_dir = self.run_dir / "assets"
        asset_dir.mkdir(exist_ok=True)
        records = []
        for index, (query, source, score) in enumerate(selections, start=1):
            asset_id = f"asset_{index:02d}_{_safe_name(source.stem)[:42]}"
            destination = asset_dir / f"{asset_id}{source.suffix.lower()}"
            shutil.copy2(source, destination)
            self.state.selected_assets[asset_id] = destination
            try:
                with Image.open(source) as image:
                    size = list(image.size)
            except OSError:
                size = [0, 0]
            records.append({
                "asset_id": asset_id, "query": query, "source": str(source),
                "scene_src": f"assets/{destination.name}", "score": score, "size": size,
            })
        (self.run_dir / "asset_candidates.json").write_text(
            json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        sheet = self._contact_sheet(records)
        if sheet:
            self.last_extra_images = [("SEARCHED ASSET CANDIDATES", sheet)]
        return {"ok": True, "candidate_count": len(records), "candidates": records, "contact_sheet": str(sheet) if sheet else None}

    def _contact_sheet(self, records: list[dict[str, Any]]) -> Path | None:
        if not records:
            return None
        tile_w, tile_h, columns = 240, 190, 4
        rows = (len(records) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * tile_w, rows * tile_h), "white")
        draw = ImageDraw.Draw(sheet)
        for index, record in enumerate(records):
            path = self.run_dir / record["scene_src"]
            try:
                image = Image.open(path).convert("RGBA")
            except OSError:
                continue
            image.thumbnail((210, 135), Image.Resampling.LANCZOS)
            x = (index % columns) * tile_w + (tile_w - image.width) // 2
            y = (index // columns) * tile_h + 5
            background = Image.new("RGBA", image.size, "white")
            background.alpha_composite(image)
            sheet.paste(background.convert("RGB"), (x, y))
            draw.text(((index % columns) * tile_w + 8, (index // columns) * tile_h + 146), record["asset_id"][:32], fill="#173B67")
            draw.text(((index % columns) * tile_w + 8, (index // columns) * tile_h + 164), record["query"][:34], fill="#4B6177")
        output = self.run_dir / "asset_contact_sheet.png"
        sheet.save(output)
        return output

    def _generate_icon(self, args: dict[str, Any]) -> dict[str, Any]:
        from scientific_fig_agent.automation.sol_figure_agent_v6 import source_bbox_in_pixels
        asset_id = _safe_name(str(args.get("asset_id") or f"generated_{len(self.state.selected_assets)+1}"))
        concept = str(args.get("concept") or "scientific object")
        destination = self.run_dir / "assets" / f"{asset_id}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        references: list[Path] = []
        bbox = args.get("reference_crop_bbox")
        if isinstance(bbox, str):
            try:
                decoded = json.loads(bbox)
            except (TypeError, ValueError):
                decoded = None
            bbox = decoded if isinstance(decoded, list) else bbox
        if self.state.sketch:
            with Image.open(self.state.sketch).convert("RGBA") as image:
                pixel_bbox = source_bbox_in_pixels(bbox, image.size)
                if pixel_bbox is not None:
                    x, y, w, h = [int(round(float(value))) for value in pixel_bbox]
                    left, top = max(0, x), max(0, y)
                    right, bottom = min(image.width, x + w), min(image.height, y + h)
                    if right > left and bottom > top:
                        crop = image.crop((left, top, right, bottom))
                        crop_path = self.run_dir / "assets" / f"{asset_id}_reference.png"
                        crop.save(crop_path)
                        references.append(crop_path)
        prompt = (
            f"Create one publication-quality academic scientific icon representing {concept}. "
            "Transparent or pure white background, centered object, crisp restrained navy/teal/amber/coral palette, "
            "recognizable at small size. No words, letters, numbers, labels, arrows, frames, panels, charts, legends or captions."
        )
        self.image_client.generate_image(prompt, destination, size="1024x1024", reference_paths=references or None,
            **({"background": "transparent"} if os.environ.get("SCIFIG_REQUEST_RETRY") == "bounded_replay_v2" else {}))
        self._clean_icon_background(destination)
        self.state.selected_assets[asset_id] = destination
        self.last_extra_images = [(f"GENERATED ICON {asset_id}", destination)]
        return {"ok": True, "asset_id": asset_id, "scene_src": f"assets/{destination.name}", "generation": self.image_client.last_image_generation}

    @staticmethod
    def _clean_icon_background(path: Path) -> None:
        """Remove fake checkerboard or white backgrounds connected to edges."""
        with Image.open(path).convert("RGBA") as source:
            image = source.copy()
        width, height = image.size
        pixels = image.load()

        def background_like(x: int, y: int) -> bool:
            r, g, b, _ = pixels[x, y]
            return min(r, g, b) >= 230 and max(r, g, b) - min(r, g, b) <= 22

        edge = [(x, 0) for x in range(width)] + [(x, height - 1) for x in range(width)]
        edge += [(0, y) for y in range(height)] + [(width - 1, y) for y in range(height)]
        if sum(background_like(x, y) for x, y in edge) / max(1, len(edge)) < 0.6:
            return
        pending = [(x, y) for x, y in edge if background_like(x, y)]
        visited = set(pending)
        while pending:
            x, y = pending.pop()
            r, g, b, _ = pixels[x, y]
            pixels[x, y] = (r, g, b, 0)
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if (
                    0 <= nx < width and 0 <= ny < height and (nx, ny) not in visited
                    and background_like(nx, ny)
                ):
                    visited.add((nx, ny)); pending.append((nx, ny))
        bbox = image.getbbox()
        if bbox:
            crop = image.crop(bbox)
            pad = max(8, round(max(crop.size) * 0.06))
            image = ImageOps.expand(crop, border=pad, fill=(255, 255, 255, 0))
        image.save(path)

    @staticmethod
    def _native_text_present(item: dict[str, Any]) -> bool:
        """Match the renderer's runs/lines/text precedence, without inventing wording."""
        if item.get("type") != "text":
            return False
        runs = item.get("runs")
        if isinstance(runs, list) and runs:
            return all(isinstance(run, dict) for run in runs) and any(str(run.get("text") or "").strip() for run in runs)
        lines = item.get("lines")
        if isinstance(lines, list):
            return any(str(line).strip() for line in lines)
        return bool(str(item.get("text") or "").strip())

    def _validate_scene(self, scene: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        if not self.state.contract:
            errors.append("figure contract must be saved before scene")
        canvas = scene.get("canvas") or {}
        if not canvas.get("width") or not canvas.get("height"):
            errors.append("scene canvas width/height are required")
        regions = [item for item in scene.get("regions", []) if isinstance(item, dict)]
        components = [item for item in scene.get("components", []) if isinstance(item, dict)]
        elements = [item for item in scene.get("elements", []) if isinstance(item, dict)]
        contract_region_ids = {
            str(item.get("id")) for item in (self.state.contract or {}).get("regions", [])
            if isinstance(item, dict)
        }
        contract_component_ids = {
            str(item.get("id")) for item in (self.state.contract or {}).get("components", [])
            if isinstance(item, dict)
        }
        region_ids = {str(item.get("id")) for item in regions}
        component_ids = {str(item.get("id")) for item in components}
        if region_ids != contract_region_ids:
            errors.append("scene top-level region IDs must exactly match contract; "
                          f"missing={sorted(contract_region_ids - region_ids)!r}; extra={sorted(region_ids - contract_region_ids)!r}; "
                          "inspect_scene_draft section=regions and repair explicit metadata_updates.regions")
        if component_ids != contract_component_ids:
            errors.append("scene second-level component IDs must exactly match contract; "
                          f"missing={sorted(contract_component_ids - component_ids)!r}; extra={sorted(component_ids - contract_component_ids)!r}; "
                          "inspect_scene_draft section=components and repair explicit metadata_updates.components "
                          "together with any affected element component_id fields")
        seen: set[str] = set()
        allowed = {"rect", "ellipse", "text", "image", "connector", "tokenRow", "polygon"}
        for item in elements:
            item_id = str(item.get("id") or "")
            if not item_id or item_id in seen:
                errors.append(f"missing or duplicate element id: {item_id}")
            seen.add(item_id)
            if item.get("type") not in allowed:
                errors.append(f"unsupported type for {item_id}: {item.get('type')}")
            if item.get("type") in {"rect", "ellipse", "text", "image"}:
                values = [item.get(key) for key in ("x", "y", "w", "h")]
                try:
                    numeric = [float(value) for value in values]
                except (TypeError, ValueError):
                    numeric = []
                if len(numeric) != 4 or not all(math.isfinite(value) for value in numeric):
                    errors.append(f"{item_id} requires finite x/y/w/h")
                elif numeric[2] <= 0 or numeric[3] <= 0:
                    errors.append(f"{item_id} requires positive w/h")
            if item.get("type") == "connector":
                points = item.get("points")
                if not isinstance(points, list) or len(points) < 2:
                    errors.append(f"{item_id} connector requires at least two points")
            if item.get("type") != "connector":
                if str(item.get("region_id") or "") not in region_ids:
                    errors.append(f"{item_id} missing valid region_id")
                if str(item.get("component_id") or "") not in component_ids:
                    errors.append(f"{item_id} missing valid component_id")
                component = next(
                    (value for value in components if str(value.get("id")) == str(item.get("component_id"))), None
                )
                if component and str(component.get("region_id")) != str(item.get("region_id")):
                    errors.append(f"{item_id} region_id disagrees with its component")
            if item.get("type") == "image":
                src = str(item.get("src") or "")
                if not (self.run_dir / src).is_file():
                    errors.append(f"image source does not exist for {item_id}: {src}")
                # An explicit role describes the element itself. IDs/concepts
                # can also name its containing area (e.g. title_robot_img),
                # which does not make a graphic into rasterized title text.
                descriptor = str(item.get("role") or "").strip().lower()
                if not descriptor:
                    descriptor = " ".join(str(item.get(key) or "") for key in ("id", "semantic_concept")).lower()
                # Preserve legacy role inference and whole-word matching:
                # "manual labeling", "context" and "texture" are not text.
                if re.search(r"(?<![a-z])(title|label|caption|text|legend|axis)(?![a-z])", descriptor):
                    errors.append(f"textual role cannot be raster image: {item_id}")
        contract = self.state.contract or {}
        title_components = {
            str(item.get("id")) for item in contract.get("components", [])
            if isinstance(item, dict) and re.search(r"(?<![a-z])title(?![a-z])",
                " ".join(str(item.get(key) or "") for key in ("id", "type", "role")).lower())
        }
        unbound_title_anchor = False
        for anchor in contract.get("protected_anchors", []):
            if not isinstance(anchor, dict) or str(anchor.get("type") or "").lower() not in {"global_title", "title"}:
                continue
            targets = anchor.get("component_ids") or ([anchor["component_id"]] if anchor.get("component_id") else [])
            if isinstance(targets, list) and targets:
                title_components.update(str(value) for value in targets)
            else:
                unbound_title_anchor = True
        # The required heading belongs to a contract component. Element IDs
        # are opaque: e_init_head is just as valid as e_init_title. A title-like
        # name elsewhere cannot stand in for missing native text in that component.
        missing_title_components = sorted(component_id for component_id in title_components
            if not any(str(item.get("component_id") or "") == component_id
                       and self._native_text_present(item) for item in elements))
        global_title_components = {
            str(item.get("id")) for item in contract.get("components", [])
            if isinstance(item, dict) and re.search(r"(?<![a-z])global[ _-]+title(?![a-z])",
                " ".join(str(item.get(key) or "") for key in ("id", "type", "role")).lower())
        }
        declared_title_components = {
            str(item.get("id")) for item in contract.get("components", [])
            if isinstance(item, dict) and any(str(item.get(key) or "").lower() == "title"
                                             for key in ("type", "role"))
        }
        missing_unbound_title = unbound_title_anchor and not any(
            self._native_text_present(item)
            and str(item.get("component_id") or "") in contract_component_ids
            and (str(item.get("component_id") or "") in global_title_components
                 or str(item.get("role") or "").lower() == "global_title"
                 or str(item.get("layout_role") or "").lower() == "global_title"
                 or (str(item.get("component_id") or "") in declared_title_components
                     and str(item.get("role") or "").lower() == "title"))
            for item in elements)
        if missing_title_components or missing_unbound_title:
            errors.append("native title text element is required")
            if missing_title_components:
                errors.append(f"required title components lack nonempty native text: {missing_title_components!r}; "
                              "bind an existing native heading to its declared component; element IDs need no title keyword")
        # A V10 visual-slot ledger is more specific than the coarse component
        # label. A hybrid panel may consist entirely of editable graphs/tables.
        # Only explicitly all-native slot sets remove that coarse obligation;
        # legacy/unspecified or raster-backed components still require images.
        all_native_components = {
            str(component.get("id")) for component in components
            if component.get("render_strategy") == "hybrid"
            and (slots := [slot for slot in contract.get("visual_slots", [])
                           if isinstance(slot, dict) and slot.get("component_id") == component.get("id")])
            and all(slot.get("strategy") == "native_vector" for slot in slots)
        }
        image_components = {
            str(item.get("id")) for item in components
            if item.get("render_strategy") in {"image2_icon", "uploaded_photo", "hybrid"}
        } - all_native_components
        present_image_components = {
            str(item.get("component_id")) for item in elements if item.get("type") == "image"
        }
        for component_id in sorted(image_components - present_image_components):
            errors.append(f"component {component_id} requires a local image asset under its render_strategy")
        return errors

    @staticmethod
    def _bbox_of(item: dict[str, Any]) -> tuple[float, float, float, float] | None:
        item_type = str(item.get("type") or "")
        if item_type == "tokenRow":
            try:
                x = float(item.get("x")); y = float(item.get("y"))
                count = int(item.get("count")); size = float(item.get("size"))
                gap = float(item.get("gap") or 0)
            except (TypeError, ValueError):
                return None
            if count <= 0 or size <= 0 or gap < 0:
                return None
            return x, y, count * size + max(0, count - 1) * gap, size
        if item_type == "polygon":
            points = item.get("points")
            if not isinstance(points, list) or len(points) < 3:
                return None
            try:
                xs = [float(point[0]) for point in points]
                ys = [float(point[1]) for point in points]
            except (TypeError, ValueError, IndexError):
                return None
            x = min(xs); y = min(ys); w = max(xs) - x; h = max(ys) - y
            return (x, y, w, h) if w > 0 and h > 0 else None
        try:
            x, y, w, h = [float(item.get(key)) for key in ("x", "y", "w", "h")]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0:
            return None
        return x, y, w, h

    @staticmethod
    def _intersection_area(
        first: tuple[float, float, float, float], second: tuple[float, float, float, float]
    ) -> float:
        ax, ay, aw, ah = first; bx, by, bw, bh = second
        return max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0.0, min(ay + ah, by + bh) - max(ay, by))

    def _composition_diagnostics(self) -> list[dict[str, Any]]:
        scene = self.state.scene or {}
        contract = self.state.contract or {}
        components = {
            str(item.get("id")): item for item in scene.get("components", []) if isinstance(item, dict)
        }
        contract_components = {
            str(item.get("id")): item for item in contract.get("components", []) if isinstance(item, dict)
        }
        elements = [item for item in scene.get("elements", []) if isinstance(item, dict)]
        issues: list[dict[str, Any]] = []
        exempt_roles = {
            "canvas_background", "global_title", "lane_frame", "region_frame", "cross_region_connector",
        }

        for item in elements:
            if item.get("type") == "text":
                # Match the renderer's nullish default (fontSize ?? 20).
                # An explicit zero is not missing, and invalid/nonfinite values
                # must remain a typed validation error rather than pass as NaN.
                raw_size = item.get("fontSize")
                try:
                    size = float(20 if raw_size is None else raw_size)
                except (TypeError, ValueError, OverflowError):
                    size = math.nan
                if not math.isfinite(size):
                    issues.append({
                        "severity": "error", "code": "text_font_size_invalid",
                        "id": item.get("id"), "font_size": None,
                    })
                elif size < 9:
                    issues.append({
                        "severity": "error", "code": "text_below_absolute_minimum",
                        "id": item.get("id"), "font_size": size,
                    })
                elif size < 11 and str(item.get("text_role") or "body") not in {"annotation", "axis_tick"}:
                    issues.append({
                        "severity": "warning", "code": "text_below_body_minimum",
                        "id": item.get("id"), "font_size": size,
                    })
            if item.get("type") not in {"rect", "ellipse", "text", "image"}:
                continue
            bbox = self._bbox_of(item)
            component_id = str(item.get("component_id") or "")
            component = components.get(component_id)
            if not bbox or not component or str(item.get("layout_role") or "") in exempt_roles:
                continue
            component_box_raw = component.get("bbox")
            if not isinstance(component_box_raw, list) or len(component_box_raw) != 4:
                continue
            component_box = tuple(float(value) for value in component_box_raw)
            outside = bbox[2] * bbox[3] - self._intersection_area(bbox, component_box)
            component_type = str((contract_components.get(component_id) or component).get("type") or "").lower()
            if outside > max(12.0, bbox[2] * bbox[3] * 0.08) and not any(
                token in component_type for token in ("frame", "lane-system", "global-title")
            ):
                issues.append({
                    "severity": "error", "code": "element_escapes_component",
                    "id": item.get("id"), "component_id": component_id,
                })

        text_items = [item for item in elements if item.get("type") == "text" and self._bbox_of(item)]
        for index, first in enumerate(text_items):
            if first.get("allow_overlap") is True:
                continue
            box_a = self._bbox_of(first)
            assert box_a is not None
            for second in text_items[index + 1:]:
                if second.get("allow_overlap") is True:
                    continue
                if str(first.get("component_id")) != str(second.get("component_id")):
                    continue
                box_b = self._bbox_of(second)
                assert box_b is not None
                overlap = self._intersection_area(box_a, box_b)
                if overlap > min(box_a[2] * box_a[3], box_b[2] * box_b[3]) * 0.12:
                    issues.append({
                        "severity": "error", "code": "text_text_overlap",
                        "ids": [first.get("id"), second.get("id")],
                        "component_id": first.get("component_id"),
                    })

        layout = contract.get("layout_system") or {}
        component_boxes = {
            key: tuple(float(value) for value in item.get("bbox", []))
            for key, item in components.items() if isinstance(item.get("bbox"), list) and len(item.get("bbox")) == 4
        }
        density_targets: dict[str, tuple[float, float]] = {}
        raw_density = layout.get("component_density_targets") or {}
        if isinstance(raw_density, dict):
            density_items = [{"component_id": key, "target": value} for key, value in raw_density.items()]
        else:
            density_items = [value for value in raw_density if isinstance(value, dict)]
        for target in density_items:
            component_id = str(target.get("component_id") or "")
            value = target.get("target", target)
            if isinstance(value, (list, tuple)) and len(value) == 2:
                low, high = value
            elif isinstance(value, dict):
                low, high = value.get("min"), value.get("max")
            else:
                continue
            try:
                density_targets[component_id] = (float(low), float(high))
            except (TypeError, ValueError):
                continue
        for component_id, (low, high) in density_targets.items():
            box = component_boxes.get(component_id)
            if not box or not 0 <= low < high <= 1:
                continue
            x, y, w, h = box
            atoms = []
            for item in elements:
                if str(item.get("component_id")) != component_id or item.get("type") == "connector":
                    continue
                if str(item.get("layout_role") or "") in exempt_roles:
                    continue
                atom = self._bbox_of(item)
                if atom and atom[2] * atom[3] < w * h * 0.88:
                    atoms.append(atom)
            samples = 24
            occupied = 0
            for row in range(samples):
                py = y + (row + 0.5) * h / samples
                for column in range(samples):
                    px = x + (column + 0.5) * w / samples
                    if any(ax <= px <= ax + aw and ay <= py <= ay + ah for ax, ay, aw, ah in atoms):
                        occupied += 1
            ratio = occupied / (samples * samples)
            if ratio < low or ratio > high:
                issues.append({
                    "severity": "error", "code": "component_density_out_of_target",
                    "component_id": component_id, "density": round(ratio, 3),
                    "target": [low, high], "direction": "sparse" if ratio < low else "crowded",
                })
        for group in layout.get("alignment_groups", []):
            if not isinstance(group, dict):
                continue
            ids = [str(value) for value in group.get("component_ids", []) if str(value) in component_boxes]
            if len(ids) < 2:
                continue
            axis = str(group.get("axis") or "top")
            tolerance = float(group.get("tolerance") or 8)
            def coordinate(box: tuple[float, float, float, float]) -> float:
                x, y, w, h = box
                return {
                    "left": x, "center_x": x + w / 2, "right": x + w,
                    "top": y, "center_y": y + h / 2, "bottom": y + h,
                    "width": w, "height": h,
                }.get(axis, y)
            values = [coordinate(component_boxes[item_id]) for item_id in ids]
            if max(values) - min(values) > tolerance:
                issues.append({
                    "severity": "error", "code": "alignment_group_violation",
                    "group_id": group.get("id"), "axis": axis, "spread": round(max(values) - min(values), 2),
                    "tolerance": tolerance,
                })
        for group in layout.get("scale_groups", []):
            if not isinstance(group, dict):
                continue
            ids = [str(value) for value in group.get("component_ids", []) if str(value) in component_boxes]
            if len(ids) < 2:
                continue
            metric = str(group.get("metric") or "area")
            limit = float(group.get("ratio_limit") or 1.35)
            values = []
            for item_id in ids:
                _, _, w, h = component_boxes[item_id]
                if metric == "dominant_visual_area":
                    candidates = []
                    for atom in elements:
                        if str(atom.get("component_id")) != item_id or atom.get("type") in {"text", "connector"}:
                            continue
                        atom_box = self._bbox_of(atom)
                        if atom_box and str(atom.get("layout_role") or "") not in exempt_roles:
                            candidates.append(atom_box[2] * atom_box[3])
                    values.append(max(candidates, default=0.0))
                else:
                    values.append({"width": w, "height": h, "area": w * h}.get(metric, w * h))
            ratio = max(values) / max(1.0, min(values))
            if ratio > limit:
                issues.append({
                    "severity": "error", "code": "scale_group_violation",
                    "group_id": group.get("id"), "metric": metric, "ratio": round(ratio, 3), "limit": limit,
                })
        return issues

    @staticmethod
    def _normalize_scene(scene: dict[str, Any]) -> dict[str, Any]:
        """Map common drawing vocabulary onto the strict renderer contract.

        Strong models often correctly use SVG/PPT-style ``width``/``height``,
        text ``bbox``, or ellipse ``cx``/``rx``. Those are representation
        aliases, not semantic errors. Normalize them once at the tool boundary
        and then validate the canonical x/y/w/h SceneSpec.
        """
        normalized = json.loads(json.dumps(scene))
        canvas = normalized.get("canvas") or {}
        canvas_w = float(canvas.get("width") or 1600)
        canvas_h = float(canvas.get("height") or 900)
        for item in normalized.get("elements", []):
            if not isinstance(item, dict):
                continue
            bbox = item.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                item.setdefault("x", bbox[0]); item.setdefault("y", bbox[1])
                item.setdefault("w", bbox[2]); item.setdefault("h", bbox[3])
            if "width" in item:
                item.setdefault("w", item["width"])
            if "height" in item:
                item.setdefault("h", item["height"])
            if item.get("type") == "ellipse" and all(key in item for key in ("cx", "cy", "rx", "ry")):
                item.setdefault("x", float(item["cx"]) - float(item["rx"]))
                item.setdefault("y", float(item["cy"]) - float(item["ry"]))
                item.setdefault("w", float(item["rx"]) * 2)
                item.setdefault("h", float(item["ry"]) * 2)
            if item.get("type") == "text":
                size = float(item.get("fontSize") or 18)
                lines = item.get("lines") if isinstance(item.get("lines"), list) else str(item.get("text") or "").split("\n")
                line_height = float(item.get("lineHeight") or size * 1.18)
                if "w" not in item:
                    estimated = max((len(str(line)) for line in lines), default=1) * size * 0.58 + 8
                    item["w"] = min(max(20.0, estimated), max(20.0, canvas_w - 16))
                if "h" not in item:
                    item["h"] = max(line_height, len(lines) * line_height + 2)
                if "fontWeight" in item and "bold" not in item:
                    try:
                        item["bold"] = float(item["fontWeight"]) >= 600
                    except (TypeError, ValueError):
                        item["bold"] = str(item["fontWeight"]).lower() in {"bold", "semibold"}
                align = str(item.get("align") or "middle").lower()
                item["align"] = {"center": "middle", "start": "left", "end": "right"}.get(align, align)
                # In SVG-like authoring x often denotes the text anchor. The
                # renderer expects x to be the left edge of a text box.
                anchor = str(item.get("textAnchor") or "").lower()
                if anchor in {"middle", "center"}:
                    item["x"] = float(item.get("x") or 0) - float(item["w"]) / 2
                    item["align"] = "middle"
                    item.pop("textAnchor", None)
                elif anchor in {"end", "right"}:
                    item["x"] = float(item.get("x") or 0) - float(item["w"])
                    item["align"] = "right"
                    item.pop("textAnchor", None)
            if item.get("type") == "connector" and not item.get("points"):
                route = item.get("path") or item.get("waypoints")
                if isinstance(route, list):
                    item["points"] = route
            if item.get("type") == "tokenRow":
                if "tokenSize" in item:
                    item.setdefault("size", item["tokenSize"])
                if "tokenShape" in item:
                    item.setdefault("shape", item["tokenShape"])
                item.setdefault("size", item.get("h") or 10)
                shape = str(item.get("shape") or "rect").lower()
                item["shape"] = "circle" if shape in {"circle", "ellipse", "round"} else "rect"
        metadata = normalized.setdefault("metadata", {})
        metadata["top_level_regions"] = len(normalized.get("regions", []))
        return normalized

    def _invalidate_render_state(self) -> None:
        self._restored_export_binding = None
        self.state.preview = None
        self.state.diagnostics = None
        self.state.diagnostics_revision = None
        self.state.acceptance = None
        self.state.exported = False

    def _write_scene(self, args: dict[str, Any]) -> dict[str, Any]:
        scene = args.get("scene")
        if not isinstance(scene, dict):
            return {"ok": False, "error": "scene must be an object"}
        if self.state.critic_reports and self.state.scene is not None:
            return {"ok": False, "error": "after visual critic review use patch_scene; global scene replacement is frozen"}
        scene = json.loads(json.dumps(scene))
        contract_components = {
            str(item.get("id")): item
            for item in (self.state.contract or {}).get("components", []) if isinstance(item, dict)
        }
        for component in scene.get("components", []):
            if not isinstance(component, dict):
                continue
            source = contract_components.get(str(component.get("id")))
            if source:
                component.setdefault("render_strategy", source.get("render_strategy"))
        scene = self._normalize_scene(scene)
        errors = self._validate_scene(scene)
        if errors:
            return {"ok": False, "errors": errors[:40]}
        self.state.scene = scene
        self.state.revision += 1
        self._invalidate_render_state()
        (self.run_dir / "scene.json").write_text(
            json.dumps(scene, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return {"ok": True, "revision": self.state.revision, "elements": len(scene.get("elements", []))}

    def _render_scene(self, _: dict[str, Any]) -> dict[str, Any]:
        if not self.state.scene:
            return {"ok": False, "error": "no scene"}
        svg = self.run_dir / "final.svg"
        self.state.preview = None
        self.last_extra_images = []
        subprocess.run(["node", str(RENDERER), str(self.run_dir / "scene.json"), str(svg)], check=True, timeout=120)
        preview = self.run_dir / "final.png"
        # Never let a previous revision survive as the current critic input.
        self.state.preview = None
        self.last_extra_images = []
        raster = render_svg(svg, preview)
        self.state.preview = preview
        candidate = self.run_dir / "candidates" / f"revision_{self.state.revision:03d}"
        candidate.mkdir(parents=True, exist_ok=True)
        reviewed = (candidate / "source_critic.json").is_file() or (candidate / "visual_critic.json").is_file()
        if reviewed:
            for name in ("scene.json", "final.svg", "final.png", "figure_contract.json"):
                if (candidate/name).read_bytes() != (self.run_dir/name).read_bytes():
                    raise CandidateArtifactError("Cannot overwrite a reviewed candidate revision: " + name)
            critic_path = candidate / "source_critic.json"
            if not critic_path.is_file(): critic_path = candidate / "visual_critic.json"
            validate_candidate_assets(self.run_dir, candidate, critic=json.loads(critic_path.read_bytes()), allow_legacy=True)
        else:
            shutil.copy2(self.run_dir / "scene.json", candidate / "scene.json")
            contract_path = self.run_dir / "figure_contract.json"
            if contract_path.is_file():
                shutil.copy2(contract_path, candidate / "figure_contract.json")
            shutil.copy2(svg, candidate / "final.svg")
            shutil.copy2(preview, candidate / "final.png")
            shutil.copy2(preview.with_suffix(".raster.json"), candidate / "final.raster.json")
            snapshot_candidate_assets(self.run_dir, candidate)
        self.last_extra_images = []
        if self.state.sketch:
            self.last_extra_images.append(("AUTHORITATIVE SKETCH", self.state.sketch))
        self.last_extra_images.append((f"CURRENT RENDER REVISION {self.state.revision}", preview))
        overlay = self._layout_overlay()
        if overlay:
            self.last_extra_images.append(("COMPONENT BBOX AND CONNECTOR-CORRIDOR OVERLAY", overlay))
        return {"ok": True, "svg": str(svg), "preview": str(preview), "revision": self.state.revision,
                "rasterizer": raster["engine"], "svg_sha256": raster["svg_sha256"]}

    def _run_diagnostics(self, _: dict[str, Any]) -> dict[str, Any]:
        if not self.state.scene:
            return {"ok": False, "error": "no scene"}
        output = self.run_dir / "diagnostics.json"
        subprocess.run(["node", str(DIAGNOSTICS), str(self.run_dir / "scene.json"), str(output)], check=True, timeout=60)
        report = json.loads(output.read_text(encoding="utf-8"))
        composition_issues = self._composition_diagnostics()
        report["issues"] = list(report.get("issues") or []) + composition_issues
        report["summary"]["warning_count"] = sum(
            1 for item in report["issues"] if item.get("severity") == "warning"
        )
        report["summary"]["error_count"] = sum(
            1 for item in report["issues"] if item.get("severity") == "error"
        )
        report["summary"]["composition_issue_count"] = len(composition_issues)
        report["passed"] = report["summary"]["error_count"] == 0
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.state.diagnostics = report
        self.state.diagnostics_revision = self.state.revision
        candidate = self.run_dir / "candidates" / f"revision_{self.state.revision:03d}"
        candidate.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output, candidate / "diagnostics.json")
        return {"ok": True, **report}

    def _new_review_session(self, system: str) -> SolSession:
        session = SolSession(model=self.model, base_url=self.base_url, ledger=self.ledger, system=system)
        session.execution_guard = getattr(self, "review_execution_guard", None)
        return session

    def _request_visual_critic(self, _: dict[str, Any]) -> dict[str, Any]:
        if not self.state.preview or not self.state.contract:
            return {"ok": False, "error": "render and contract are required"}
        critic = self._new_review_session(CRITIC_SYSTEM)
        region_catalog = [
            {key: item.get(key) for key in ("id", "label", "role", "bbox")}
            for item in self.state.contract.get("regions", [])
        ]
        text = (
            "PROMPT:\n" + self.state.prompt + "\nREGIONS:\n" + json.dumps(region_catalog, ensure_ascii=False)
            + "\nEXECUTABLE LAYOUT SYSTEM:\n" + json.dumps(self.state.contract.get("layout_system") or {}, ensure_ascii=False)
            + "\nDETERMINISTIC DIAGNOSTICS:\n" + json.dumps(self.state.diagnostics or {}, ensure_ascii=False)
        )
        images = []
        if self.state.sketch:
            images.append(("AUTHORITATIVE SKETCH", self.state.sketch))
        images.append(("CURRENT RASTERIZED RENDER", self.state.preview))
        montage = self._region_montage()
        if montage:
            images.append(("REGION-BY-REGION SKETCH VERSUS RENDER", montage))
        overlay = self._layout_overlay()
        if overlay:
            images.append(("COMPONENT BBOX AND CONNECTOR-CORRIDOR OVERLAY", overlay))
        report = critic.ask(text, images, stage=f"sol_agent.visual_critic_r{self.state.revision}")
        report["_revision"] = self.state.revision
        self.state.critic_reports.append(report)
        path = self.run_dir / f"visual_critic_r{self.state.revision}.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        candidate = self.run_dir / "candidates" / f"revision_{self.state.revision:03d}"
        candidate.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, candidate / "visual_critic.json")
        score = float(report.get("score") or 0)
        # Visual scores from a stochastic critic are not precise enough to
        # justify undoing a real layout improvement over a one-point wobble.
        # Preserve the durable best snapshot, but keep the current candidate
        # available for local repair unless it is materially worse.
        rollback_margin = 3.0
        if report.get("accepted") is True or score >= self.state.best_score:
            self.state.best_score = score
            self.state.best_revision = self.state.revision
            (self.run_dir / "best_candidate.json").write_text(
                json.dumps({"revision": self.state.revision, "score": score, "accepted": report.get("accepted")}, indent=2) + "\n",
                encoding="utf-8",
            )
        elif self.state.best_revision is not None and score < self.state.best_score - rollback_margin:
            rollback = self._restore_best_candidate()
            report["candidate_rollback"] = rollback
        else:
            report["candidate_retained_for_repair"] = {
                "reason": "critic score is within hysteresis margin of durable best",
                "current_score": score,
                "best_score": self.state.best_score,
                "rollback_margin": rollback_margin,
            }
        self.last_extra_images = images
        return {"ok": True, "report": report}

    def _layout_overlay(self) -> Path | None:
        if not self.state.preview or not self.state.contract:
            return None
        with Image.open(self.state.preview).convert("RGBA") as raw:
            image = raw.copy()
        draw = ImageDraw.Draw(image, "RGBA")
        colors = ["#087F83", "#F29F3D", "#7A5AA6", "#EF6A5B", "#2764AE", "#4B8B3B"]
        for index, component in enumerate(self.state.contract.get("components", [])):
            if not isinstance(component, dict):
                continue
            bbox = component.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x, y, w, h = [int(round(float(value))) for value in bbox]
            color = colors[index % len(colors)]
            draw.rectangle((x, y, x + w, y + h), outline=color + "CC", width=2)
            draw.rectangle((x + 2, y + 2, x + min(w - 2, 150), y + 18), fill="#FFFFFFD9")
            draw.text((x + 5, y + 4), str(component.get("id"))[:24], fill=color + "FF")
        for corridor in (self.state.contract.get("layout_system") or {}).get("connector_corridors", []):
            bbox = (corridor or {}).get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x, y, w, h = [int(round(float(value))) for value in bbox]
            for offset in range(0, max(w, h), 10):
                if offset < w:
                    draw.line((x + offset, y, min(x + offset + 5, x + w), y), fill="#D94335CC", width=2)
                    draw.line((x + offset, y + h, min(x + offset + 5, x + w), y + h), fill="#D94335CC", width=2)
                if offset < h:
                    draw.line((x, y + offset, x, min(y + offset + 5, y + h)), fill="#D94335CC", width=2)
                    draw.line((x + w, y + offset, x + w, min(y + offset + 5, y + h)), fill="#D94335CC", width=2)
        output = self.run_dir / f"layout_overlay_r{self.state.revision}.png"
        image.convert("RGB").save(output)
        return output

    def _restore_best_candidate(self) -> dict[str, Any]:
        source_revision = int(self.state.best_revision or 0)
        source = self.run_dir / "candidates" / f"revision_{source_revision:03d}"
        try:
            best_report = json.loads((source / "visual_critic.json").read_text(encoding="utf-8"))
            replacements, manifest = candidate_restore_payload(self.run_dir, source, critic=best_report)
            # Build the complete new state without changing the active object.
            # Its on-disk representation participates in the same durable transaction.
            new_state = copy.deepcopy(self.state)
            new_state.revision += 1
            new_state.scene = json.loads(replacements[self.run_dir.resolve() / "scene.json"])
            new_state.contract = json.loads(replacements[self.run_dir.resolve() / "figure_contract.json"])
            new_state.diagnostics = json.loads(replacements[self.run_dir.resolve() / "diagnostics.json"])
            new_state.diagnostics_revision = new_state.revision
            new_state.acceptance = None; new_state.exported = False
            new_state.preview = self.run_dir / "final.png"
            alias = self.run_dir / "candidates" / f"revision_{new_state.revision:03d}"
            if alias.exists() and any(alias.iterdir()):
                raise CandidateArtifactError("Restore alias revision already contains artifacts")
            original_manifest_sha = hashlib.sha256((source / "candidate_artifacts.json").read_bytes()).hexdigest()
            alias_manifest = copy.deepcopy(manifest)
            alias_manifest.update(revision=new_state.revision, origin="restored_candidate_alias",
                restored_from={"revision":source_revision,"manifest_sha256":original_manifest_sha})
            alias_manifest_bytes = json_bytes(alias_manifest)
            best_report["_revision"] = new_state.revision
            best_report["restored_from_revision"] = source_revision
            best_report["restored_original_critic"] = {"path":str(source / "visual_critic.json"),
                "sha256":hashlib.sha256((source / "visual_critic.json").read_bytes()).hexdigest()}
            best_report["restored_candidate_artifacts_sha256"] = digest(alias_manifest_bytes)
            new_state.critic_reports.append(best_report)
            for name in (*manifest["files"], "diagnostics.json"):
                replacements[alias / name] = replacements[self.run_dir.resolve() / name]
            for row in manifest["assets"]:
                replacements[alias / row["snapshot_path"]] = (source / row["snapshot_path"]).read_bytes()
            replacements[alias / "candidate_artifacts.json"] = alias_manifest_bytes
            replacements[alias / "visual_critic.json"] = json_bytes(best_report)
            if (source / "source_critic.json").is_file():
                replacements[alias / "source_critic.json"] = json_bytes(best_report)
            replacements[self.run_dir / "agent_state.json"] = (json.dumps(new_state.as_record(), indent=2, ensure_ascii=False) + "\n").encode()
            transaction = restore_candidate_assets(self.run_dir, replacements)
            # All files and agent_state are committed before publishing memory.
            self.state.__dict__.update(new_state.__dict__)
            self.last_extra_images = []
            self._restored_export_binding = {"source_revision":source_revision,"current_revision":new_state.revision,
                "candidate_manifest_path":str(source / "candidate_artifacts.json"),"candidate_manifest_sha256":original_manifest_sha,
                "selected_critic_path":str(source / "visual_critic.json"),
                "selected_critic_sha256":hashlib.sha256((source / "visual_critic.json").read_bytes()).hexdigest(),
                "svg_sha256":manifest["files"]["final.svg"]["sha256"],
                "png_sha256":manifest["files"]["final.png"]["sha256"],"transaction":transaction}
            return {"restored":True,"from_revision":source_revision,"as_revision":new_state.revision,
                "score":self.state.best_score,"artifact_binding":self._restored_export_binding}
        except (OSError, ValueError, TypeError, KeyError) as exc:
            failure = {"restored":False,"reason":"candidate_restore_failed","error":type(exc).__name__+": "+str(exc)}
            (self.run_dir / "candidate_restore_failure.json").write_text(json.dumps(failure, indent=2) + "\n")
            return failure

    def _region_montage(self) -> Path | None:
        if not self.state.sketch or not self.state.preview or not self.state.contract:
            return None
        canvas = self.state.contract.get("canvas") or {}
        width = int(canvas.get("width") or 1600); height = int(canvas.get("height") or 900)
        with Image.open(self.state.sketch).convert("RGB") as raw:
            sketch = raw.resize((width, height), Image.Resampling.LANCZOS)
        with Image.open(self.state.preview).convert("RGB") as raw:
            render = raw.resize((width, height), Image.Resampling.LANCZOS)
        regions = [item for item in self.state.contract.get("regions", []) if isinstance(item, dict)]
        tile_w, tile_h, columns = 440, 220, 3
        rows = max(1, (len(regions) + columns - 1) // columns)
        output = Image.new("RGB", (columns * tile_w, rows * tile_h), "white")
        draw = ImageDraw.Draw(output)
        for index, region in enumerate(regions):
            try:
                x, y, w, h = [int(round(float(value))) for value in region.get("bbox", [])]
            except (TypeError, ValueError):
                continue
            box = (max(0, x), max(0, y), min(width, x + w), min(height, y + h))
            left = sketch.crop(box); right = render.crop(box)
            scale = min(205 / max(1, left.width), 162 / max(1, left.height))
            size = (max(1, int(left.width * scale)), max(1, int(left.height * scale)))
            left = left.resize(size, Image.Resampling.LANCZOS)
            right = right.resize(size, Image.Resampling.LANCZOS)
            ox = (index % columns) * tile_w; oy = (index // columns) * tile_h
            draw.text((ox + 7, oy + 5), str(region.get("id")), fill="#173B67")
            output.paste(left, (ox + 7, oy + 28)); output.paste(right, (ox + 225, oy + 28))
            draw.text((ox + 7, oy + 195), "SKETCH", fill="#49657F")
            draw.text((ox + 225, oy + 195), "RENDER", fill="#087F83")
        path = self.run_dir / f"region_montage_r{self.state.revision}.png"
        output.save(path)
        return path

    def _patch_scene(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self.state.scene:
            return {"ok": False, "error": "no scene"}
        if self.state.critic_reports and self.state.critic_reports[-1].get("accepted") is True:
            return {"ok": False, "error": "current visual critic already accepted; preserve best candidate and export"}
        if (
            self.state.critic_reports
            and int(self.state.critic_reports[-1].get("_revision") or -1) != self.state.revision
        ):
            return {
                "ok": False,
                "error": "observe before editing again: render, run diagnostics, and request a visual critic for the current revision",
            }
        failing = {
            str(item.get("region_id"))
            for report in self.state.critic_reports[-1:]
            for item in report.get("failing_regions", []) if isinstance(item, dict)
        }
        targets = {str(item) for item in args.get("target_region_ids", [])}
        if not failing:
            return {"ok": False, "error": "patch_scene requires a critic report with failing regions"}
        if not targets or not targets <= failing:
            return {"ok": False, "error": "patch targets must be a subset of critic failing regions", "failing_regions": sorted(failing)}
        scene = json.loads(json.dumps(self.state.scene))
        elements = list(scene.get("elements", []))
        index = {str(item.get("id")): pos for pos, item in enumerate(elements)}
        for op in args.get("ops", []):
            if not isinstance(op, dict):
                continue
            kind = str(op.get("op"))
            item_id = str(op.get("id") or op.get("value", {}).get("id") or "")
            if kind in {"replace", "remove"} and item_id not in index:
                valid_ids = sorted(str(item.get("id")) for item in elements
                                   if item is not None and str(item.get("region_id")) in targets)
                return {"ok": False, "error_code": "unknown_element_id",
                        "error": "The requested element does not exist in the current scene.",
                        "element_id": item_id, "operation": kind, "revision": self.state.revision,
                        "valid_element_ids": valid_ids[:24], "valid_element_count": len(valid_ids),
                        "retryable": True,
                        "next_action": "Use an existing target-region element ID; use add only for a new element."}
            if kind == "remove" and item_id in index:
                old = elements[index[item_id]]
                if str(old.get("region_id")) not in targets:
                    return {"ok": False, "error": f"cannot modify passed region: {old.get('region_id')}"}
                elements[index[item_id]] = None
            elif kind == "replace" and item_id in index and isinstance(op.get("value"), dict):
                old = elements[index[item_id]]
                value = op["value"]
                if str(old.get("region_id")) not in targets or str(value.get("region_id")) not in targets:
                    return {"ok": False, "error": f"replacement escapes failing regions: {item_id}"}
                elements[index[item_id]] = value
            elif kind == "add" and isinstance(op.get("value"), dict):
                value = op["value"]
                if str(value.get("region_id")) not in targets:
                    return {"ok": False, "error": f"addition escapes failing regions: {item_id}"}
                elements.append(value)
            else:
                return {"ok": False, "error_code": "invalid_patch_operation",
                        "error": "Invalid patch operation; expected add, replace, or remove with its required fields.",
                        "element_id": item_id, "operation": kind, "revision": self.state.revision}
        scene["elements"] = [item for item in elements if item is not None]
        scene = self._normalize_scene(scene)
        errors = self._validate_scene(scene)
        if errors:
            return {"ok": False, "errors": errors[:40]}
        def scene_content(value):
            if isinstance(value, dict):
                return {key: scene_content(item) for key, item in value.items()
                        if key not in {"timestamp", "created_at", "updated_at",
                                       "generated_at", "modified_at", "mtime"}}
            if isinstance(value, list):
                return [scene_content(item) for item in value]
            return value
        if scene_content(scene) == scene_content(self.state.scene):
            return {"ok": False, "error_code": "mutation_without_scene_change",
                    "error": "The patch made no scene content change; the repair budget was not consumed.",
                    "revision": self.state.revision, "retryable": True,
                    "next_action": "Change an existing failing element or report_repair_blocked."}
        self.state.scene = scene
        self.state.revision += 1
        self._invalidate_render_state()
        (self.run_dir / "scene.json").write_text(json.dumps(scene, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"ok": True, "revision": self.state.revision, "elements": len(scene["elements"]), "targets": sorted(targets)}

    def _rebuild_components(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self.state.scene or not self.state.critic_reports:
            return {"ok": False, "error": "scene and critic report are required"}
        if self.state.critic_reports[-1].get("accepted") is True:
            return {"ok": False, "error": "current visual critic already accepted; preserve best candidate and export"}
        if int(self.state.critic_reports[-1].get("_revision") or -1) != self.state.revision:
            return {
                "ok": False,
                "error": "observe before editing again: render, run diagnostics, and request a visual critic for the current revision",
            }
        failing = {
            str(item.get("region_id"))
            for item in self.state.critic_reports[-1].get("failing_regions", []) if isinstance(item, dict)
        }
        targets = {str(item) for item in args.get("target_region_ids", [])}
        if not targets or not targets <= failing:
            return {"ok": False, "error": "targets must be failing regions", "failing_regions": sorted(failing)}
        scene = json.loads(json.dumps(self.state.scene))
        component_map = {
            str(item.get("id")): item for item in scene.get("components", []) if isinstance(item, dict)
        }
        replacements: dict[str, list[dict[str, Any]]] = {}
        for item in args.get("components", []):
            if not isinstance(item, dict):
                continue
            component_id = str(item.get("component_id") or "")
            component = component_map.get(component_id)
            if not component or str(component.get("region_id")) not in targets:
                return {"ok": False, "error": f"component is not inside a failing target: {component_id}"}
            values = [value for value in item.get("elements", []) if isinstance(value, dict)]
            if not values:
                return {"ok": False, "error": f"component replacement is empty: {component_id}"}
            for value in values:
                value["component_id"] = component_id
                value["region_id"] = component.get("region_id")
            replacements[component_id] = values
        if not replacements:
            return {"ok": False, "error": "no component replacements supplied"}
        kept = [
            item for item in scene.get("elements", [])
            if str(item.get("component_id")) not in replacements
        ]
        for values in replacements.values():
            kept.extend(values)
        scene["elements"] = kept
        scene = self._normalize_scene(scene)
        errors = self._validate_scene(scene)
        if errors:
            return {"ok": False, "errors": errors[:40]}
        self.state.scene = scene
        self.state.revision += 1
        self._invalidate_render_state()
        (self.run_dir / "scene.json").write_text(json.dumps(scene, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {
            "ok": True, "revision": self.state.revision,
            "rebuilt_components": sorted(replacements), "targets": sorted(targets),
        }

    def _export_outputs(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            result = self._export_outputs_unchecked(args)
        except (OSError, ValueError, SvgRasterizationError, subprocess.SubprocessError) as exc:
            result = {"ok":False,"reason":"candidate_export_failed","error":type(exc).__name__+": "+str(exc)}
        if result.get("ok") is not True:
            self.state.exported = False
            result.setdefault("reason", "candidate_export_validation_failed")
            failure = {"schema":"scifig-candidate-export/v1","status":"failed","reason":result["reason"],
                "selection":getattr(self,"_restored_export_binding",None),"error":result.get("error"),"errors":result.get("errors")}
            for name in ("svg", "png"):
                path = self.run_dir / ("final." + name)
                if path.is_file(): failure["actual_"+name+"_sha256"] = digest(path.read_bytes())
            (self.run_dir/"candidate_export_v10.json").write_text(json.dumps(failure,indent=2)+"\n")
        return result

    def _export_outputs_unchecked(self, _: dict[str, Any]) -> dict[str, Any]:
        if (
            not self.state.preview or not self.state.diagnostics
            or self.state.diagnostics.get("passed") is not True
            or self.state.diagnostics_revision != self.state.revision
        ):
            return {"ok": False, "error": "a rendered scene with passing deterministic diagnostics is required"}
        # Reapply canonical aliases before the final SVG render. This is
        # representation normalization only; the accepted hierarchy, bboxes
        # and connector topology remain unchanged.
        self.state.scene = self._normalize_scene(self.state.scene or {})
        errors = self._validate_scene(self.state.scene)
        if errors:
            return {"ok": False, "error": "canonical export validation failed", "errors": errors[:40]}
        (self.run_dir / "scene.json").write_text(
            json.dumps(self.state.scene, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        subprocess.run([
            "node", str(RENDERER), str(self.run_dir / "scene.json"), str(self.run_dir / "final.svg")
        ], check=True, timeout=120)
        preview = self.run_dir / "final.png"
        self.state.preview = None
        self.last_extra_images = []
        render_svg(self.run_dir / "final.svg", preview)
        self.state.preview = preview
        binding = getattr(self, "_restored_export_binding", None)
        if binding is not None and binding.get("reviewed_selection", True) and (hashlib.sha256((self.run_dir / "final.svg").read_bytes()).hexdigest() != binding["svg_sha256"]
                or hashlib.sha256(preview.read_bytes()).hexdigest() != binding["png_sha256"]):
            record = {"schema":"scifig-candidate-export/v1","status":"failed","reason":"selected_candidate_export_mismatch",
                      "selection":binding,"actual_svg_sha256":hashlib.sha256((self.run_dir/"final.svg").read_bytes()).hexdigest(),
                      "actual_png_sha256":hashlib.sha256(preview.read_bytes()).hexdigest()}
            (self.run_dir/"candidate_export_v10.json").write_text(json.dumps(record,indent=2)+"\n")
            return {"ok":False,"reason":record["reason"],"error":"Export pixels differ from selected restored candidate"}
        self.state.exported = True
        if binding is not None:
            record = {"schema":"scifig-candidate-export/v1","status":"completed","selection":binding,
                "actual_svg_sha256":hashlib.sha256((self.run_dir/"final.svg").read_bytes()).hexdigest(),
                "actual_png_sha256":hashlib.sha256(preview.read_bytes()).hexdigest()}
            (self.run_dir/"candidate_export_v10.json").write_text(json.dumps(record,indent=2)+"\n")
        return {
            "ok": True, "svg": str(self.run_dir / "final.svg"), "png": str(self.run_dir / "final.png"),
        }

    def _request_acceptance(self, _: dict[str, Any]) -> dict[str, Any]:
        if not self.state.preview or not self.state.exported or not self.state.critic_reports:
            return {"ok": False, "error": "render, visual critic, and exports are required"}
        reviewer = self._new_review_session(ACCEPTANCE_SYSTEM)
        text = (
            "PROMPT:\n" + self.state.prompt + "\nCONTRACT:\n" + json.dumps(self.state.contract, ensure_ascii=False)
            + "\nLATEST CRITIC:\n" + json.dumps(self.state.critic_reports[-1], ensure_ascii=False)
            + "\nDETERMINISTIC DIAGNOSTICS:\n" + json.dumps(self.state.diagnostics, ensure_ascii=False)
        )
        images = []
        if self.state.sketch:
            images.append(("AUTHORITATIVE SKETCH", self.state.sketch))
        images.append(("FINAL RASTERIZED SVG", self.state.preview))
        report = reviewer.ask(text, images, stage=f"sol_agent.acceptance_r{self.state.revision}")
        report["_revision"] = self.state.revision
        self.state.acceptance = report
        (self.run_dir / "acceptance.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.last_extra_images = images
        return {"ok": True, "report": report}

    def _finish(self, args: dict[str, Any]) -> dict[str, Any]:
        reasons = []
        if not self.state.contract: reasons.append("missing contract")
        if not self.state.scene or not self.state.preview: reasons.append("missing rendered scene")
        if not self.state.diagnostics or self.state.diagnostics.get("passed") is not True: reasons.append("diagnostics not passed")
        if (
            not self.state.critic_reports
            or self.state.critic_reports[-1].get("accepted") is not True
            or self.state.critic_reports[-1].get("_revision") != self.state.revision
        ): reasons.append("visual critic not passed on current revision")
        if (
            not self.state.acceptance
            or self.state.acceptance.get("accepted") is not True
            or self.state.acceptance.get("_revision") != self.state.revision
        ): reasons.append("acceptance not passed on current revision")
        if not self.state.exported: reasons.append("outputs not exported")
        if reasons:
            return {"ok": False, "error": "cannot finish", "blocking": reasons}
        return {"ok": True, "summary": args.get("summary"), "run_dir": str(self.run_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the autonomous gpt-5.6-sol scientific figure agent.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--sketch", type=Path)
    parser.add_argument("--reference", action="append", default=[], type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps", type=int, default=96)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    payload = json.loads(args.input.resolve().read_text(encoding="utf-8"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output.resolve() if args.output else ROOT / "runs" / f"{stamp}_sol_autonomous_agent"
    result = SolFigureAgent(
        input_payload=payload,
        sketch=args.sketch.resolve() if args.sketch else None,
        reference_images=[path.resolve() for path in args.reference],
        run_dir=output,
        max_steps=args.max_steps,
        resume=args.resume,
    ).run()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
