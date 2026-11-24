"""Opt-in experience at non-controller request boundaries, with bounded evidence.

These are internal authoring/review phases, never the independent benchmark
judge. Phase summaries never copy prompts, image payloads or response bodies.
Failed internal JSON content is retained separately as local diagnostic evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

PHASES = frozenset({"preflight_content", "reference_selection", "preflight_review", "visual_review"})
PREFIX = "[SCIFIG INTERNAL PHASE EXPERIENCE]\n"
_REQUEST_IDS: dict[int, str] = {}
_REQUEST_CONTEXT: dict[str, dict] = {}


def usage_is_known(usage: dict) -> bool:
    """Known zero is valid; explicit unknown and invalid token counts stay unknown.

    This is only a billing/evidence flag. It neither normalizes token values nor
    changes request, parsing or retry behavior.
    """
    return (usage.get("usage_known") is not False and
            all(isinstance(usage.get(key), int) and not isinstance(usage[key], bool)
                and usage[key] >= 0 for key in ("prompt_tokens", "completion_tokens")))


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _directory(output_dir=None):
    if os.environ.get("SCIFIG_HARNESS_RUN_DIR"):
        return Path(os.environ["SCIFIG_HARNESS_RUN_DIR"]).resolve() / "phase_experience"
    if output_dir is not None:
        return Path(output_dir).resolve() / "phase_experience"
    snapshot = os.environ.get("SCIFIG_HARNESS_EXPERIENCE_JSON")
    if snapshot:
        return Path(snapshot).resolve().parent.parent / "phase_experience"
    return None


def _save(record, output_dir=None):
    directory = _directory(output_dir)
    if directory is None:
        return
    from scientific_fig_agent.automation.experience_store import _immutable_json
    _immutable_json(directory / f"{time.time_ns()}-{uuid.uuid4().hex}.json", record)
    event = {**record, "type": "experience_guidance_applied" if record["event"] == "request" else "phase_observation"}
    if record["event"] == "observation":
        event["failure_types"] = record["observations"]["failure_types"]
    # One locked append per event; multiple concurrent tasks have separate run
    # directories, while a run may still issue independent phase requests.
    import fcntl
    with (directory.parent / "evolution_phase_events.jsonl").open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _request_id(request: dict) -> str:
    """Stable per-request identity without putting bookkeeping into provider JSON."""
    identity = id(request)
    return _REQUEST_IDS.setdefault(identity, "phase-" + uuid.uuid4().hex)


def _parameter_shapes(request: dict) -> dict:
    """Bounded structure summary; never persist prompt text or tool arguments."""
    messages = request.get("messages") if isinstance(request.get("messages"), list) else []
    tools = request.get("tools") if isinstance(request.get("tools"), list) else []
    return {"request_keys": sorted(str(k) for k in request if k not in {"messages", "tools"})[:40],
            "message_roles": [m.get("role") for m in messages[:16] if isinstance(m, dict)],
            "message_count": len(messages),
            "tool_names": [t.get("function", {}).get("name") for t in tools[:32] if isinstance(t, dict) and isinstance(t.get("function"), dict)],
            "tool_count": len(tools)}


def _save_transition(record: dict, output_dir=None) -> None:
    """Persist v2 request/completion records as immutable artifacts and events."""
    directory = _directory(output_dir)
    if directory is None:
        return
    from scientific_fig_agent.automation.experience_store import _immutable_json
    directory = directory / "v2"
    safe_id = re.sub(r"[^A-Za-z0-9_.:-]", "_", record["record_id"])
    # A request may have multiple immutable completions (for example, a
    # transient provider failure followed by a successful retry).  Bind the
    # filename to the completion content so distinct outcomes never collide
    # while an exact duplicate remains idempotent.
    digest = hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    _immutable_json(directory / f"v2-{record['record_kind']}-{safe_id}-{digest}.json", record)
    import fcntl
    with (directory.parent / "evolution_phase_events.jsonl").open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.write(json.dumps({"type": "experience_transition", **record}, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _write_v2_request(request: dict, phase: str, guidance: dict, policy: dict) -> dict:
    from scientific_fig_agent.automation.experience_contract_v2 import make_record
    rid = _request_id(request)
    selected = list(guidance.get("rule_ids", []))
    selected_tools = sorted({tool for rule_id in selected
                             for tool in guidance.get("rule_tool_names", {}).get(rule_id, [])})[:16]
    record = make_record(
        record_id=rid, task_id=os.environ.get("SCIFIG_EXPERIMENT_TASK_ID") or os.environ.get("SCIFIG_TASK_ID", os.environ.get("SCIFIG_CASE_ID", "unknown-task")),
        phase=phase, model=str(request.get("model") or "unknown"),
        predicted_need={"phase": phase, "failure_type": "none", "confidence": 0.0},
        policy_action={"route": f"{phase}:{request.get('model') or 'unknown'}",
                       "rule_ids": selected, "allowed_tools": selected_tools},
        served_action={"tool_calls": [], "parameter_shapes": _parameter_shapes(request)},
        outcome={"status": "not_measured", "delivered": False, "score_delta": None, "cost_usd": None, "unknown_usage": True},
        evidence_coverage={"structural": "not_measured", "visual": "not_measured", "external_score": "not_measured"},
        provenance={"task_id": os.environ.get("SCIFIG_EXPERIMENT_TASK_ID") or os.environ.get("SCIFIG_TASK_ID", os.environ.get("SCIFIG_CASE_ID", "unknown-task")),
                    "source_record_ids": [rid], "trace_event_ids": [f"request:{rid}"]},
        policy_sha256=__import__("scientific_fig_agent.automation.evolution_runtime", fromlist=["policy_hash"]).policy_hash(policy),
        experience_sha256=guidance.get("experience_sha256"), record_kind="transition_request")
    _REQUEST_CONTEXT[rid] = {"predicted_need": dict(record["predicted_need"]),
                             "policy_action": dict(record["policy_action"]),
                             "experience_sha256": record.get("experience_sha256")}
    if len(_REQUEST_CONTEXT) > 4096:
        for old_id in list(_REQUEST_CONTEXT)[:1024]:
            _REQUEST_CONTEXT.pop(old_id, None)
    return record


def _write_v2_completion(request: dict, phase: str, *, result=None, error=None, response=None,
                         usage=None, stage=None, output_dir=None) -> dict | None:
    from scientific_fig_agent.automation.evolution_runtime import active_policy, policy_hash
    from scientific_fig_agent.automation.experience_contract_v2 import make_record
    policy = active_policy()
    if not policy:
        return None
    rid = _request_id(request)
    usage = usage if isinstance(usage, dict) else {}
    summary = summarize_result(result)
    raw_status = summary.get("verdicts", {}).get("status")
    status = raw_status if raw_status in {"completed", "failed", "review_recommended", "unknown", "not_measured"} else ("failed" if error is not None else "completed" if result is not None else "unknown")
    delivered = bool((result or {}).get("delivered") is True or (result or {}).get("accepted") is True or (result or {}).get("strict_quality_accepted") is True) if isinstance(result, dict) else False
    score_delta = (result or {}).get("score_delta") if isinstance(result, dict) else None
    cost = (result or {}).get("cost_usd", (result or {}).get("estimated_cost_usd")) if isinstance(result, dict) else None
    known = usage_is_known(usage)
    strict = (result or {}).get("strict_quality_accepted") if isinstance(result, dict) else None
    score_seen = any(k in summary.get("verdicts", {}) for k in ("score", "decision"))
    context = _REQUEST_CONTEXT.get(rid, {})
    record = make_record(
        record_id=rid, task_id=os.environ.get("SCIFIG_EXPERIMENT_TASK_ID") or os.environ.get("SCIFIG_TASK_ID", os.environ.get("SCIFIG_CASE_ID", "unknown-task")),
        phase=phase, model=str(request.get("model") or "unknown"),
        predicted_need=context.get("predicted_need") or {"phase": phase, "failure_type": (summary.get("failure_types") or ["none"])[0], "confidence": 1.0 if summary.get("failure_types") else 0.0},
        policy_action=context.get("policy_action") or {"route": f"{phase}:{request.get('model') or 'unknown'}", "allowed_tools": []},
        served_action={"tool_calls": [stage or phase], "parameter_shapes": _parameter_shapes(request)},
        outcome={"status": status, "delivered": delivered, "score_delta": score_delta, "cost_usd": cost,
                 "unknown_usage": not known},
        evidence_coverage={"structural": "pass" if summary.get("counts") else "observed", "visual": "pass" if strict is True else "observed", "external_score": "observed" if score_seen else "not_measured"},
        provenance={"task_id": os.environ.get("SCIFIG_EXPERIMENT_TASK_ID") or os.environ.get("SCIFIG_TASK_ID", os.environ.get("SCIFIG_CASE_ID", "unknown-task")),
                    "source_record_ids": [rid], "trace_event_ids": [f"completion:{rid}"]},
        policy_sha256=policy_hash(policy), experience_sha256=context.get("experience_sha256") or os.environ.get("SCIFIG_HARNESS_EXPERIENCE_SHA256"), record_kind="transition_completion")
    _save_transition(record, output_dir)
    return record


def inject_phase_experience(request: dict, phase: str, *, output_dir=None) -> dict | None:
    """Called after routing. Controller injection remains at its own tool boundary.

    Copy message history before adding a single system message; a retry must not
    permanently append experience to the conversation or multiply its context.
    """
    if phase not in PHASES:
        return None
    from scientific_fig_agent.automation.evolution_runtime import active_policy, stage_guidance, policy_hash
    policy = active_policy()
    if not policy:
        return None
    # The request has already been routed and carries the phase's actual tool
    # definitions.  Filter advisory tool hints against that allowlist so a
    # rule can never advertise an unavailable operation.
    available_tools = [tool["function"]["name"] for tool in request.get("tools", [])
                       if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
                       and tool["function"].get("name")]
    guidance = stage_guidance(phase, available_tools=available_tools)
    messages = copy.deepcopy(request.get("messages", []))
    messages = [m for m in messages if not (m.get("role") == "system" and
                isinstance(m.get("content"), str) and m["content"].startswith(PREFIX))]
    selected = guidance.get("rule_ids", [])
    text = guidance.get("text", "") if selected else ""
    if text:
        messages.insert(0, {"role": "system", "content": PREFIX +
            "Advisory development hypotheses for this internal phase only. Source scientific evidence, "
            "the current output schema, validation and acceptance rules remain authoritative. "
            "Do not add unsupported facts or dense explanatory legends. Keep final text, exact charts "
            "and connectors native/editable; preserve topology and repair only evidenced defects.\n" + text})
    request["messages"] = messages
    rid = _request_id(request)
    record = {"schema": "scifig-phase-experience/v1", "event": "request", "phase": phase,
              "model": request.get("model"), "policy_sha256": policy_hash(policy),
              "request_id": rid, "request_sha256": _hash(request), "experience_sha256": guidance.get("experience_sha256"),
              "rule_ids": selected, "guidance_sha256": _hash(text),
              "injected": bool(text)}
    _save(record, output_dir)
    _save_transition(_write_v2_request(request, phase, guidance, policy), output_dir)
    return record


def _safe_text(value, limit=250):
    text = str(value)
    if re.search(r"<\s*(svg|script)|data:image|base64,|\bsk-[\w-]{12,}", text, re.I):
        return "[omitted non-summary content]"
    return text[:limit]


def summarize_result(result) -> dict:
    """A small allowlisted observation, not a copied task answer or image."""
    out = {"failure_types": [], "reported_findings": [], "counts": {}, "verdicts": {}}
    scalar_keys = {"accepted", "passed", "pass", "status", "decision", "score", "selected_index",
                   "candidate_index", "selected_candidate", "strict_quality_accepted", "content_coverage",
                   "structure_reference_id", "style_reference_id", "structure_candidate_id", "style_candidate_id"}
    count_keys = {"obligations", "required_elements", "regions", "connections", "operations", "failing_regions",
                  "must_show_entities", "must_show_operations", "must_show_relations", "parallel_or_branch_structure"}
    finding_keys = {"missing_required", "missing_relations", "unsupported_facts", "blocking_issues", "issues",
                    "missing_obligations", "evidence", "repair_scope", "reason", "missing_critical_semantics",
                    "blocking_reasons", "structure_reason", "style_reason"}
    failure_keys = {"missing_required", "missing_relations", "unsupported_facts", "blocking_issues",
                    "missing_obligations", "missing_critical_semantics", "blocking_reasons"}
    def walk(value, depth=0):
        if depth > 4:
            return
        if isinstance(value, dict):
            for key, item in list(value.items())[:60]:
                if key == "failure_types" and isinstance(item, list):
                    out["failure_types"].extend(_safe_text(v, 100) for v in item[:12] if isinstance(v, str))
                elif key in scalar_keys and isinstance(item, (str, bool, int, float)) and len(out["verdicts"]) < 12:
                    out["verdicts"].setdefault(key, _safe_text(item) if isinstance(item, str) else item)
                elif key in count_keys and isinstance(item, list):
                    out["counts"].setdefault(key, len(item))
                if key in finding_keys and len(out["reported_findings"]) < 12:
                    texts = item if isinstance(item, list) else [item]
                    out["reported_findings"].extend({"kind": key, "text": _safe_text(x)} for x in texts[:3] if isinstance(x, str))
                    if key in failure_keys and any(isinstance(x, str) and x.strip() for x in texts):
                        out["failure_types"].append(key)
                if isinstance(item, (dict, list)):
                    walk(item, depth + 1)
        elif isinstance(value, list):
            for item in value[:8]:
                walk(item, depth + 1)
    walk(result)
    out["failure_types"] = sorted(set(out["failure_types"]))[:24]
    out["reported_findings"] = out["reported_findings"][:12]
    return out


def persist_internal_json_failure(request, phase, *, response, error, request_id,
                                  stage=None, output_dir=None, receipt=None,
                                  receipt_record=None, ledger=None):
    """Retain returned content without changing parsing, retries, or billing.

    This is the SDK's content string, not raw HTTP bytes or hidden reasoning.
    JSONDecodeError offsets belong to its exact ``doc``; parsers may have
    stripped a fence or selected a substring, so retain that input separately.
    Diagnostic I/O failure must never replace the original model/transport error.
    """
    if error is None or getattr(error, "_scifig_dispatch_attempted", None) is False:
        return None
    previous = getattr(error, "_scifig_json_failure_evidence", None)
    if isinstance(previous, dict) and previous.get("request_id") == request_id and previous.get("phase") == phase:
        return previous
    output_failure = getattr(error, "_scifig_output_failure", None)
    from scientific_fig_agent.api.internal_json_transport import InternalJSONStreamError
    eligible = output_failure in {"output_truncated", "output_refused", "output_empty", "output_invalid",
                                  "request_budget_exhausted", "response_size_limit", "model_progress_timeout"}
    eligible = eligible or isinstance(error, InternalJSONStreamError)
    response_transport = getattr(response, "_scifig_transport", None)
    if isinstance(response_transport, dict) and isinstance(response_transport.get("chunks"), int):
        eligible = eligible or response_transport["chunks"] > 0
    parser_attempted = getattr(error, "_scifig_json_parser_attempted", False) is True
    if not eligible and not isinstance(error, ValueError) and not parser_attempted:
        return None
    directory = _directory(output_dir)
    if directory is None:
        return None
    try:
        from scientific_fig_agent.automation.evolution_runtime import active_policy, policy_hash
        policy = active_policy()
        if not policy:
            return None
        if ledger is None and phase in {"preflight_content", "preflight_review", "reference_selection"}:
            ledger = directory.parent / ("model_usage_reference.json" if phase == "reference_selection" else "model_usage_preflight.json")
        choices = getattr(response, "choices", None) or []
        choice = choices[0] if choices else None
        content = getattr(getattr(choice, "message", None), "content", None)
        finish = getattr(choice, "finish_reason", None)
        error_snapshot = response is not None and getattr(error, "_scifig_partial_response", None) is response
        transport = getattr(response, "_scifig_transport", None)
        stream_ended = transport.get("stream_ended") if isinstance(transport, dict) else None
        if isinstance(stream_ended, bool):
            transport_completed, completion_basis = stream_ended, "collector_stream_end_event"
        elif response is not None and not error_snapshot and not isinstance(transport, dict):
            transport_completed, completion_basis = True, "returned_nonstream_sdk_response"
        else:
            transport_completed, completion_basis = None, "stream_end_unrecorded"
        dispatch_attempted = getattr(error, "_scifig_dispatch_attempted", None)
        dispatch_basis = "error_marker" if isinstance(dispatch_attempted, bool) else None
        if dispatch_basis is None and isinstance(transport, dict) and transport.get("dispatch_attempts") in {0, 1}:
            dispatch_attempted = bool(transport["dispatch_attempts"])
            dispatch_basis = "collector_dispatch_attempts"
        if dispatch_basis is None and response is not None:
            dispatch_attempted, dispatch_basis = True, "returned_sdk_response"
        if dispatch_attempted is False:
            return None
        raw_usage = getattr(response, "usage", None)
        usage = raw_usage.model_dump() if hasattr(raw_usage, "model_dump") else raw_usage if isinstance(raw_usage, dict) else {}
        known = usage_is_known(usage)
        data = {"schema": "scifig-internal-json-failure/v1", "phase": phase,
            "stage": stage or phase, "request_id": request_id, "request_sha256": _hash(request),
            "policy_sha256": policy_hash(policy), "model": request.get("model"),
            "response_id": getattr(response, "id", None), "response_available": response is not None,
            "finish_reason": finish, "transport_completed": transport_completed,
            "transport_completion_evidence_basis": completion_basis,
            "error_snapshot_attached": error_snapshot,
            "response_state": ("output_truncated" if finish == "length"
                else "output_refused" if finish == "content_filter"
                else "completed_transport" if transport_completed is True
                else "incomplete_transport" if transport_completed is False else "completion_unknown"),
            "output_failure": output_failure, "error_type": type(error).__name__,
            "parser_attempted": parser_attempted,
            "content_presence": "missing" if content is None else "empty" if content == "" else "text" if isinstance(content, str) else "non_text",
            "content_scope": "exact SDK message.content; excludes reasoning and raw HTTP framing",
            "usage_known": known, "usage": {k: usage[k] for k in ("usage_known", "prompt_tokens", "completion_tokens",
                "prompt_tokens_details", "completion_tokens_details") if k in usage},
            "dispatch_attempted": dispatch_attempted, "dispatch_evidence_basis": dispatch_basis,
            "transport": transport if isinstance(transport, dict) else None,
            "receipt_binding": ({"path": str(receipt), "request_id": request_id,
                "record_sha256_without_output_evidence": _hash(receipt_record)} if receipt is not None and isinstance(receipt_record, dict) else None),
            "ledger_binding": {"path": str(ledger), "request_id": request_id} if ledger is not None else None}
        if isinstance(error, ValueError):
            data["validation_error"] = {"type": type(error).__name__, "message": str(error)}
        target = directory.parent / "internal_json_failures"
        target.mkdir(parents=True, exist_ok=True)

        def immutable_bytes(raw, suffix):
            import tempfile
            digest = hashlib.sha256(raw).hexdigest()
            path = target / (digest + suffix)
            # Publish complete private bytes atomically, without overwriting an
            # earlier hash-addressed record or exposing a partial final file.
            descriptor, name = tempfile.mkstemp(prefix=".json-failure-", dir=target)
            temporary = Path(name)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(raw); stream.flush(); os.fsync(stream.fileno())
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    if path.read_bytes() != raw:
                        raise ValueError("Existing diagnostic evidence hash mismatch")
            finally:
                temporary.unlink(missing_ok=True)
            return {"path": str(path), "sha256": digest, "bytes": len(raw)}

        if isinstance(content, str):
            data["content"] = immutable_bytes(content.encode("utf-8", errors="surrogatepass"), ".content.txt")
            data["content"]["encoding"] = "utf-8/surrogatepass"
            data["content"]["characters"] = len(content)
        else:
            data["content"] = None
            if content is not None:
                data["content_type"] = type(content).__name__
        current, seen = error, set()
        while current is not None and id(current) not in seen and len(seen) < 8:
            seen.add(id(current))
            if isinstance(current, json.JSONDecodeError):
                parser_input = immutable_bytes(current.doc.encode("utf-8", errors="surrogatepass"), ".parser-input.txt")
                data["json_decode_error"] = {"type": type(current).__name__, "msg": current.msg,
                    "pos": current.pos, "lineno": current.lineno, "colno": current.colno,
                    "position_basis": "Python character offset in exact parser_input",
                    "parser_input": {**parser_input, "encoding": "utf-8/surrogatepass"},
                    "parser_input_equals_response_content": current.doc == content}
                break
            current = current.__cause__ or current.__context__
        raw = (json.dumps(data, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode("utf-8")
        evidence = {"status": "saved", **immutable_bytes(raw, ".json"), "request_id": request_id, "phase": phase}
    except (OSError, ValueError, TypeError, AttributeError) as diagnostic_error:
        evidence = {"status": "unavailable", "error_type": type(diagnostic_error).__name__,
                    "request_id": request_id, "phase": phase}
    setattr(error, "_scifig_json_failure_evidence", evidence)
    return evidence


def reserve_phase_request(request, phase, *, request_id, stage=None, output_dir=None):
    """A failed local reservation cannot be reported as a paid dispatch."""
    try:
        return _reserve_phase_request(request, phase, request_id=request_id, stage=stage, output_dir=output_dir)
    except Exception as error:
        error._scifig_dispatch_attempted = False
        raise


def _reserve_phase_request(request, phase, *, request_id, stage=None, output_dir=None):
    """Reserve one paid internal attempt before dispatch, under the old call cap."""
    from types import SimpleNamespace
    from scientific_fig_agent.api.multimodel_client import UsageLedger
    from scientific_fig_agent.api.request_replay import parse_retry_headers
    from scientific_fig_agent.automation.evolution_runtime import active_policy, effective_limits, PolicyError
    from scientific_fig_agent.automation.execution_limits import model_call_count
    from scientific_fig_agent.automation.sol_figure_agent_v3 import NativeSolFigureHarness
    directory = _directory(output_dir)
    policy = active_policy()
    if directory is None or policy is None:
        error = PolicyError("Bounded language replay requires a durable run directory and policy")
        error._scifig_dispatch_attempted = False
        raise error
    root = directory.parent
    from scientific_fig_agent.automation.call_budget_policy import call_budget_limit_reached
    if call_budget_limit_reached(root, int(effective_limits(policy)["calls"]),
                                 phase=phase, source="internal_phase_reservation"):
        error = PolicyError("Bounded language replay blocked: model_call_limit_reached")
        error._scifig_dispatch_attempted = False
        raise error
    name = "model_usage_reference.json" if phase == "reference_selection" else "model_usage_preflight.json"
    path = root / name
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("calls"), list):
            raise PolicyError("Internal request ledger is invalid")
    ledger = UsageLedger(path)
    if any(row.get("request_id") == request_id for row in ledger.records):
        raise PolicyError("Internal request already reserved; no duplicate replay")
    record = {"provider": "openai", "model": request["model"], "stage": stage or phase,
        "request_id": request_id, "request_sha256": _hash(request), "status": "started",
        "usage_known": False, "input_tokens": None, "output_tokens": None,
        "dispatch_uncertain": True, "request_retry_profile": os.environ.get("SCIFIG_REQUEST_RETRY"),
        **(parse_retry_headers(request.get("extra_headers") or {}) or {})}
    NativeSolFigureHarness._persist_controller_usage(SimpleNamespace(ledger=ledger), record)
    return path


def _save_phase_usage(path, record):
    """Finalize a new-profile reservation once; legacy phase ledgers still append."""
    from types import SimpleNamespace
    from scientific_fig_agent.api.multimodel_client import UsageLedger
    from scientific_fig_agent.api.request_replay import bounded_replay_enabled
    if bounded_replay_enabled() and path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("calls"), list):
            raise RuntimeError("Internal request ledger is invalid; refusing to reset accounting")
    ledger = UsageLedger(path)
    if bounded_replay_enabled():
        from scientific_fig_agent.automation.sol_figure_agent_v3 import NativeSolFigureHarness
        matches = [index for index, row in enumerate(ledger.records)
                   if row.get("request_id") == record.get("request_id")]
        if len(matches) > 1:
            raise RuntimeError("Internal request reservation is duplicated")
        index = matches[0] if matches else None
        if index is not None:
            record = {**ledger.records[index], **record, "dispatch_uncertain": False}
        NativeSolFigureHarness._persist_controller_usage(SimpleNamespace(ledger=ledger), record, index)
    else:
        ledger.add(record)


def record_phase_observation(request: dict, phase: str, *, stage=None, response=None,
                             result=None, error=None, output_dir=None, usage=None, request_id=None) -> dict | None:
    if phase not in PHASES:
        return None
    from scientific_fig_agent.automation.evolution_runtime import active_policy, policy_hash
    policy = active_policy()
    if not policy:
        return None
    usage = usage if usage is not None else getattr(response, "usage", None)
    usage = usage.model_dump() if hasattr(usage, "model_dump") else usage if isinstance(usage, dict) else {}
    input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
    output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
    known = usage_is_known({**usage, "prompt_tokens": input_tokens, "completion_tokens": output_tokens})
    record = {"schema": "scifig-phase-experience/v1", "event": "observation", "phase": phase,
              "request_id": request_id if request_id is not None else "phase-" + uuid.uuid4().hex,
              "stage": stage or phase, "model": request.get("model"), "policy_sha256": policy_hash(policy),
              "request_sha256": _hash(request), "status": "failed" if error is not None else "completed",
              "usage_known": known, "usage": {k: v for k, v in
                  (("prompt_tokens", input_tokens), ("completion_tokens", output_tokens)) if v is not None},
              "observations": summarize_result(result), "causal_improvement_established": False}
    transport = getattr(response, "_scifig_transport", None)
    if isinstance(transport, dict):
        # Summary metadata only; failed content is separately referenced below.
        record["transport"] = {key: transport[key] for key in (
            "mode", "dispatch_attempts", "chunks", "stream_ended", "first_event_seconds",
            "first_content_seconds", "elapsed_seconds", "finish_reason",
            "received_characters", "provider_request_id", "request_budget", "completion_wait") if key in transport}
    dispatch_attempted = getattr(error, "_scifig_dispatch_attempted", None) is not False
    if not dispatch_attempted:
        record["dispatch_attempted"] = False
        local_budget = getattr(error, "_scifig_request_budget", None)
        if isinstance(local_budget, dict):
            # A local scheduler observation, not a fabricated provider receipt.
            record["local_request_budget"] = {key: local_budget[key] for key in (
                "phase", "source", "case_remaining_seconds", "reserved_delivery_seconds",
                "timeout_seconds") if key in local_budget}
    if error is not None:
        record["error"] = {"type": type(error).__name__, "http_status": getattr(error, "status_code", None)}
    output_failure = getattr(error, "_scifig_output_failure", None)
    if output_failure in {"output_truncated", "output_refused", "output_empty", "output_invalid",
                          "request_budget_exhausted", "response_size_limit", "model_progress_timeout"}:
        record["output_failure"] = output_failure
        record["observations"]["failure_types"] = sorted(set(
            record["observations"]["failure_types"] + [output_failure]))
    else:
        output_failure = None
    evidence = persist_internal_json_failure(request, phase, response=response, error=error,
        request_id=record["request_id"], stage=stage, output_dir=output_dir)
    if evidence is not None:
        record["output_evidence"] = evidence
    directory = _directory(output_dir)
    if phase in {"preflight_content", "preflight_review"} and directory is not None and dispatch_attempted:
        from scientific_fig_agent.api.multimodel_client import UsageLedger
        from scientific_fig_agent.automation.evolution_runtime import provider_block_kind
        details = usage.get("completion_tokens_details") or {}
        _save_phase_usage(directory.parent / "model_usage_preflight.json", {
            "provider": "openai", "model": request.get("model"), "stage": stage or phase,
            "request_id": record["request_id"], "response_id": getattr(response, "id", None),
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cache_read_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "reasoning_tokens": details.get("reasoning_tokens", 0), "usage_known": known,
            "failed": error is not None, "status": record["status"],
            "failure_class": output_failure or (provider_block_kind(error) if error is not None else None),
            "http_status": getattr(error, "status_code", None)})
    _save(record, output_dir)
    _write_v2_completion(request, phase, result=result, error=error, response=response, usage=usage,
                         stage=stage, output_dir=output_dir)
    return record


def _prepare_json_stream_recovery(request, error, phase, *, output_dir=None,
                                  request_id=None, partial_response=None):
    """Reserve only an explicit, budgeted replacement after original accounting."""
    from scientific_fig_agent.api.request_replay import bounded_replay_enabled
    if bounded_replay_enabled() or os.environ.get("SCIFIG_STREAM_RECOVERY") != "checkpoint_v1":
        return None, None
    try:
        from scientific_fig_agent.automation.evolution_runtime import active_policy, effective_limits
        from scientific_fig_agent.automation.execution_limits import model_call_count
        directory = _directory(output_dir)
        policy = active_policy()
        if directory is None or policy is None:
            return None, None
        run_dir = directory.parent
        from scientific_fig_agent.automation.call_budget_policy import call_budget_limit_reached
        if call_budget_limit_reached(run_dir, int(effective_limits(policy)["calls"]),
                                     phase=phase, source="internal_phase_stream_recovery"):
            return None, run_dir
        from scientific_fig_agent.api.stream_recovery import prepare_stream_recovery
        return prepare_stream_recovery(request, error=error, phase=phase, run_dir=run_dir,
            request_id=request_id, partial_response=partial_response), run_dir
    except Exception as boundary_error:
        boundary_error._scifig_stream_recovery_child_failure = True
        raise


def _observed_json_replacement(client, replacement, phase, parser, *, run_dir,
                               child_id, stage=None, output_dir=None):
    from scientific_fig_agent.api.internal_json_transport import internal_json_completion
    from scientific_fig_agent.api.stream_recovery import finish_stream_recovery, complete_recovery_json
    child_stage = f"{stage or phase}.checkpoint_recovery"
    response = None
    parser_attempted = False
    try:
        response = internal_json_completion(client, replacement, phase=phase)
        parser_attempted = True
        complete = complete_recovery_json(response.choices[0].message.content)
        parsed = parser(json.dumps(complete, ensure_ascii=False))
    except Exception as error:
        if parser_attempted:
            error._scifig_json_parser_attempted = True
        if response is None:
            response = getattr(error, "_scifig_partial_response", None)
        record = record_phase_observation(replacement, phase, stage=child_stage,
            response=response, error=error, output_dir=output_dir, request_id=child_id)
        if record is not None:
            error._scifig_phase_request_id = record["request_id"]
        finish_stream_recovery(replacement, run_dir=run_dir,
            status="not_dispatched" if getattr(error, "_scifig_dispatch_attempted", None) is False else "failed",
            response=response, error=error, request_id=child_id)
        raise
    record_phase_observation(replacement, phase, stage=child_stage,
        response=response, result=parsed, output_dir=output_dir, request_id=child_id)
    finish_stream_recovery(replacement, run_dir=run_dir, status="completed",
        response=response, request_id=child_id)
    return response, parsed


def _observed_bounded_replay(client, request, phase, parser, *, stage=None, output_dir=None):
    """Two separately observed complete-response attempts, primary then alternate."""
    from types import SimpleNamespace
    from scientific_fig_agent.api.internal_json_transport import internal_json_completion, internal_request_deadline
    from scientific_fig_agent.api.request_replay import new_retry_group, retry_headers, retryable_language_error
    from scientific_fig_agent.api.multimodel_client import UsageLedger
    from scientific_fig_agent.automation.sol_figure_agent_v3 import NativeSolFigureHarness, EventLog
    from scientific_fig_agent.automation.evolution_runtime import active_policy, effective_limits, PolicyError
    from scientific_fig_agent.automation.execution_limits import model_call_count
    from scientific_fig_agent.api.request_capacity import apply_completion_capacity
    directory = _directory(output_dir)
    if directory is None or active_policy() is None:
        raise PolicyError("Bounded language replay requires a durable run directory and policy")
    root = directory.parent
    logical = copy.deepcopy(request)
    apply_completion_capacity(logical, phase=phase)
    group = new_retry_group()
    def guard(_wait=0):
        from scientific_fig_agent.automation.call_budget_policy import call_budget_limit_reached
        if call_budget_limit_reached(root, int(effective_limits(active_policy())["calls"]),
                                     phase=phase, source="internal_phase_replay"):
            raise PolicyError("Bounded language replay blocked: model_call_limit_reached")
    dispatch = SimpleNamespace(run_dir=root, _phase=lambda: phase, _controller_recovery_guard=guard,
        events=EventLog(root / "transcript.jsonl"))
    for number in (1, 2):
        internal_request_deadline(phase)
        sent = copy.deepcopy(logical)
        sent["extra_headers"] = {**(sent.get("extra_headers") or {}), **retry_headers(group, number, "language", cause="transport_interrupted" if number == 2 else None),
            }
        digest, receipt, _attempt, request_id = NativeSolFigureHarness._claim_controller_request(dispatch, sent)
        ledger_path = reserve_phase_request(sent, phase, request_id=request_id, stage=stage, output_dir=output_dir)
        response = None
        failure = None
        parser_attempted = False
        started = time.monotonic()
        try:
            response = internal_json_completion(client, sent, phase=phase)
            parser_attempted = True
            parsed = parser(response.choices[0].message.content or "{}")
        except Exception as error:
            failure = error
            if parser_attempted:
                error._scifig_json_parser_attempted = True
            if response is None:
                response = getattr(error, "_scifig_partial_response", None)
        raw_usage = getattr(response, "usage", None)
        usage = raw_usage.model_dump() if hasattr(raw_usage, "model_dump") else raw_usage if isinstance(raw_usage, dict) else {}
        retryable = (failure is not None and not parser_attempted and number == 1
            and getattr(failure, "_scifig_dispatch_attempted", None) is not False
            and retryable_language_error(failure))
        terminal = {"provider": "openai", "model": sent["model"], "stage": stage or phase,
            "request_id": request_id, "request_sha256": digest, "attempt_number": number, "max_attempts": 2,
            "status": "completed" if failure is None else "failed",
            "response_id": getattr(response, "id", None),
            "finish_reason": (getattr(response.choices[0], "finish_reason", None)
                if getattr(response, "choices", None) else None),
            "transport": getattr(response, "_scifig_transport", None),
            "usage_known": usage_is_known(usage), "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "cache_read_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "failure_class": getattr(failure, "_scifig_output_failure", None),
            "error_type": type(failure).__name__ if failure is not None else None,
            "automatic_retry_eligible": retryable, "retry_group": group, "retry_attempt": number,
            "retry_route": "primary" if number == 1 else "alternate", "retry_kind": "language",
            "request_retry_profile": os.environ.get("SCIFIG_REQUEST_RETRY"), "latency_seconds": round(time.monotonic() - started, 3)}
        _save_phase_usage(ledger_path, terminal)
        NativeSolFigureHarness._finish_controller_request(receipt, {"schema": "scifig-controller-dispatch/v2", **terminal})
        observation = record_phase_observation(sent, phase, stage=stage, response=response,
            result=parsed if failure is None else None, error=failure, output_dir=output_dir, request_id=request_id)
        if failure is None:
            return response, parsed
        if observation is not None:
            failure._scifig_phase_request_id = observation["request_id"]
        if retryable:
            evidence = (observation or {}).get("output_evidence")
            if isinstance(evidence, dict) and evidence.get("status") == "unavailable":
                raise RuntimeError("Language request replay blocked: local evidence persistence failed") from failure
            guard()
            continue
        if retryable_language_error(failure):
            failure._scifig_request_replay_exhausted = {"reason": "language_request_replay_failed",
                "retry_group": group, "attempts": number, "maximum_attempts": 2,
                "request_id": request_id, "operation_complete": False}
        raise failure
    raise AssertionError("Language replay exceeded its fixed allowance")


def observed_json_request(client, request: dict, phase: str, parser, *, stage=None, output_dir=None):
    """Keep both billed-but-invalid JSON and transport failures observable."""
    from scientific_fig_agent.api.request_replay import bounded_replay_enabled
    actual_base = getattr(client, "base_url", None)
    if bounded_replay_enabled(str(actual_base) if actual_base is not None else None):
        return _observed_bounded_replay(client, request, phase, parser, stage=stage, output_dir=output_dir)
    response = None
    parser_attempted = False
    try:
        from scientific_fig_agent.api.internal_json_transport import internal_json_completion
        response = internal_json_completion(client, request, phase=phase)
        parser_attempted = True
        parsed = parser(response.choices[0].message.content or "{}")
    except Exception as exc:
        if parser_attempted:
            exc._scifig_json_parser_attempted = True
        if response is None:
            response = getattr(exc, "_scifig_partial_response", None)
        try:
            record = record_phase_observation(request, phase, stage=stage, response=response,
                                              error=exc, output_dir=output_dir)
        except Exception as observation_error:
            if os.environ.get("SCIFIG_STREAM_RECOVERY") == "checkpoint_v1":
                observation_error._scifig_stream_recovery_child_failure = True
            raise
        if record is not None:
            # Compatibility failure ledgers can share the ID and be deduplicated
            # without losing their pre-existing diagnostic artifact.
            setattr(exc, "_scifig_phase_request_id", record["request_id"])
        if record is None:
            raise
        replacement, run_dir = _prepare_json_stream_recovery(request, exc, phase,
            output_dir=output_dir, request_id=record["request_id"] if record else None,
            partial_response=response)
        if replacement is None:
            if os.environ.get("SCIFIG_STREAM_RECOVERY") == "checkpoint_v1" and not parser_attempted:
                import httpx
                meta = getattr(response, "_scifig_transport", None) or {}
                current, seen, interrupted = exc, set(), False
                while isinstance(current, BaseException) and id(current) not in seen:
                    seen.add(id(current))
                    interrupted = interrupted or getattr(current, "_scifig_stream_interruption", None) == "eof" or isinstance(
                        current, (ConnectionResetError, httpx.NetworkError, httpx.RemoteProtocolError))
                    current = current.__cause__ or current.__context__
                if interrupted and meta.get("stream_created") is True and meta.get("finish_reason") is None:
                    # No child was sent. A refused recovery allowance still
                    # cannot turn an interrupted step into fallback image work.
                    exc._scifig_stream_recovery_child_failure = True
                    exc._scifig_stream_recovery_denied = True
                    exc._scifig_stream_recovery_child_dispatched = False
            raise
        # A new, separately billed complete answer replaces the uncommitted
        # draft. Never concatenate fragments or recursively recover this child.
        child_id = record["request_id"] + "-checkpoint-1"
        try:
            return _observed_json_replacement(client, replacement, phase, parser,
                run_dir=run_dir, child_id=child_id, stage=stage, output_dir=output_dir)
        except Exception as child_error:
            # Includes child parsing, observation and journal I/O. None may
            # escape as an ordinary optional fallback that starts image work.
            child_error._scifig_stream_recovery_child_failure = True
            raise
    record_phase_observation(request, phase, stage=stage, response=response,
                             result=parsed, output_dir=output_dir)
    return response, parsed
