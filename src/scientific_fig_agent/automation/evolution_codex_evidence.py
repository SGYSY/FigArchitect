"""Candidate-only, read-only adapter for explicitly indexed Codex DEV evidence.

No command from a trajectory is executed. No Codex action is renamed a Qwen
tool, no external judge is presented as an internal critic, and estimates are
not complete bills. This module is not deployed in the current runtime.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

SCHEMA = "scifig-codex-execution-evidence/v1"
RATES = {"input": 10.0, "cached_input": 1.0, "output": 50.0}
PRICE_URL = "https://developers.openai.com/api/docs/models/gpt-6-astra"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def marker(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def verify(value):
    if not isinstance(value, dict) or not {"path", "sha256"} <= set(value):
        raise ValueError("Codex evidence requires a path/hash marker")
    path = Path(value["path"])
    if not path.is_absolute() or marker(path)["sha256"] != value["sha256"]:
        raise ValueError("Codex original evidence changed")
    return path


def family(value):
    import unicodedata
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", value).casefold()).replace("_", "")


def index_record(binding):
    if set(binding) != {"schema", "index", "case_id"} or binding["schema"] != SCHEMA:
        raise ValueError("Invalid Codex external execution binding")
    index = read(verify(binding["index"]))
    if index.get("schema") != "development_teacher_trace_index/v1":
        raise ValueError("Expected indexed development teacher traces")
    matches = [r for r in index["records"] if r["source_id"] == binding["case_id"]]
    if len(matches) != 1 or matches[0].get("split") != "dev":
        raise ValueError("Codex teacher must be one explicit DEV record")
    row = matches[0]
    for value in [*row["files"].values(), *row["rollouts"], *row.get("supplemental_temp_artifacts", []),
                  row["historical_input"], row["dev_input"], index["source_dev_task_manifest"]]:
        verify(value)
    return row


def _safe_command_facts(command):
    # Lexical matches are labelled as such, never claimed to prove success.
    # Full SVG/code answers remain in hashed raw files and do not enter advice.
    terms = ("cairosvg", "svg2png", "rsvg-convert", "lxml", "assert ",
             "viewBox", "view_image", "Image.open", "xmllint", "sharp", "resvg")
    if '<svg' in command.lower():
        start = command.lower().find('<svg')
        end = command.lower().rfind('</svg>')
        visible = command[:start] + '[SVG payload omitted]' + (command[end + 6:] if end >= start else '')
    else:
        visible = command
    return {"command_sha256": hashlib.sha256(command.encode()).hexdigest(),
            "lexical_checks_or_renderers": [term for term in terms if term in command],
            "contains_svg_payload": "<svg" in command.lower(),
            "command_prefix_60": visible[:60], "command_suffix_60": visible[-60:] if len(visible) > 60 else '',
            "command_original_chars": len(command), "command_excerpt_truncated": len(visible) > 120 or visible != command}


def derive(binding):
    row = index_record(binding)
    files = row["files"]
    provenance = read(files["provenance.json"]["path"])
    usage = read(files["usage_summary.json"]["path"])
    evaluation = read(files["evaluation.json"]["path"])
    if provenance["case_id"] != row["source_id"] or provenance["model"] != "gpt-6-astra":
        raise ValueError("Codex identity/model mismatch")
    if provenance.get("observed_rollout_models") != ["gpt-6-astra"]:
        raise ValueError("Actual Codex model not confirmed")
    if evaluation.get("candidate_sha256") != files["final.png"]["sha256"] or evaluation.get("svg_sha256") != files["final.svg"]["sha256"]:
        raise ValueError("External score is not bound to the indexed output")
    native, turns, reconnects, raw_403, maxima = [], [], [], [], []
    events_path = Path(files["codex_events.jsonl"]["path"])
    for line_no, line in enumerate(events_path.read_text().splitlines(), 1):
        if "403" in line and "ERROR codex_api::endpoint::responses_websocket" in line:
            raw_403.append(line_no)
        try:
            event = json.loads(line)
        except ValueError:
            continue  # Raw log lines retained and hash-verified above.
        if event.get("type") == "turn.completed":
            turns.append({"line": line_no, "usage": event["usage"]})
        if event.get("type") == "error" and "403" in event.get("message", ""):
            reconnects.append(line_no)
        item = event.get("item", {})
        if event.get("type") == "item.completed" and item.get("type") in {"command_execution", "file_change", "mcp_tool_call"}:
            action = {"line": line_no, "native_type": item["type"], "item_id": item.get("id"),
                      "status": item.get("status"), "exit_code": item.get("exit_code")}
            if item["type"] == "command_execution":
                action.update(_safe_command_facts(item.get("command", "")))
                output = str(item.get('aggregated_output', ''))
                limit = 120 if item.get('exit_code') not in (0, None) else 80
                action.update(output_tail=output[-limit:], output_original_chars=len(output),
                              output_excerpt_truncated=len(output) > limit)
            if item["type"] == "file_change":
                action["changed_paths"] = [x.get("path") for x in item.get("changes", [])]
            native.append(action)
    if not turns:
        raise ValueError("Missing terminal Codex usage; cannot fabricate zero cost")
    totals = {key: sum(t["usage"].get(key, 0) for t in turns)
              for key in ("input_tokens", "cached_input_tokens", "output_tokens")}
    if any(totals[key] != usage["totals"].get(key) for key in totals):
        raise ValueError("Terminal token sums disagree with indexed usage")
    cache_write_reported = []
    rollout_calls = []
    for source in row["rollouts"]:
        for line_no, line in enumerate(Path(source["path"]).read_text().splitlines(), 1):
            event = json.loads(line)
            payload = event.get("payload", {})
            if payload.get("type") == "token_count":
                last = (payload.get("info") or {}).get("last_token_usage") or {}
                if isinstance(last.get("input_tokens"), int):
                    maxima.append({"input_tokens": last["input_tokens"], "source": source, "line": line_no})
                if "cache_write_input_tokens" in last:
                    cache_write_reported.append(last["cache_write_input_tokens"])
            if payload.get("type") in {"function_call", "custom_tool_call"}:
                arguments = str(payload.get("arguments", payload.get("input", "")))
                rollout_calls.append({"source": source, "line": line_no, "native_name": payload.get("name"),
                    "call_id": payload.get("call_id"), "argument_sha256": hashlib.sha256(arguments.encode()).hexdigest(),
                    "requested_tool_references_lexical": sorted(set(re.findall(r"\btools\.([\w]+)\s*\(", arguments)))})
    if not maxima:
        raise ValueError("Single-request context not evidenced; aggregate is not context size")
    maximum = max(maxima, key=lambda x: x["input_tokens"])
    if maximum["input_tokens"] > 272000:
        raise ValueError("Long-context case needs request-level pricing; fail closed")
    if any(cache_write_reported):
        raise ValueError("Nonzero cache-write usage requires separate pricing")
    inp, cached, out = (totals[k] for k in ("input_tokens", "cached_input_tokens", "output_tokens"))
    if not all(isinstance(n, int) and n >= 0 for n in (inp, cached, out)) or cached > inp:
        raise ValueError("Invalid input/cache/output totals")
    cost = {"currency": "USD", "interpretation": "public API price equivalent; not Codex subscription billing",
            "reference_service_tier": "Standard", "price_source": PRICE_URL, "rates_per_million": RATES,
            "ordinary_input_equivalent_usd": (inp * 10 + out * 50) / 1e6,
            "cached_input_equivalent_usd": ((inp - cached) * 10 + cached + out * 50) / 1e6,
            "complete_billed_generation_usd": None,
            "cache_write_reference": "no separately evidenced nonzero cache-write; no added fee estimated",
            "cache_write_field_observed": bool(cache_write_reported),
            "unresolved_transport_cost": bool(reconnects or raw_403),
            "transport_structured_error_events": len(reconnects), "raw_403_endpoint_error_lines": len(raw_403),
            "transport_counts_are_not_distinct_billed_request_counts": True,
            "external_judge_cost_included": False}
    observation = {"schema": SCHEMA, "harness": "Codex", "model": "gpt-6-astra",
        "source_family": row["source_family"], "status": provenance["status"],
        "strict_quality_accepted": None, "strict_acceptance_not_measured": True,
        "native_actions": native, "native_rollout_calls": rollout_calls,
        "action_evidence": {"source": files["codex_events.jsonl"], "full_commands_are_data_only": True},
        "qwen_tool_aliases_assigned": False, "internal_critic_count": None,
        "external_judge": {"kind": "independent_benchmark_evaluation", "status": evaluation["status"],
            "score": evaluation["score"], "judge_model": evaluation["judge_model"],
            "reasoning": evaluation.get("details", {}).get("reasoning"), "source": files["evaluation.json"],
            "candidate_sha256": evaluation["candidate_sha256"], "usage": evaluation.get("details", {}).get("usage")},
        "generation_tokens": totals, "usage_aggregation": "terminal turn.completed only; never sum cumulative rollout snapshots",
        "terminal_turns": turns, "max_single_request": maximum, "cost": cost,
        "transport_error_lines": {"structured": reconnects, "raw_endpoint": raw_403},
        "artifact_hashes": {name: files[name]["sha256"] for name in ("final.svg", "final.png")},
        "teacher_answers_copied_into_observation": False, "causal_repair_success_established": False}
    ledger = {"schema": "codex-terminal-turn-usage-adapter/v1", "source": files["codex_events.jsonl"],
              "aggregation_unit": "terminal turn, not individual API request", "calls": []}
    for turn in turns:
        ledger["calls"].append({"model": "gpt-6-astra", "stage": "codex.recorded_turn_total", "status": "completed",
            "record_kind": "terminal_turn_aggregate", "usage_known": True,
            "request_id": f"indexed-turn:{files['codex_events.jsonl']['sha256']}:{turn['line']}",
            "usage": {"input_tokens": turn["usage"]["input_tokens"], "output_tokens": turn["usage"]["output_tokens"],
                      "cache_read_tokens": turn["usage"].get("cached_input_tokens", 0)}})
    if reconnects or raw_403:
        ledger["calls"].append({"model": None, "stage": "codex.transport_cost_coverage", "status": "unknown",
            "record_kind": "coverage_gap_not_a_confirmed_model_request", "usage_known": False,
            "input_tokens": None, "output_tokens": None, "structured_error_lines": reconnects,
            "raw_endpoint_error_lines": raw_403, "error": "Transport billing and dispatch count are unresolved"})
    return observation, ledger, row


def observations(binding):
    full = derive(binding)[0]
    # Deterministic projection of all cases, independent of score. Full action
    # arguments stay in the hashed native files, not in the teacher prompt.
    result = {key: full[key] for key in ('schema', 'harness', 'model', 'source_family', 'status',
        'strict_quality_accepted', 'strict_acceptance_not_measured', 'qwen_tool_aliases_assigned',
        'internal_critic_count', 'generation_tokens', 'usage_aggregation', 'cost',
        'transport_error_lines', 'artifact_hashes', 'teacher_answers_copied_into_observation',
        'causal_repair_success_established')}
    result['evidence_binding'] = binding
    result['native_actions'] = [{key: action[key] for key in ('line', 'native_type', 'status', 'exit_code',
                                  'lexical_checks_or_renderers', 'command_prefix_60', 'command_suffix_60',
                                  'command_original_chars', 'command_excerpt_truncated', 'output_tail',
                                  'output_original_chars', 'output_excerpt_truncated') if key in action}
                                for action in full['native_actions']]
    result['native_action_count'] = len(full['native_actions'])
    result['rollout_call_summary'] = {'count': len(full['native_rollout_calls']),
        'native_names': sorted({r['native_name'] for r in full['native_rollout_calls']}),
        'requested_tool_references_lexical': sorted({tool for r in full['native_rollout_calls']
                                                    for tool in r['requested_tool_references_lexical']})}
    result['external_judge'] = {key: full['external_judge'][key]
        for key in ('kind', 'status', 'score', 'judge_model', 'reasoning', 'source', 'candidate_sha256')}
    result['external_judge']['usage_retained_in_hashed_source'] = True
    result['max_single_request_input_tokens'] = full['max_single_request']['input_tokens']
    result['projection'] = 'all native completed action rows retained; full commands and raw usage in hash-bound original files'
    return result


def validate_item(item, trace):
    observation, ledger, row = derive(trace["external_execution"])
    if item["task_id"] != row["source_id"] or family(item["source_family"]) != family(row["source_family"]):
        raise ValueError("Codex external source identity mismatch")
    if item["source"] != {key: row["dev_input"][key] for key in ("path", "sha256")}:
        raise ValueError("Codex source must be the indexed DEV input")
    if item["critics"] or item.get("phase_records") or trace.get("events") or trace.get("issues"):
        raise ValueError("Codex evidence cannot invent Qwen tool/critic/phase events")
    if trace.get("strict_quality_accepted") is not None or trace.get("status") != observation["status"]:
        raise ValueError("Codex outcome cannot claim internal strict acceptance")
    if len(item["ledgers"]) != 1 or read(verify(item["ledgers"][0])) != ledger:
        raise ValueError("Codex normalized usage differs from actual terminal events")
    return observation
