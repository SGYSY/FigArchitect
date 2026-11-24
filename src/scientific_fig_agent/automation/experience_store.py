"""Bounded, evidence-bound authoring experience; never executable model code.

Packets are development hypotheses, not learned weights or accepted policies.
The reader deliberately verifies original evidence files as well as packet hashes.
Copying a packet does not turn a missing/tampered development trace into evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "scientific-figure-experience-packet/v2"
FEEDBACK_PACKET_SCHEMA = "scientific-figure-experience-packet/v3"
CORPUS_SCHEMA = "scientific-figure-experience-corpus/v2"
# Only internal, request-boundary-instrumented phases consume experience.
# Deterministic checks and the independent benchmark judge remain immutable.
PHASES = frozenset({"contract", "assets_and_build", "local_repair", "preflight_content",
                    "reference_selection", "preflight_review", "visual_review"})
TOOLS = frozenset({"inspect_contract", "save_contract", "inspect_scene", "inspect_regions", "search_assets",
                   "inspect_contract_draft", "patch_contract",
                   "generate_icon", "write_scene", "render_scene", "run_diagnostics", "request_visual_critic",
                   "patch_scene", "rebuild_components"})
MAX_RULES = 24
MAX_EVIDENCE = 300
RULE_LIFECYCLES = frozenset({"candidate", "replayable", "useful", "observational"})
_HASH = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,95}$")
_CODE = re.compile(r"<\s*(?:svg|script|image)\b|```|\b(?:exec|eval|__import__)\s*\(|(?:^|\n)\s*(?:import\s|from\s+\S+\s+import\s|def\s|class\s)|\b(?:os\.system|subprocess|rm\s+-rf)\b", re.I)
_OVERRIDE = re.compile(r"\b(?:skip|disable|bypass|ignore|remove)\b.{0,50}\b(?:acceptance|validation|verification|budget|permission|checks|evaluator)\b", re.I)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def packet_hash(packet: dict[str, Any]) -> str:
    """Content hash, independent of JSON whitespace; does not conceal any fields."""
    return hashlib.sha256(canonical_json(packet).encode("utf-8")).hexdigest()


def normalize_family(value: str) -> str:
    normalized = re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", value).casefold()).replace("_", "")
    if not normalized:
        raise ValueError("source_family must have a nonempty canonical identity")
    return normalized


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _marker(path: Path) -> dict[str, str]:
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Evidence is not a file: {path}")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _check_marker(marker: Any) -> None:
    if not isinstance(marker, dict) or set(marker) != {"path", "sha256"}:
        raise ValueError("Evidence marker needs exactly path and sha256")
    if not isinstance(marker["sha256"], str) or not _HASH.fullmatch(marker["sha256"]):
        raise ValueError("Invalid evidence sha256")
    path = Path(marker["path"])
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"Missing evidence file: {path}")
    if _marker(path) != marker:
        raise ValueError(f"Evidence hash/path mismatch: {path}")


def _text(value: Any, field: str, limit: int = 600) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit or _CODE.search(value) or _OVERRIDE.search(value):
        raise ValueError(f"Invalid bounded advisory text: {field}")
    return value


def _list_text(value: Any, field: str, *, max_items: int = 10, limit: int = 600, empty: bool = False) -> list[str]:
    if not isinstance(value, list) or len(value) > max_items or (not empty and not value):
        raise ValueError(f"Invalid bounded list: {field}")
    for item in value:
        _text(item, field, limit)
    if len(set(value)) != len(value):
        raise ValueError(f"Duplicate entries: {field}")
    return value


def _model_observations(markers: list[dict]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str], int] = {}
    seen_requests = set()
    for marker in markers:
        ledger = _read(Path(marker["path"]))
        # sketch_usage.gate_calls already includes its content/review summaries;
        # reading those additional arrays would double count the same requests.
        for call in ledger.get("calls", ledger.get("gate_calls", [])):
            request_id = call.get("request_id")
            if request_id and request_id in seen_requests:
                continue
            if request_id:
                seen_requests.add(request_id)
            model = call.get("model")
            stage = call.get("stage", "unknown")
            if isinstance(model, str) and model:
                key = (model, str(stage))
                counts[key] = counts.get(key, 0) + 1
    return [{"model": model, "stage": stage, "calls": n} for (model, stage), n in sorted(counts.items())]


def _failure_types(critic: dict[str, Any]) -> list[str]:
    return sorted({str(f) for region in critic.get("failing_regions", [])
                   for f in region.get("failure_types", []) if isinstance(f, str)})


def _observations(trace: dict, critic_markers: list[dict], phase_markers=()) -> dict:
    critics = [_read(Path(marker["path"])) for marker in critic_markers]
    first = _failure_types(critics[0]) if critics else sorted(trace.get("issues", {}).keys())
    last = _failure_types(critics[-1]) if critics else first
    # Disappearance from a later critic is an observation, not proof that a tool caused it.
    resolved = sorted(set(first) - set(last)) if len(critics) > 1 else []
    events = trace.get("events", [])
    used = sorted({event["tool"] for event in events if event.get("tool") in TOOLS})
    repair_hints = []
    for critic in critics:
        for region in critic.get("failing_regions", []):
            hint = {"failure_types": region.get("failure_types", [])[:12],
                    "reported_evidence": str(region.get("evidence", ""))[:350],
                    "suggested_repair": str(region.get("repair_scope", ""))[:350]}
            if hint not in repair_hints and len(repair_hints) < 16:
                repair_hints.append(hint)
    result = {"initial_failure_types": first, "final_failure_types": last,
            "no_longer_reported": resolved, "observed_tools": used,
            "tool_sequence": [event["tool"] for event in events if event.get("tool") in TOOLS][:80],
            "critic_repair_suggestions": repair_hints,
            "critic_count": len(critics),
            "score_before": critics[0].get("score") if critics else None,
            "score_after": critics[-1].get("score") if critics else None,
            "causal_repair_success_established": False}
    # Additive, versioned evidence: legacy packets keep their original observations.
    # A failed contract can precede every visual critic; do not lose its diagnostics.
    if "tool_failure_evidence" in trace:
        result["tool_failure_evidence"] = copy.deepcopy(trace["tool_failure_evidence"])
        result["observed_tool_failure_types"] = sorted(
            trace["tool_failure_evidence"].get("code_call_counts", {}))
    if phase_markers:
        records = [_read(Path(marker["path"])) for marker in phase_markers]
        observed = [record for record in records if record.get("event") == "observation"]
        result["phase_observations"] = [{key: record.get(key) for key in
            ("phase", "stage", "model", "status", "request_sha256", "usage_known", "usage", "observations")}
            for record in observed[:80]]
        result["phase_requests"] = [{key: record.get(key) for key in
            ("phase", "model", "request_sha256", "experience_sha256", "rule_ids", "guidance_sha256", "injected")}
            for record in records if record.get("event") == "request"][:80]
    if 'external_execution' in trace:
        from scientific_fig_agent.automation.evolution_codex_evidence import observations
        result['external_execution'] = observations(trace['external_execution'])
    return result


def _evidence_id(item: dict) -> str:
    keys = ("task_id", "source_family", "split", "trace", "source", "ledgers", "critics")
    keys = (*keys, "phase_records") if "phase_records" in item else keys
    return "ev-" + packet_hash({key: item[key] for key in keys})[:24]


def _validate_evidence(item: Any) -> None:
    fields = {"id", "task_id", "source_family", "split", "trace", "source", "ledgers", "critics", "models", "outcome", "observations"}
    if not isinstance(item, dict) or set(item) not in (fields, fields | {"phase_records"}):
        raise ValueError("Invalid evidence fields")
    _text(item["task_id"], "task_id", 200)
    _text(item["source_family"], "source_family", 200)
    normalize_family(item["source_family"])
    if item["split"] != "dev":
        raise ValueError("Only explicit development evidence is allowed")
    _check_marker(item["trace"])
    _check_marker(item["source"])
    for kind in ("ledgers", "critics"):
        if not isinstance(item[kind], list) or len(item[kind]) > 100:
            raise ValueError(f"Invalid {kind} markers")
        paths = []
        for marker in item[kind]:
            _check_marker(marker)
            paths.append(marker["path"])
        if len(set(paths)) != len(paths):
            raise ValueError(f"Duplicate {kind} provenance")
    phase_markers = item.get("phase_records", [])
    if not isinstance(phase_markers, list) or len(phase_markers) > 300:
        raise ValueError("Invalid bounded phase provenance")
    if len({marker.get("path") for marker in phase_markers}) != len(phase_markers):
        raise ValueError("Duplicate phase provenance")
    for marker in phase_markers:
        _check_marker(marker)
        record = _read(Path(marker["path"]))
        if record.get("schema") != "scifig-phase-experience/v1" or record.get("phase") not in PHASES:
            raise ValueError("Invalid internal phase evidence")
    trace = _read(Path(item["trace"]["path"]))
    if 'external_execution' in trace:
        from scientific_fig_agent.automation.evolution_codex_evidence import validate_item
        validate_item(item, trace)
    task = trace.get("task", {})
    if not isinstance(task, dict) or task.get("id") != item["task_id"] or task.get("split") != "dev":
        raise ValueError("Trace task identity/split does not match manifest")
    if normalize_family(str(task.get("source_family") or task.get("group") or "")) != normalize_family(item["source_family"]):
        raise ValueError("Trace source family does not match manifest")
    if item["outcome"] != {"status": trace.get("status", "unknown"),
                           "strict_quality_accepted": trace.get("strict_quality_accepted") is True}:
        raise ValueError("Outcome cannot exceed observed trace status")
    if item["models"] != _model_observations(item["ledgers"]):
        raise ValueError("Model provenance must match actual call ledgers")
    if item["observations"] != _observations(trace, item["critics"], phase_markers):
        raise ValueError("Observations do not match trace/critic evidence")
    if item["id"] != _evidence_id(item):
        raise ValueError("Evidence ID mismatch")


def prepare_corpus(manifest: Path | dict[str, Any]) -> dict[str, Any]:
    """Bind an explicit dev-run manifest to its files without calling any model.

    Input: {runs: [{task_id, source_family, split: dev, run_dir,
                   trace_path?: ..., source_path?: ...}]}.
    A trace must declare the same task/family/split. Legacy runs need a truthful
    execution_trace.json prepared by the experiment runner before admission.
    """
    root = manifest.resolve().parent if isinstance(manifest, Path) else Path.cwd()
    supplied = _read(manifest) if isinstance(manifest, Path) else copy.deepcopy(manifest)
    runs = supplied.get("runs")
    if not isinstance(runs, list) or not 1 <= len(runs) <= MAX_EVIDENCE:
        raise ValueError("Manifest must contain 1..300 explicit runs")
    evidence, seen, task_families, source_families = [], set(), {}, {}
    for run in runs:
        if run.get("split") != "dev" or not run.get("task_id") or not run.get("source_family"):
            raise ValueError("Manifest run needs explicit task_id, source_family and dev split")
        directory = Path(run["run_dir"])
        directory = (root / directory).resolve() if not directory.is_absolute() else directory.resolve()
        def locate(key: str, default: str) -> Path:
            value = Path(run.get(key, default))
            return (directory / value).resolve() if not value.is_absolute() else value.resolve()
        trace_marker = _marker(locate("trace_path", "execution_trace.json"))
        # Content/reference failures may precede any image. Retain their actual
        # immutable task input as source evidence rather than excluding failures
        # or fabricating a source sketch for the teacher.
        default_source = "source_sketch.png" if (directory / "source_sketch.png").is_file() else "input.json"
        source_marker = _marker(locate("source_path", default_source))
        if run.get("trace_sha256") and run["trace_sha256"] != trace_marker["sha256"]:
            raise ValueError("Frozen manifest trace hash mismatch")
        if run.get("source_sha256") and run["source_sha256"] != source_marker["sha256"]:
            raise ValueError("Frozen manifest source hash mismatch")
        trace = _read(Path(trace_marker["path"]))
        family = normalize_family(run["source_family"])
        if run["task_id"] in task_families and task_families[run["task_id"]] != family:
            raise ValueError("Same task assigned to different source families")
        if source_marker["sha256"] in source_families and source_families[source_marker["sha256"]] != family:
            raise ValueError("Identical source assigned to different source families")
        task_families[run["task_id"]] = family
        source_families[source_marker["sha256"]] = family
        ledger_markers = [_marker(path) for path in sorted(directory.glob("model_usage*.json"))]
        preflight = directory / "sketch_preflight"
        ledger_markers.extend(_marker(path) for path in sorted(preflight.glob("model_usage*.json")))
        if ((preflight / "sketch_usage.json").is_file() and
            not (directory / "model_usage_preflight.json").is_file() and
            not (preflight / "model_usage_preflight.json").is_file()):
            ledger_markers.append(_marker(preflight / "sketch_usage.json"))
        if not ledger_markers:
            raise ValueError("Development run is missing actual model usage ledger files")
        critics = [_marker(path) for path in sorted(directory.glob("source_critic_r*.json"),
                                                   key=lambda p: (int(re.search(r"_r(\d+)", p.name).group(1)), p.name))]
        item = {"task_id": run["task_id"], "source_family": run["source_family"], "split": "dev",
                "trace": trace_marker, "source": source_marker, "ledgers": ledger_markers, "critics": critics,
                "models": _model_observations(ledger_markers),
                "outcome": {"status": trace.get("status", "unknown"), "strict_quality_accepted": trace.get("strict_quality_accepted") is True},
                "observations": _observations(trace, critics)}
        phase_paths = sorted({*directory.glob("phase_experience/*.json"),
                              *preflight.glob("phase_experience/*.json")})
        if phase_paths:
            item["phase_records"] = [_marker(path) for path in phase_paths]
            item["observations"] = _observations(trace, critics, item["phase_records"])
        item["id"] = _evidence_id(item)
        _validate_evidence(item)
        # The same trace cannot inflate support when listed more than once.
        if trace_marker["sha256"] not in seen:
            evidence.append(item)
            seen.add(trace_marker["sha256"])
    return {"schema": CORPUS_SCHEMA, "manifest_sha256": packet_hash(supplied), "evidence": evidence,
            "development_families": sorted({normalize_family(x["source_family"]) for x in evidence})}


def validate_corpus(corpus: dict[str, Any]) -> dict[str, Any]:
    if set(corpus) != {"schema", "manifest_sha256", "evidence", "development_families"} or corpus["schema"] != CORPUS_SCHEMA:
        raise ValueError("Invalid corpus schema/fields")
    if not isinstance(corpus["manifest_sha256"], str) or not _HASH.fullmatch(corpus["manifest_sha256"]):
        raise ValueError("Invalid manifest hash")
    if not isinstance(corpus["evidence"], list) or not 1 <= len(corpus["evidence"]) <= MAX_EVIDENCE:
        raise ValueError("Invalid evidence corpus size")
    for item in corpus["evidence"]:
        _validate_evidence(item)
    if len({item["id"] for item in corpus["evidence"]}) != len(corpus["evidence"]):
        raise ValueError("Duplicate evidence")
    groups = sorted({normalize_family(item["source_family"]) for item in corpus["evidence"]})
    if corpus["development_families"] != groups:
        raise ValueError("Development family provenance mismatch")
    tasks, sources = {}, {}
    for item in corpus["evidence"]:
        family = normalize_family(item["source_family"])
        for mapping, key in ((tasks, item["task_id"]), (sources, item["source"]["sha256"])):
            if key in mapping and mapping[key] != family:
                raise ValueError("Conflicting task/source family identity")
            mapping[key] = family
    return copy.deepcopy(corpus)


def validate_packet(packet: dict[str, Any]) -> dict[str, Any]:
    from scientific_fig_agent.automation.context_evolution import SCHEMA as CONTEXT_SCHEMA, validate_store
    if isinstance(packet, dict) and packet.get("schema") == CONTEXT_SCHEMA:
        return validate_store(packet)
    if isinstance(packet, dict) and packet.get("schema") == FEEDBACK_PACKET_SCHEMA:
        return _validate_feedback_packet(packet)
    fields = {"schema", "kind", "status", "corpus", "rules", "generation"}
    if not isinstance(packet, dict) or set(packet) != fields or packet.get("schema") != SCHEMA:
        raise ValueError("Expected bounded experience packet v2")
    if packet["kind"] not in {"evidence_template", "teacher_reflection", "generic_control"}:
        raise ValueError("Unknown experience kind")
    if packet["status"] != "development_hypothesis":
        raise ValueError("Experience is not independently promoted policy")
    corpus = packet["corpus"]
    if packet["kind"] == "generic_control":
        if corpus is not None:
            raise ValueError("Generic control must not claim development evidence")
        by_id = {}
    else:
        validate_corpus(corpus)
        by_id = {item["id"]: item for item in corpus["evidence"]}
    if not isinstance(packet["rules"], list) or len(packet["rules"]) > MAX_RULES:
        raise ValueError("Too many rules")
    ids = set()
    rule_fields = {"id", "phases", "failure_types", "conditions", "action_steps", "tool_names", "validation_criteria",
                   "evidence_ids", "support_count", "supporting_families", "status", "origin"}
    rule_fields_v2 = rule_fields | {"lifecycle"}
    for rule in packet["rules"]:
        if not isinstance(rule, dict) or set(rule) not in (rule_fields, rule_fields_v2):
            raise ValueError("Invalid rule fields")
        if not isinstance(rule["id"], str) or not _ID.fullmatch(rule["id"]) or rule["id"] in ids:
            raise ValueError("Invalid/duplicate rule id")
        ids.add(rule["id"])
        if rule["status"] != "hypothesis" or rule["origin"] != packet["kind"]:
            raise ValueError("Rules must remain honestly labeled hypotheses")
        lifecycle = rule.get("lifecycle", "replayable")
        if lifecycle not in RULE_LIFECYCLES:
            raise ValueError("Rule lifecycle must be candidate, replayable, useful or observational")
        for field, maximum in (("phases", len(PHASES)), ("failure_types", 12), ("conditions", 5), ("action_steps", 8),
                               ("tool_names", 10), ("validation_criteria", 5), ("evidence_ids", MAX_EVIDENCE), ("supporting_families", MAX_EVIDENCE)):
            _list_text(rule[field], field, max_items=maximum, empty=field in {"failure_types", "tool_names", "evidence_ids", "supporting_families"})
        if not set(rule["phases"]) <= PHASES or not set(rule["tool_names"]) <= TOOLS:
            raise ValueError("Rule has unsupported phase/tool")
        if set(rule["evidence_ids"]) - set(by_id):
            raise ValueError("Rule cites unknown evidence IDs")
        families = sorted({normalize_family(by_id[eid]["source_family"]) for eid in rule["evidence_ids"]})
        if type(rule["support_count"]) is not int or rule["support_count"] != len(families) or rule["supporting_families"] != families:
            raise ValueError("Rule support must count distinct source families")
        if packet["kind"] != "generic_control" and not rule["evidence_ids"]:
            raise ValueError("Evidence-backed rule must cite its sources")
        if packet["kind"] != "generic_control":
            external_controller_phases = set(rule["phases"]) - {"contract", "assets_and_build", "local_repair"}
            observed_phases = {item["phase"] for eid in rule["evidence_ids"]
                               for item in by_id[eid]["observations"].get("phase_observations", [])}
            if not external_controller_phases <= observed_phases:
                raise ValueError("New-phase advice needs matching recorded phase evidence")
        # Generic-control packets are explicitly used for preregistered
        # ablations. They carry no corpus, but may still declare bounded
        # failure-type selectors so the runtime can conditionally serve the
        # control rule on an observed critic/tool failure. Evidence-backed
        # packets retain the stronger provenance check below.
        if packet["kind"] != "generic_control":
            observed_failures = {failure for eid in rule["evidence_ids"] for field in ("initial_failure_types", "final_failure_types")
                                 for failure in by_id[eid]["observations"][field]}
            observed_failures.update(failure for eid in rule["evidence_ids"]
                for failure in by_id[eid]["observations"].get("observed_tool_failure_types", []))
            observed_failures.update(failure for eid in rule["evidence_ids"]
                for phase in by_id[eid]["observations"].get("phase_observations", [])
                for failure in (phase.get("observations") or {}).get("failure_types", []))
            if rule["failure_types"] and not set(rule["failure_types"]) <= observed_failures:
                raise ValueError("Rule failure types were not observed in cited evidence")
    generation = packet["generation"]
    if not isinstance(generation, dict) or generation.get("method") != packet["kind"]:
        raise ValueError("Invalid generation provenance")
    if packet["kind"] == "teacher_reflection":
        if set(generation) != {"method", "requested_model", "response_model", "record"}:
            raise ValueError("Teacher reflection needs model and call provenance")
        _check_marker(generation["record"])
        record = _read(Path(generation["record"]["path"]))
        if record.get("status") != "completed" or record.get("corpus_sha256") != packet_hash(corpus):
            raise ValueError("Teacher call does not bind this corpus")
        if record.get("requested_model") != generation["requested_model"] or record.get("response_model") != generation["response_model"]:
            raise ValueError("Teacher call model provenance mismatch")
        if record.get("response") != {"rules": packet["rules"]}:
            raise ValueError("Teacher packet rules do not match recorded response")
    elif generation != {"method": packet["kind"], "api_calls": 0, "teacher_model": None}:
        raise ValueError("Offline templates cannot claim teacher model generation")
    return copy.deepcopy(packet)


def _validate_feedback_packet(packet: dict[str, Any]) -> dict[str, Any]:
    """Bind a learned executable control revision to its retained parent/evidence.

    V2 remains byte-compatible. A wrapper cannot invent teacher provenance or
    silently alter parent advice; a completed proposer receipt owns the delta.
    """
    fields = {"schema", "kind", "status", "base_packet", "execution_control", "feedback", "proposal"}
    if set(packet) != fields or packet["kind"] != "feedback_policy" or packet["status"] != "development_hypothesis":
        raise ValueError("Invalid feedback-policy packet")
    if not isinstance(packet["base_packet"], dict) or packet["base_packet"].get("schema") not in {SCHEMA, FEEDBACK_PACKET_SCHEMA}:
        raise ValueError("Feedback packet must wrap one validated v2 or v3 incumbent")
    validate_packet(packet["base_packet"])
    from scientific_fig_agent.automation.experience_control import validate_execution_control
    validate_execution_control(packet["execution_control"])
    for key in ("feedback", "proposal"):
        _check_marker(packet[key])
    feedback = _read(Path(packet["feedback"]["path"]))
    proposal = _read(Path(packet["proposal"]["path"]))
    from scientific_fig_agent.automation.experience_feedback import SCHEMA as FS, validate_proposal
    if feedback.get("schema") != FS or feedback.get("development_reuse") is not True:
        raise ValueError("A declared development feedback corpus is required")
    if proposal.get("status") != "completed" or proposal.get("feedback_sha256") != packet_hash(feedback):
        raise ValueError("Proposer receipt does not bind development feedback")
    request = proposal.get("request", {})
    if packet_hash(request) != proposal.get("request_sha256"):
        raise ValueError("Proposer request identity changed")
    if request.get("parent_packet_sha256") != packet_hash(packet["base_packet"]) or request.get("parent_arm") != feedback.get("incumbent"):
        raise ValueError("Control candidate changed its retained incumbent")
    if proposal.get("requested_model") != proposal.get("response_model"):
        raise ValueError("Control proposer changed model identity")
    response = validate_proposal(proposal["response"], feedback)
    if response["decision"] != "propose":
        raise ValueError("A no-change decision cannot publish new controls")
    expected = {"schema": "scifig-execution-control/v1", "phase": "local_repair", **response["controls"]}
    if packet["execution_control"] != expected:
        raise ValueError("Executable controls differ from recorded proposal")
    return copy.deepcopy(packet)


def load_packet(path: str | Path, expected_sha256: str | None = None, allow_legacy: bool = False) -> dict[str, Any]:
    packet = _read(Path(path))
    if expected_sha256 and packet_hash(packet) != expected_sha256:
        raise ValueError("Experience packet SHA256 mismatch")
    if allow_legacy and packet.get("schema") == "scientific-figure-experience-packet/v1":
        return packet
    return validate_packet(packet)


def _immutable_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    except FileExistsError:
        if _read(path) != value:
            raise ValueError(f"Refusing to overwrite immutable artifact: {path}")


def snapshot_packet(source: str | Path, run_dir: str | Path, expected_sha256: str | None = None,
                    allow_legacy: bool = False) -> dict[str, str]:
    packet = load_packet(source, expected_sha256=expected_sha256, allow_legacy=allow_legacy)
    digest = packet_hash(packet)
    destination = Path(run_dir).resolve() / "experience" / f"packet-{digest}.json"
    _immutable_json(destination, packet)
    # Verify existing files too; a previous snapshot cannot silently change.
    load_packet(destination, expected_sha256=digest, allow_legacy=allow_legacy)
    return {"path": str(destination), "sha256": digest,
            "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(), "schema": packet["schema"]}


def assert_heldout_exclusion(packet: dict, *, task_id: str | None = None, source_family: str | None = None,
                             source_sha256: str | None = None) -> None:
    validate_packet(packet)
    if not any((task_id, source_family, source_sha256)):
        raise ValueError("Heldout check requires task or source identity")
    from scientific_fig_agent.automation.context_evolution import SCHEMA as CONTEXT_SCHEMA
    if packet.get("schema") == CONTEXT_SCHEMA:
        for item in packet["corpus"]["evidence"]:
            if ((task_id and task_id == item["task_id"]) or
                (source_family and normalize_family(source_family) == normalize_family(item["source_family"])) or
                (source_sha256 and source_sha256 == item["source"]["sha256"])):
                raise ValueError("Heldout task/source family overlaps context evolution evidence")
        return
    if packet.get("schema") == FEEDBACK_PACKET_SCHEMA:
        assert_heldout_exclusion(packet["base_packet"], task_id=task_id,
                                source_family=source_family, source_sha256=source_sha256)
        feedback = _read(Path(packet["feedback"]["path"]))
        for item in feedback["tasks"]:
            if ((task_id and task_id == item["task_id"]) or
                (source_family and normalize_family(source_family) == normalize_family(item["source_family"])) or
                (source_sha256 and source_sha256 in item.get("source_hashes", []))):
                raise ValueError("Heldout task/source overlaps outer-loop feedback")
        return
    if packet["corpus"] is None:
        return
    for item in packet["corpus"]["evidence"]:
        if ((task_id and task_id == item["task_id"]) or
            (source_family and normalize_family(source_family) == normalize_family(item["source_family"])) or
            (source_sha256 and source_sha256 == item["source"]["sha256"])):
            raise ValueError("Heldout task/source family overlaps experience induction evidence")


def render_guidance(packet: dict[str, Any], phase: str, failure_types=(), max_chars: int = 6000,
                    available_tools: Iterable[str] | None = None,
                    task_features: dict[str, Any] | None = None) -> dict[str, Any]:
    """Select whole relevant rules; never cut JSON, steps, or a rule mid-sentence."""
    validate_packet(packet)
    from scientific_fig_agent.automation.context_evolution import SCHEMA as CONTEXT_SCHEMA, compile_context
    if packet.get("schema") == CONTEXT_SCHEMA:
        return compile_context(packet, phase=phase, task_features=task_features,
                               failure_types=failure_types, available_tools=available_tools,
                               max_chars=max_chars)
    if packet.get("schema") == FEEDBACK_PACKET_SCHEMA:
        # Actual control enforcement is at the tool boundary. The prompt keeps
        # incumbent advice, so a control revision is not confused with a new
        # hand-written set of tips.
        result = render_guidance(packet["base_packet"], phase, failure_types=failure_types,
                                 max_chars=max_chars, available_tools=available_tools)
        result["execution_control"] = copy.deepcopy(packet["execution_control"])
        result["parent_packet_sha256"] = packet_hash(packet["base_packet"])
        return result
    if phase not in PHASES:
        return {"text": "", "rule_ids": []}
    if type(max_chars) is not int or not 0 <= max_chars <= 24000:
        raise ValueError("Guidance character budget must be between 0 and 24000")
    requested = set(failure_types)
    available = ({str(name) for name in available_tools}
                 if available_tools is not None else None)
    # Candidate rules are retained for analysis but never served online.  Old
    # packets without a lifecycle field were already executable hypotheses, so
    # they are treated as replayable for backward compatibility.
    candidates = [r for r in packet["rules"] if r.get("lifecycle", "replayable") in {"replayable", "useful"}
                  and phase in r["phases"] and
                  # Failure-specific rules require an observed trigger.  A
                  # phase with no critic failures only receives explicitly
                  # generic rules (failure_types=[]).
                  ((not r["failure_types"] if not requested else
                    (not r["failure_types"] or requested.intersection(r["failure_types"]))))]
    candidates.sort(key=lambda r: (-len(requested.intersection(r["failure_types"])), -r["support_count"], r["id"]))
    header = ("Development experience hypotheses. Apply only when conditions match; existing source, tool permissions, "
              "budget, validation and acceptance requirements remain authoritative.\n")
    text, selected = "", []
    for rule in candidates:
        tool_names = list(rule.get("tool_names", []))
        if available is not None:
            tool_names = [name for name in tool_names if name in available]
        block = (f"\n[{rule['id']}] Applies when: {'; '.join(rule['conditions'])}.\n" +
                 "\n".join(f"{i}. {step}" for i, step in enumerate(rule["action_steps"], 1)) +
                 f"\nValidate: {'; '.join(rule['validation_criteria'])}.\n" +
                 (f"Available tools observed in induction: {', '.join(tool_names)}.\n" if tool_names else ""))
        prefix = header if not selected else ""
        if len(text) + len(prefix) + len(block) <= max_chars:
            text += prefix + block
            selected.append(rule["id"])
    if not selected:
        return {"text": "", "rule_ids": []}
    selected_rules = [r for r in candidates if r["id"] in selected]
    return {"text": text, "rule_ids": selected,
            "rule_lifecycles": {r["id"]: r.get("lifecycle", "replayable") for r in selected_rules},
            "rule_tool_names": {r["id"]: ([name for name in r.get("tool_names", []) if available is None or name in available])
                                for r in selected_rules}}
