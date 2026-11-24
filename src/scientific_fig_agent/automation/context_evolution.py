"""Versioned, evidence-bound context evolution for Harness RSI.

Context stores are self-contained snapshots.  They preserve positive,
negative, and inconclusive evidence separately; retrieval is phase and task
conditioned; compilation emits bounded advisory text.  Stores never change
model weights, tools, validation, or promotion gates.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from typing import Any, Iterable, Mapping


SCHEMA = "scifig-context-store/v1"
STATUS = "development_hypothesis"
OPERATIONS = frozenset({"ADD", "SPECIALIZE", "MERGE", "SUPPRESS"})
LIFECYCLES = frozenset({"candidate", "replayable", "useful", "suppressed", "observational"})
MATCH_OPERATORS = frozenset({"eq", "ne", "in", "gte", "lte", "contains"})
MAX_UNITS = 64
MAX_HISTORY = 256
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}$")
_HASH = re.compile(r"^[0-9a-f]{64}$")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def store_hash(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _text(value: Any, field: str, *, limit: int = 600) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{field} must be bounded nonempty text")
    if re.search(r"<\s*(?:script|svg)\b|```|\b(?:exec|eval|__import__)\s*\(", value, re.I):
        raise ValueError(f"{field} contains executable or markup content")
    return value


def _texts(value: Any, field: str, *, maximum: int, empty: bool = False) -> list[str]:
    if not isinstance(value, list) or len(value) > maximum or (not empty and not value):
        raise ValueError(f"{field} must be a bounded list")
    result = [_text(item, field) for item in value]
    if len(set(result)) != len(result):
        raise ValueError(f"{field} contains duplicates")
    return result


def _validate_match(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) > 8:
        raise ValueError("match must be a bounded list")
    result = []
    for item in value:
        if not isinstance(item, Mapping) or set(item) != {"feature", "op", "value"}:
            raise ValueError("each match predicate needs feature, op, and value")
        feature = _text(item["feature"], "match.feature", limit=80)
        op = item["op"]
        expected = item["value"]
        if op not in MATCH_OPERATORS:
            raise ValueError("unsupported match operator")
        if isinstance(expected, (dict, type(None))) or (isinstance(expected, list) and len(expected) > 16):
            raise ValueError("match.value must be a bounded scalar or list")
        if op == "in" and (not isinstance(expected, list) or not expected):
            raise ValueError("in requires a nonempty list")
        if op in {"gte", "lte"} and (isinstance(expected, bool) or not isinstance(expected, (int, float)) or not math.isfinite(expected)):
            raise ValueError("numeric match requires a finite number")
        result.append({"feature": feature, "op": op, "value": copy.deepcopy(expected)})
    return result


def _validate_unit(unit: Any, evidence_ids: set[str]) -> dict[str, Any]:
    fields = {"id", "revision", "phases", "match", "failure_types", "observation",
              "recommended_actions", "avoid_actions", "verification", "stop_conditions",
              "tool_names", "positive_evidence_ids", "negative_evidence_ids",
              "confidence", "lifecycle", "provenance"}
    if not isinstance(unit, Mapping) or set(unit) != fields:
        raise ValueError("invalid context unit fields")
    if not isinstance(unit["id"], str) or not _ID.fullmatch(unit["id"]):
        raise ValueError("invalid context unit id")
    if type(unit["revision"]) is not int or unit["revision"] < 1:
        raise ValueError("context unit revision must be positive")
    from scientific_fig_agent.automation.experience_store import PHASES, TOOLS
    phases = _texts(unit["phases"], "phases", maximum=len(PHASES))
    if not set(phases) <= PHASES:
        raise ValueError("context unit has unsupported phase")
    failure_types = _texts(unit["failure_types"], "failure_types", maximum=16, empty=True)
    tools = _texts(unit["tool_names"], "tool_names", maximum=16, empty=True)
    if not set(tools) <= TOOLS:
        raise ValueError("context unit has unsupported tool")
    positive = _texts(unit["positive_evidence_ids"], "positive_evidence_ids", maximum=300, empty=True)
    negative = _texts(unit["negative_evidence_ids"], "negative_evidence_ids", maximum=300, empty=True)
    if set(positive) & set(negative):
        raise ValueError("one evidence item cannot be both positive and negative")
    if (set(positive) | set(negative)) - evidence_ids:
        raise ValueError("context unit cites unknown evidence")
    confidence = unit["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be in [0,1]")
    if unit["lifecycle"] not in LIFECYCLES:
        raise ValueError("unsupported context lifecycle")
    provenance = unit["provenance"]
    if not isinstance(provenance, Mapping) or set(provenance) != {"origin", "operation", "source_unit_ids"}:
        raise ValueError("invalid context provenance")
    if provenance["operation"] not in OPERATIONS | {"IMPORT"}:
        raise ValueError("invalid provenance operation")
    source_ids = _texts(provenance["source_unit_ids"], "source_unit_ids", maximum=16, empty=True)
    return {**copy.deepcopy(dict(unit)), "phases": phases, "match": _validate_match(unit["match"]),
            "failure_types": failure_types, "observation": _text(unit["observation"], "observation"),
            "recommended_actions": _texts(unit["recommended_actions"], "recommended_actions", maximum=8),
            "avoid_actions": _texts(unit["avoid_actions"], "avoid_actions", maximum=8, empty=True),
            "verification": _texts(unit["verification"], "verification", maximum=6),
            "stop_conditions": _texts(unit["stop_conditions"], "stop_conditions", maximum=6, empty=True),
            "tool_names": tools, "positive_evidence_ids": positive, "negative_evidence_ids": negative,
            "provenance": {"origin": _text(provenance["origin"], "provenance.origin", limit=120),
                           "operation": provenance["operation"], "source_unit_ids": source_ids}}


def validate_store(value: Mapping[str, Any]) -> dict[str, Any]:
    fields = {"schema", "status", "generation", "parent_sha256", "corpus", "units", "history"}
    if not isinstance(value, Mapping) or set(value) != fields or value.get("schema") != SCHEMA:
        raise ValueError("expected context store v1")
    if value["status"] != STATUS:
        raise ValueError("context store is not a development hypothesis")
    if type(value["generation"]) is not int or value["generation"] < 0:
        raise ValueError("invalid context generation")
    parent = value["parent_sha256"]
    if parent is not None and (not isinstance(parent, str) or not _HASH.fullmatch(parent)):
        raise ValueError("parent_sha256 must be a sha256 or null")
    from scientific_fig_agent.automation.experience_store import validate_corpus
    corpus = validate_corpus(value["corpus"])
    evidence_ids = {item["id"] for item in corpus["evidence"]}
    if not isinstance(value["units"], list) or len(value["units"]) > MAX_UNITS:
        raise ValueError("too many context units")
    units = [_validate_unit(unit, evidence_ids) for unit in value["units"]]
    if len({unit["id"] for unit in units}) != len(units):
        raise ValueError("duplicate context unit id")
    history = value["history"]
    if not isinstance(history, list) or len(history) > MAX_HISTORY:
        raise ValueError("invalid context history")
    known = {unit["id"] for unit in units}
    for item in history:
        if not isinstance(item, Mapping) or set(item) != {"operation", "unit_id", "source_unit_ids", "evidence_ids", "reason"}:
            raise ValueError("invalid context history entry")
        if item["operation"] not in OPERATIONS or item["unit_id"] not in known:
            raise ValueError("history references an invalid operation or unit")
        _texts(item["source_unit_ids"], "history.source_unit_ids", maximum=16, empty=True)
        cited = _texts(item["evidence_ids"], "history.evidence_ids", maximum=300, empty=True)
        if set(cited) - evidence_ids:
            raise ValueError("history cites unknown evidence")
        _text(item["reason"], "history.reason")
    return {**copy.deepcopy(dict(value)), "corpus": corpus, "units": units}


def import_packet(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Convert one evidence-backed v2 packet to a generation-zero store."""
    from scientific_fig_agent.automation import experience_store as legacy
    packet = legacy.validate_packet(dict(packet))
    if packet.get("schema") != legacy.SCHEMA or packet["corpus"] is None:
        raise ValueError("only evidence-backed v2 packets can seed context evolution")
    units = []
    by_id = {item["id"]: item for item in packet["corpus"]["evidence"]}
    for rule in packet["rules"]:
        units.append({"id": rule["id"], "revision": 1, "phases": rule["phases"], "match": [],
            "failure_types": rule["failure_types"], "observation": "; ".join(rule["conditions"]),
            "recommended_actions": rule["action_steps"], "avoid_actions": [],
            "verification": rule["validation_criteria"], "stop_conditions": [],
            "tool_names": rule["tool_names"], "positive_evidence_ids": [eid for eid in rule["evidence_ids"] if by_id[eid]["outcome"].get("strict_quality_accepted") is True],
            "negative_evidence_ids": [eid for eid in rule["evidence_ids"] if by_id[eid]["outcome"].get("status") == "failed"], "confidence": min(1.0, rule["support_count"] / 3),
            "lifecycle": rule.get("lifecycle", "replayable"),
            "provenance": {"origin": packet["kind"], "operation": "IMPORT", "source_unit_ids": []}})
    return validate_store({"schema": SCHEMA, "status": STATUS, "generation": 0,
                           "parent_sha256": None, "corpus": packet["corpus"], "units": units, "history": []})


def _merge_corpus(parent: Mapping[str, Any], corpus: Mapping[str, Any]) -> dict[str, Any]:
    from scientific_fig_agent.automation import experience_store as legacy
    left, right = legacy.validate_corpus(parent["corpus"]), legacy.validate_corpus(dict(corpus))
    by_id = {item["id"]: item for item in [*left["evidence"], *right["evidence"]]}
    result = {"schema": legacy.CORPUS_SCHEMA,
              "manifest_sha256": legacy.packet_hash({"parent": left["manifest_sha256"], "new": right["manifest_sha256"]}),
              "evidence": list(by_id.values()),
              "development_families": sorted({legacy.normalize_family(item["source_family"]) for item in by_id.values()})}
    return legacy.validate_corpus(result)


def apply_operations(parent: Mapping[str, Any], corpus: Mapping[str, Any], operations: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Create one immutable next-generation snapshot from bounded operations."""
    current = validate_store(parent)
    if not isinstance(operations, list) or not 1 <= len(operations) <= 16:
        raise ValueError("one evolution step requires 1..16 context operations")
    merged_corpus = _merge_corpus(current, corpus)
    evidence_ids = {item["id"] for item in merged_corpus["evidence"]}
    units = {unit["id"]: copy.deepcopy(unit) for unit in current["units"]}
    history = copy.deepcopy(current["history"])
    for raw in operations:
        if not isinstance(raw, Mapping):
            raise ValueError("context operation must be an object")
        operation = raw.get("operation")
        if operation not in OPERATIONS:
            raise ValueError("unknown context operation")
        reason = _text(raw.get("reason"), "operation.reason")
        cited = _texts(raw.get("evidence_ids", []), "operation.evidence_ids", maximum=300, empty=True)
        if not cited or set(cited) - evidence_ids:
            raise ValueError("context updates require valid new evidence")
        source_ids = _texts(raw.get("source_unit_ids", []), "operation.source_unit_ids", maximum=16, empty=True)
        if set(source_ids) - set(units):
            raise ValueError("context operation cites unknown source units")
        if operation == "SUPPRESS":
            if len(source_ids) != 1 or "unit" in raw:
                raise ValueError("SUPPRESS requires exactly one source unit and no replacement")
            unit = copy.deepcopy(units[source_ids[0]])
            unit.update(revision=unit["revision"] + 1, lifecycle="suppressed",
                        negative_evidence_ids=sorted(set(unit["negative_evidence_ids"]) | set(cited)),
                        provenance={"origin": "context_evolution", "operation": operation, "source_unit_ids": source_ids})
            target_id = unit["id"]
        else:
            unit = _validate_unit(raw.get("unit"), evidence_ids)
            target_id = unit["id"]
            expected_sources = {"ADD": 0, "SPECIALIZE": 1}.get(operation)
            if expected_sources is not None and len(source_ids) != expected_sources:
                raise ValueError(f"{operation} has invalid source unit count")
            if operation == "ADD" and target_id in units:
                raise ValueError("ADD cannot overwrite an existing unit")
            if operation == "SPECIALIZE":
                source = units[source_ids[0]]
                if target_id != source["id"] or unit["revision"] != source["revision"] + 1:
                    raise ValueError("SPECIALIZE must retain id and increment revision")
            if operation == "MERGE":
                if len(source_ids) < 2 or target_id in units:
                    raise ValueError("MERGE requires at least two sources and a new id")
                for source_id in source_ids:
                    source = copy.deepcopy(units[source_id])
                    source.update(revision=source["revision"] + 1, lifecycle="suppressed",
                                  provenance={"origin": "context_evolution", "operation": operation,
                                              "source_unit_ids": source_ids})
                    units[source_id] = source
            if not set(cited) <= set(unit["positive_evidence_ids"]) | set(unit["negative_evidence_ids"]):
                raise ValueError("operation evidence must appear in the resulting unit")
            unit["provenance"] = {"origin": "context_evolution", "operation": operation,
                                  "source_unit_ids": source_ids}
        units[target_id] = unit
        history.append({"operation": operation, "unit_id": target_id, "source_unit_ids": source_ids,
                        "evidence_ids": cited, "reason": reason})
    result = {"schema": SCHEMA, "status": STATUS, "generation": current["generation"] + 1,
              "parent_sha256": store_hash(current), "corpus": merged_corpus,
              "units": sorted(units.values(), key=lambda item: item["id"]), "history": history}
    return validate_store(result)


def _matches(predicate: Mapping[str, Any], features: Mapping[str, Any]) -> bool:
    actual = features.get(predicate["feature"])
    op, expected = predicate["op"], predicate["value"]
    if actual is None:
        return False
    if op == "eq": return actual == expected
    if op == "ne": return actual != expected
    if op == "in": return actual in expected
    if op == "gte": return isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual >= expected
    if op == "lte": return isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual <= expected
    if op == "contains": return expected in actual if isinstance(actual, (str, list, tuple, set)) else False
    return False


def retrieve(store: Mapping[str, Any], *, phase: str, task_features: Mapping[str, Any] | None = None,
             failure_types: Iterable[str] = (), available_tools: Iterable[str] | None = None,
             max_units: int = 8) -> list[dict[str, Any]]:
    value = validate_store(store)
    from scientific_fig_agent.automation.experience_store import PHASES
    if phase not in PHASES or type(max_units) is not int or not 0 <= max_units <= 24:
        return []
    features, failures = dict(task_features or {}), {str(item) for item in failure_types}
    tools = {str(item) for item in available_tools} if available_tools is not None else None
    ranked = []
    for unit in value["units"]:
        if unit["lifecycle"] not in {"replayable", "useful"} or phase not in unit["phases"]:
            continue
        if unit["failure_types"] and not failures.intersection(unit["failure_types"]):
            continue
        if any(not _matches(predicate, features) for predicate in unit["match"]):
            continue
        selected = copy.deepcopy(unit)
        if tools is not None:
            selected["tool_names"] = [name for name in selected["tool_names"] if name in tools]
        score = (4 * len(failures.intersection(unit["failure_types"])) + 2 * len(unit["match"]) +
                 3 * unit["confidence"] + math.log1p(len(unit["positive_evidence_ids"])) -
                 .25 * len(unit["negative_evidence_ids"]))
        ranked.append((score, unit["id"], selected))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in ranked[:max_units]]


def compile_context(store: Mapping[str, Any], *, phase: str, task_features: Mapping[str, Any] | None = None,
                    failure_types: Iterable[str] = (), available_tools: Iterable[str] | None = None,
                    max_chars: int = 6000) -> dict[str, Any]:
    if type(max_chars) is not int or not 0 <= max_chars <= 24000:
        raise ValueError("context budget must be between 0 and 24000 characters")
    selected = retrieve(store, phase=phase, task_features=task_features, failure_types=failure_types,
                        available_tools=available_tools)
    header = "Task-conditioned development experience; apply only when its trigger matches.\n"
    text, kept = "", []
    for unit in selected:
        block = (f"\n[{unit['id']}@{unit['revision']}] Observation: {unit['observation']}\n" +
                 "Do: " + "; ".join(unit["recommended_actions"]) + ".\n" +
                 (("Avoid: " + "; ".join(unit["avoid_actions"]) + ".\n") if unit["avoid_actions"] else "") +
                 "Verify: " + "; ".join(unit["verification"]) + ".\n" +
                 (("Stop when: " + "; ".join(unit["stop_conditions"]) + ".\n") if unit["stop_conditions"] else ""))
        prefix = header if not kept else ""
        if len(text) + len(prefix) + len(block) <= max_chars:
            text += prefix + block
            kept.append(unit)
    return {"text": text, "rule_ids": [unit["id"] for unit in kept],
            "context_unit_ids": [unit["id"] for unit in kept],
            "rule_lifecycles": {unit["id"]: unit["lifecycle"] for unit in kept},
            "rule_tool_names": {unit["id"]: unit["tool_names"] for unit in kept},
            "context_generation": validate_store(store)["generation"]}
