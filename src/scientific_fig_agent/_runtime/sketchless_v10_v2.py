"""Isolated native V2: point compatibility and authorized technical checkpoint continuation."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

ENTRY = Path(__file__).with_name("sketchless_v10.py")
V1_SHA256 = "a91989afc965530143ef0bdc2d08cec54026d7e3bf655e4a85358cd68a6b1b0a"
COMPAT = "native-point-format/v2"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


if sha(ENTRY.read_bytes()) != V1_SHA256:
    raise RuntimeError("V2 requires the exact frozen native V1 entry")
spec = importlib.util.spec_from_file_location("native_v2_frozen_v1", ENTRY)
v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)
MODE = v1.MODE


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def put_once(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise v1.VariantCompatibilityError("Compatibility evidence conflict: " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def canonical_points(scene):
    """Only regroup an even flat list of finite numbers into adjacent pairs.

    Preserve numeric values, vertex order, endpoints and all non-points fields.
    Mixed/object/string/odd lists are rejected without guessed coordinates.
    """
    result = deepcopy(scene)
    changes, errors = [], []
    if not isinstance(scene, dict):
        return result, changes, ["SceneSpec must be an object"]
    for index, item in enumerate(result.get("elements", [])):
        if not isinstance(item, dict) or item.get("type") not in {"connector", "polyline", "polygon"}:
            continue
        points = item.get("points")
        minimum = 3 if item["type"] == "polygon" else 2
        path = f"/elements/{index}/points"
        if isinstance(points, list) and all(number(v) for v in points):
            if len(points) % 2 == 0 and len(points) >= minimum * 2:
                pairs = [points[offset:offset + 2] for offset in range(0, len(points), 2)]
                changes.append({"path": path, "element_id": item.get("id"),
                    "before": deepcopy(points), "after": deepcopy(pairs),
                    "operation": "regroup_flat_adjacent_xy_pairs", "coordinates_added": 0,
                    "coordinates_removed": 0, "values_or_order_changed": False})
                item["points"] = pairs
                continue
        if (isinstance(points, list) and len(points) >= minimum
                and all(isinstance(pair, list) and len(pair) == 2 and all(number(v) for v in pair) for pair in points)):
            continue
        errors.append(f"{path} ({item.get('id')}): {item['type']} requires at least {minimum} finite [x,y] pairs; "
                      "only an even flat numeric list has an unambiguous compatibility conversion")
    return result, changes, errors


def record_conversion(run_dir, raw_scene, normalized, changes, errors, *, raw_bytes=None, stage="scene_normalization"):
    if not changes and not errors:
        return
    before = raw_bytes if raw_bytes is not None else encode(raw_scene)
    after = encode(normalized)
    directory = Path(run_dir) / "point_format_compatibility_v2"
    raw_path = directory / (sha(before) + ".raw_scene.json")
    put_once(raw_path, before)
    receipt = {"schema": COMPAT, "v1_entry_sha256": V1_SHA256, "stage": stage,
        "raw_scene": {"path": str(raw_path), "sha256": sha(before),
            "kind": "exact_saved_checkpoint_bytes" if raw_bytes is not None else "structured_tool_proposal_serialization"},
        "normalized_scene_sha256": sha(after), "changes": changes, "validation_errors": errors,
        "scientific_content_changed": False, "coordinates_added": 0, "coordinates_removed": 0,
        "model_calls_added": 0, "revision_incremented_by_compatibility": False}
    put_once(directory / (sha(encode(receipt)) + ".receipt.json"), encode(receipt))


def install_point_compatibility(backend, run_dir):
    original_normalize, original_validate = backend._normalize_scene, backend._validate_scene
    original_render = backend._render_scene
    def normalize(scene):
        # Preserve the original proposal. Existing aliases run first, then only
        # the missing point representation is adapted at this local boundary.
        normalized = original_normalize(scene)
        normalized, changes, errors = canonical_points(normalized)
        record_conversion(run_dir, scene, normalized, changes, errors)
        return normalized
    def validate(scene):
        _, changes, errors = canonical_points(scene)
        if changes:
            errors.append("flat points must pass the V2 normalization boundary before scene validation")
        return [*original_validate(scene), *errors]
    def render(args):
        _, changes, errors = canonical_points(backend.state.scene)
        if changes or errors:
            return {"ok": False, "error_code": "scene_point_format_invalid", "errors": errors or
                    ["scene must be normalized before rendering"], "mutation_attempted": False}
        return original_render(args)
    backend._normalize_scene = normalize
    backend._validate_scene = validate
    backend._render_scene = render


class NativePointCompatHarness(v1.PromptNativeOnlyHarness):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        install_point_compatibility(self.backend, self.run_dir)


def transport_authorization(source, authorization_path):
    if not authorization_path:
        raise v1.VariantCompatibilityError("Transport continuation requires the frozen explicit authorization file")
    authorization = json.loads(Path(authorization_path).read_text())
    campaign = (ENTRY.parent.parent / "native_only").resolve()
    if (authorization.get("schema") != "native_transport_continuation_allowlist/v1"
            or authorization.get("source_owner_closed") is not True
            or Path(authorization.get("source_campaign_root", "")).resolve() != campaign):
        raise v1.VariantCompatibilityError("Invalid closed-campaign transport continuation authorization")
    matches = [entry for entry in authorization.get("entries", [])
        if entry.get("task_id") == source.name and Path(entry.get("source_checkpoint", "")).resolve() == source]
    if len(matches) != 1:
        raise v1.VariantCompatibilityError("Checkpoint is not uniquely listed for this transport continuation")
    entry = matches[0]
    receipt_path = Path(entry["receipt"]["path"]).resolve()
    raw_path = Path(entry["raw_response"]["path"]).resolve()
    if (not receipt_path.is_relative_to(campaign / "receipts") or receipt_path.name != "receipt.json"
            or raw_path.parent != receipt_path.parent or raw_path.name != "response.raw"):
        raise v1.VariantCompatibilityError("Transport evidence must be the original campaign receipt and partial response")
    receipt_bytes, raw_bytes = receipt_path.read_bytes(), raw_path.read_bytes()
    if sha(receipt_bytes) != entry["receipt"]["sha256"] or sha(raw_bytes) != entry["raw_response"]["sha256"]:
        raise v1.VariantCompatibilityError("Transport evidence bytes differ from the frozen authorization")
    receipt = json.loads(receipt_bytes)
    source_plan = json.loads((campaign / "plan.json").read_text())
    elapsed = float(receipt.get("finished_at_epoch", 0)) - float(receipt.get("started_at_epoch", 0))
    if not (receipt.get("case_id") == source.name and receipt.get("arm") == MODE
            and receipt.get("purpose") == "generation" and receipt.get("model") == "qwen3.8-flash"
            and receipt.get("status") == "transport_failed" and receipt.get("http_status") == 200
            and receipt.get("error_type") == "TimeoutError" and receipt.get("usage_known") is False
            and receipt.get("stream_terminal_observed") is False
            and 890 <= elapsed <= 930
            and (receipt.get("source_bindings") or {}).get("plan_identity") == source_plan.get("plan_identity")
            and receipt.get("response_bytes") == len(raw_bytes) and len(raw_bytes) > 0):
        raise v1.VariantCompatibilityError("Evidence does not establish the authorized interrupted-stream transport cause")
    return entry, receipt, receipt_bytes, raw_bytes


def prepare_technical_continuation(output, source, *, kind="point_format", authorization_path=None):
    output, source = Path(output).resolve(), Path(source).resolve()
    source_root = (ENTRY.parent.parent / "native_only" / "runs").resolve()
    if kind not in {"point_format", "transport_deadline"} or source.parent != source_root:
        raise v1.VariantCompatibilityError("Technical continuation kind/source is outside the explicit original campaign")
    if output == source or source in output.parents:
        raise v1.VariantCompatibilityError("Technical continuation requires a separate copy of the original checkpoint")
    if kind == "point_format" and source.name != "craftbench-0166":
        raise v1.VariantCompatibilityError("Point-format continuation is authorized only for Craft0166")
    transport = transport_authorization(source, authorization_path) if kind == "transport_deadline" else None
    original_result = json.loads((source / "v10_result.json").read_text())
    if kind == "point_format" and original_result.get("failure_class") != "local_harness_error":
        raise v1.VariantCompatibilityError("Technical continuation requires the recorded V1 local engineering failure")
    source_outcome = None
    if kind == "transport_deadline":
        outcome_path = source.parent.parent / "outcomes" / (source.name + ".json")
        outcome_bytes = outcome_path.read_bytes()
        outcome = json.loads(outcome_bytes)
        if outcome.get("status") != "engineering_or_transport_review_required" or outcome.get("stop_for_review") is not True:
            raise v1.VariantCompatibilityError("Transport continuation requires a terminal engineering outcome, never a model-quality retry")
        source_outcome = {"path": str(outcome_path), "sha256": sha(outcome_bytes)}
    snapshot = {}
    # Validate the complete copied history/checkpoint before any local write.
    # This includes messages, raw controller evidence and unknown-usage ledgers.
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        target = output / relative
        if not target.is_file() or target.is_symlink() or target.samefile(path):
            raise v1.VariantCompatibilityError("Continuation checkpoint must be an independent copy, not a source link: " + str(relative))
        raw_file = path.read_bytes()
        if target.read_bytes() != raw_file:
            raise v1.VariantCompatibilityError("Continuation must start from the exact unchanged copied checkpoint: " + str(relative))
        snapshot[str(relative)] = sha(raw_file)
    for name in ("scene.json", "figure_contract.json"):
        if (output / name).exists() != (source / name).exists():
            raise v1.VariantCompatibilityError("Continuation cannot invent or replace a committed checkpoint artifact: " + name)
    state = json.loads((output / "agent_state.json").read_text())
    if kind == "point_format" and (state.get("critic_reports") or state.get("preview")):
        raise v1.VariantCompatibilityError("This continuation is only for the unrendered engineering-failed revision")
    raw, normalized = None, None
    if kind == "point_format":
        raw = (output / "scene.json").read_bytes()
        scene = json.loads(raw)
        normalized, changes, errors = canonical_points(scene)
        if errors or not changes:
            raise v1.VariantCompatibilityError("Checkpoint is not the unambiguous flat-point failure: " + "; ".join(errors))
        record_conversion(output, scene, normalized, changes, errors, raw_bytes=raw, stage="copied_checkpoint_technical_continuation")
    retargeted = []
    # Only operational checkpoint path metadata is retargeted. Historical
    # messages, model wires, ledger bytes and the raw scene draft stay exact.
    metadata_fields = {
        "agent_state.json": [("scene_path",), ("preview",)],
        "scene_drafts/native_checkpoint.json": [("scene_draft_path",)],
        "session_memory.json": [
            *(("files_and_artifacts", key) for key in ("contract", "scene", "render", "svg", "pptx")),
            ("current_state", "constraint_ledger", "path"),
            ("current_state", "capability_runtime", "resolutions_path"),
            ("current_state", "v6_routing", "routing_manifest"),
            ("current_state", "v6_routing", "capability_memory", "use_ledger_path"),
            ("current_state", "automatic_asset_preparation", "native_checkpoint", "scene_draft_path")],
    }
    for relative, fields in metadata_fields.items():
        path = output / relative
        if not path.exists():
            continue
        original = path.read_bytes()
        metadata = json.loads(original)
        file_changes = []
        for field in fields:
            owner = metadata
            for key in field[:-1]:
                owner = owner.get(key, {}) if isinstance(owner, dict) else {}
            old = owner.get(field[-1]) if isinstance(owner, dict) else None
            if isinstance(old, str) and Path(old).is_relative_to(source):
                new = str(output / Path(old).relative_to(source))
                owner[field[-1]] = new
                file_changes.append({"field": "/" + "/".join(field), "before": old, "after": new})
        if file_changes:
            preserved = output / "point_format_compatibility_v2" / (sha(original) + ".raw_metadata.json")
            put_once(preserved, original)
            path.write_bytes(encode(metadata))
            retargeted.append({"file": relative, "field_changes": file_changes,
                               "raw_sha256": sha(original), "preserved_raw": str(preserved)})
    transport_evidence = None
    if transport:
        authorized, receipt, receipt_bytes, raw_bytes = transport
        evidence_root = output / "technical_transport_evidence_v2"
        put_once(evidence_root / "receipt.json", receipt_bytes)
        put_once(evidence_root / "response.raw", raw_bytes)
        transport_evidence = {"authorization": {"path": str(Path(authorization_path).resolve()),
            "sha256": sha(Path(authorization_path).read_bytes())}, "source_receipt": authorized["receipt"],
            "source_raw_response": authorized["raw_response"], "physical_request_id": receipt["request_id"],
            "usage_known": False, "unknown_usage_is_not_zero": True,
            "partial_response_executed": False, "preserved_evidence_root": str(evidence_root)}
    binding = {"schema": COMPAT, "continuation_kind": kind, "continuation_source": str(source),
        "source_checkpoint_files_sha256": snapshot,
        "source_scene_sha256": sha(raw) if raw is not None else snapshot.get("scene.json"),
        "source_contract_sha256": snapshot.get("figure_contract.json"),
        "normalized_scene_sha256": sha(encode(normalized)) if normalized is not None else None,
        "same_scientific_revision": state.get("revision"), "transport_evidence": transport_evidence,
        "source_terminal_engineering_outcome": source_outcome,
        "same_rollout": True, "quality_reroll": False, "model_calls_added_by_compatibility": 0,
        "retargeted_checkpoint_path_metadata": retargeted, "historical_conversation_and_usage_unchanged": True}
    receipt_name = "technical_point_continuation_v2.json" if kind == "point_format" else "technical_transport_continuation_v2.json"
    put_once(output / receipt_name, encode(binding))
    if normalized is not None:
        (output / "scene.json").write_bytes(encode(normalized))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--technical-continuation-source", type=Path)
    parser.add_argument("--technical-continuation-kind", choices=("point_format", "transport_deadline"), default="point_format")
    parser.add_argument("--technical-continuation-authorization", type=Path)
    options, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    entry = v1._make_main()
    def prepare(payload, args, output):
        v1.prepare_run(payload, args, output)
        if args.resume:
            if not options.technical_continuation_source:
                raise v1.VariantCompatibilityError("V2 resume requires an explicit failed-checkpoint continuation source")
            prepare_technical_continuation(output, options.technical_continuation_source,
                kind=options.technical_continuation_kind, authorization_path=options.technical_continuation_authorization)
        elif options.technical_continuation_source or options.technical_continuation_authorization or options.technical_continuation_kind != "point_format":
            raise v1.VariantCompatibilityError("Technical continuation source requires --resume")
        put_once(output / "point_format_runtime_v2.json", encode({"schema": COMPAT, "mode": MODE,
            "entry_sha256": sha(Path(__file__).read_bytes()), "v1_entry_sha256": V1_SHA256,
            "prompt_model_policy_changed": False, "compatibility": "flat finite coordinates regrouped only",
            "technical_continuation_kind": options.technical_continuation_kind if args.resume else None}))
    entry.__globals__["prepare_run"] = prepare
    entry.__globals__["SourceFirstBoundedFigureHarness"] = NativePointCompatHarness
    entry()


if __name__ == "__main__":
    main()
