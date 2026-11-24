"""Critic-scoped asset repair. No new route, model choice, or acceptance policy.

New pixels are staged at new paths. The original scene and every old candidate
remain available; only a successful full binding check commits one new revision.
The caller applies the ordinary V10 tracked/bounded repair wrapper.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import shutil

from scientific_fig_agent.automation.contract_drafts import digest
from scientific_fig_agent.automation.visual_asset_identity import validate_asset_identities
from scientific_fig_agent.generation.academic_icon_pool import audit_icon_file, normalize_icon_key


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".repair-", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def scoped_identity_update(contract, region_id, updates=None, remove_ids=None):
    """Explicitly change only identities whose entire membership is in scope."""
    value = deepcopy(contract)
    old = {row["id"]: row for row in value.get("visual_asset_identities", [])}
    updates, remove_ids = updates or [], remove_ids or []
    if (not isinstance(updates, list) or not isinstance(remove_ids, list)
            or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in updates)
            or any(not isinstance(name, str) for name in remove_ids)):
        raise ValueError("identity updates/removals must be explicit declaration/ID lists")
    names = [row["id"] for row in updates]
    if len(set(names)) != len(names) or len(set(remove_ids)) != len(remove_ids) or set(names) & set(remove_ids):
        raise ValueError("identity updates/removals must be unique and disjoint")
    slots = {row["id"]: row for row in value.get("visual_slots", [])}
    # Removed slots still have membership in the original accepted contract.
    prior_slots = {row["id"]: row for row in contract.get("_identity_scope_original_slots", [])}
    scope = {**prior_slots, **slots}
    for name in [*remove_ids, *names]:
        previous = old.get(name)
        if name in remove_ids and previous is None:
            raise ValueError("cannot remove an unknown visual identity: " + name)
        rows = ([previous] if previous else []) + [row for row in updates if row["id"] == name]
        for row in rows:
            if any(scope.get(sid, {}).get("region_id") != region_id for sid in row.get("member_slot_ids", [])):
                raise ValueError("cross-region visual identity is locked: " + name)
    for name in remove_ids:
        old.pop(name)
    old.update({row["id"]: deepcopy(row) for row in updates})
    value["visual_asset_identities"] = list(old.values())
    value.pop("_identity_scope_original_slots", None)
    errors = validate_asset_identities(value)
    if errors:
        raise ValueError("; ".join(errors))
    return value


def repairable_slots(harness):
    state = harness.backend.state
    if not state.scene or not state.critic_reports:
        return []
    critic = state.critic_reports[-1]
    if critic.get("_revision") != state.revision:
        return []
    failures = [row for row in critic.get("failing_regions", []) if isinstance(row, dict)]
    reviews = {row.get("visual_slot_id"): row for row in critic.get("visual_slot_reviews", [])
               if isinstance(row, dict)}
    bound = {row.get("visual_slot_id"): row.get("asset_id") for row in state.scene.get("elements", [])
             if row.get("type") == "image"}
    def explicitly_rejected(slot):
        review = reviews.get(slot["id"], {})
        if review.get("approved_as_local_asset") is True:
            return False  # A bad neighboring icon must not regenerate this approved glyph.
        if (review.get("approved_as_local_asset") is False
                and (not review.get("asset_id") or review["asset_id"] == bound.get(slot["id"]))):
            return True
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(slot["id"]) + r"(?![A-Za-z0-9_])"
        return any(re.search(pattern, str(row.get("repair_scope") or "") + " " + str(row.get("evidence") or ""))
                   for row in failures)
    return [slot["id"] for slot in (state.contract or {}).get("visual_slots", [])
            if slot.get("strategy") == "image2_icon" and explicitly_rejected(slot) and any(
                failure.get("region_id") == slot.get("region_id")
                and (not failure.get("component_ids") or slot.get("component_id") in failure["component_ids"])
                for failure in failures)]


def repair_visual_assets(harness, args):
    state = harness.backend.state
    ids = args.get("visual_slot_ids")
    eligible = repairable_slots(harness)
    if (args.get("revision") != state.revision or not isinstance(ids, list) or not 1 <= len(ids) <= 8
            or any(not isinstance(sid, str) for sid in ids)
            or len(set(ids)) != len(ids) or any(sid not in eligible for sid in ids)):
        return {"ok": False, "error_code": "asset_repair_outside_current_critic", "new_model_calls": 0,
                "revision": state.revision, "eligible_visual_slot_ids": eligible}
    if not harness._model_repair_allowed():
        return {"ok": False, "error_code": "asset_repair_budget_unavailable", "new_model_calls": 0}
    before = deepcopy(state.scene)
    contract = deepcopy(state.contract)
    previous_candidates = deepcopy(harness._load_icon_candidates())
    if harness._slot_binding_errors(before):
        return {"ok": False, "error_code": "asset_repair_original_binding_invalid", "new_model_calls": 0}
    slots = {slot["id"]: slot for slot in contract["visual_slots"]}
    critic = deepcopy(state.critic_reports[-1])
    groups = {}
    for sid in ids:
        slot = slots[sid]
        _, assertion = harness._visual_asset_spec(slot)
        members = assertion["member_slot_ids"] if assertion else [sid]
        # Shared pixels cannot change an unmentioned/unreviewed placement.
        if any(name not in ids or name not in eligible for name in members):
            return {"ok": False, "error_code": "shared_asset_repair_requires_all_critic_members",
                    "new_model_calls": 0, "required_visual_slot_ids": members}
        groups[tuple(sorted(members))] = slot
    bindings = {}
    for sid in ids:
        matches = [row for row in before["elements"] if row.get("visual_slot_id") == sid]
        if len(matches) != 1 or matches[0].get("type") != "image":
            return {"ok": False, "error_code": "asset_repair_requires_exact_existing_image", "new_model_calls": 0}
        path = (harness.run_dir / matches[0]["src"]).resolve()
        if not path.is_relative_to(harness.run_dir.resolve()) or not path.is_file():
            return {"ok": False, "error_code": "asset_repair_original_file_missing", "new_model_calls": 0}
        bindings[sid] = {"asset_id": matches[0]["asset_id"], "src": matches[0]["src"],
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    identity = {"revision": state.revision, "critic_sha256": digest(critic),
                "contract_sha256": digest(contract), "old_assets": bindings}
    txid = digest(identity)
    journal_path = harness.run_dir / "repair_visual_assets_v10.json"
    journal = json.loads(journal_path.read_text()) if journal_path.exists() else {
        "schema": "scifig-critic-asset-repair/v1", "transactions": {}}
    if journal.get("schema") != "scifig-critic-asset-repair/v1" or not isinstance(journal.get("transactions"), dict):
        raise ValueError("Invalid critic asset repair journal")
    base_group_keys = [digest({"critic_sha256": identity["critic_sha256"], "contract_sha256": identity["contract_sha256"],
                              "old_assets": {sid: bindings[sid] for sid in members}}) for members in groups]
    authorizations = getattr(harness, "_completion_asset_quality_authorizations", {})
    recipes = {}
    group_keys = []
    for members, original_key in zip(groups, base_group_keys):
        recipe = authorizations.get(tuple(members))
        if recipe:
            if (recipe.get("original_group_sha256") != original_key
                    or recipe.get("old_assets") != {sid: bindings[sid] for sid in members}
                    or recipe.get("source_outcome") != "completed_bad_quality"
                    or recipe.get("maximum_new_recipes") != 1
                    or not recipe.get("authorization_sha256") or not recipe.get("recipe_text")):
                raise ValueError("Quality-correction recipe is not bound to a known complete bad asset")
            recipes[tuple(members)] = recipe
            group_keys.append(digest({"paid_bad_group": original_key, "quality_recipe": digest(recipe)}))
        else:
            group_keys.append(original_key)
    if recipes:
        identity["quality_recipe_authorizations"] = {"|".join(members): digest(recipe)
                                                     for members, recipe in recipes.items()}
        txid = digest(identity)
    prior_groups, reusable_groups = set(), {}
    for row in journal["transactions"].values():
        if isinstance(row.get("asset_groups"), dict):
            for key, group in row["asset_groups"].items():
                if group.get("status") == "audit_passed":
                    members = group["member_slot_ids"]
                    rows = [candidate for candidate in row.get("new_assets", [])
                            if candidate.get("visual_slot_id") in members]
                    if set(candidate.get("visual_slot_id") for candidate in rows) != set(members):
                        raise ValueError("Completed staged group lost its exact candidate records")
                    for candidate in rows:
                        path = (harness.run_dir / candidate["scene_src"]).resolve()
                        if (not path.is_relative_to(harness.run_dir.resolve()) or not path.is_file()
                                or hashlib.sha256(path.read_bytes()).hexdigest() != group["candidate_sha256"]
                                or not audit_icon_file(path).get("passed")):
                            raise ValueError("Previously paid staged pixels changed; refusing regeneration")
                    reusable_groups[key] = (group, rows)
                elif group.get("status") != "not_started":
                    prior_groups.add(key)
        else:
            # Legacy batch-wide reservations are never silently reopened. A
            # separately authorized, receipt-bound preparation must classify
            # genuinely unattempted groups first.
            prior_groups.update(row.get("asset_attempt_sha256", []))
    if prior_groups.intersection(group_keys):
        return {"ok": False, "error_code": "asset_repair_already_attempted", "new_model_calls": 0,
                "transaction_sha256": txid,
                "previous_status": journal["transactions"].get(txid, {}).get("status", "asset_group_already_attempted")}
    guard = harness._execution_guard_reason()
    if guard:
        return {"ok": False, "error_code": guard, "new_model_calls": 0}
    record = {**identity, "status": "started", "started_at": datetime.now(timezone.utc).isoformat(),
              "new_assets": [], "asset_attempt_sha256": [],
              "asset_groups": {key: {"member_slot_ids": list(members), "status": "not_started",
                                     "new_physical_generation_reserved": False}
                               for members, key in zip(groups, group_keys)},
              "acceptance": "requires_new_render_and_current_critic"}
    # A failed zero-dispatch invocation may reuse the batch shape, but its
    # history is retained under its complete record digest.
    if txid in journal["transactions"]:
        old = journal["transactions"].pop(txid)
        journal["transactions"][digest({"prior_transaction": txid, "record": old})] = old
    journal["transactions"][txid] = record
    atomic_json(journal_path, journal)  # Reserve before any paid generation.
    selected_before = dict(state.selected_assets)
    candidates = deepcopy(previous_candidates)
    scene = deepcopy(before)
    try:
        for (members, slot), group_key in zip(groups.items(), group_keys):
            group_record = record["asset_groups"][group_key]
            if group_key in reusable_groups:
                prior, rows = reusable_groups[group_key]
                group_record.update(deepcopy(prior), reused_paid_candidate=True,
                                    new_physical_generation_reserved=False)
                for row in rows:
                    sid = row["visual_slot_id"]
                    candidates = [old for old in candidates if old.get("visual_slot_id") != sid] + [deepcopy(row)]
                    for element in scene["elements"]:
                        if element.get("visual_slot_id") == sid:
                            element.update(asset_id=row["asset_id"], src=row["scene_src"])
                    record["new_assets"].append(deepcopy(row))
                atomic_json(journal_path, journal)
                continue
            asset, assertion = harness._visual_asset_spec(slot)
            asset_id = "repair_" + digest({"transaction": txid, "members": members})[:24]
            destination = harness.run_dir / "assets" / (asset_id + ".png")
            if destination.exists():
                raise ValueError("Refusing to overwrite a versioned repair asset")
            destination.parent.mkdir(parents=True, exist_ok=True)
            issue_rows = [row for row in critic.get("failing_regions", [])
                          if row.get("region_id") in {slots[sid]["region_id"] for sid in members}]
            concept = (str(asset.get("concept") or "") + ". Keep the accepted scientific identity, family and route. "
                       + "Source family cues: " + str(asset.get("family_style_cues") or "")
                       + ". Current source-conditioned critic requires this correction: "
                       + json.dumps(issue_rows, ensure_ascii=False)
                       + ". Produce only the local glyph on a genuinely transparent background; no checkerboard, "
                       + "opaque tile, readable text or external panel. Preserve the declared source palette; "
                       + "do not introduce a default colored palette.")
            if tuple(members) in recipes:
                concept += ". Explicit one-time quality-correction recipe after a complete bad-quality image: " + recipes[tuple(members)]["recipe_text"]
                group_record["quality_recipe_sha256"] = digest(recipes[tuple(members)])
                group_record["supersedes_paid_bad_group"] = recipes[tuple(members)]["original_group_sha256"]
            # Use the exact existing backend/client/model/replay path. Only the
            # request text and a new destination differ from initial production.
            references = [harness.run_dir / bindings[members[0]]["src"]]
            source = getattr(harness, "sketch", None)
            if source and Path(source).is_file():
                from PIL import Image
                from scientific_fig_agent.automation.sol_figure_agent_v6 import source_bbox_in_pixels
                with Image.open(source).convert("RGBA") as image:
                    bbox = source_bbox_in_pixels(asset.get("reference_crop_bbox"), image.size)
                    if bbox:
                        x, y, w, h = [int(round(v)) for v in bbox]
                        crop_path = destination.with_name(asset_id + "_source.png")
                        image.crop((x, y, x + w, y + h)).save(crop_path)
                        references.insert(0, crop_path)
                    else:
                        references.insert(0, Path(source))
            # Only this group is reserved immediately before invoking the
            # existing bounded client. Later groups remain provably uncalled.
            provider_destination = destination.with_name(asset_id + "_provider.png")
            group_record.update(status="dispatch_started", new_physical_generation_reserved=True,
                                provider_destination=str(provider_destination),
                                started_at=datetime.now(timezone.utc).isoformat())
            record["asset_attempt_sha256"].append(group_key)
            atomic_json(journal_path, journal)
            harness.backend.image_client.generate_image(concept, provider_destination, size="1024x1024",
                reference_paths=references, background="transparent")
            group_record.update(status="response_completed", provider_sha256=hashlib.sha256(provider_destination.read_bytes()).hexdigest(),
                                generation=deepcopy(harness.backend.image_client.last_image_generation))
            atomic_json(journal_path, journal)
            shutil.copyfile(provider_destination, destination)
            harness.backend._clean_icon_background(destination)
            audit = audit_icon_file(destination)
            if not audit.get("passed"):
                from scientific_fig_agent.automation.asset_alpha_recovery import recover_alpha
                alpha_destination = destination.with_name(asset_id + "_alpha.png")
                try:
                    proof = recover_alpha(provider_destination, alpha_destination, allow_checkerboard=True)
                    alpha_audit = audit_icon_file(alpha_destination)
                    if alpha_audit.get("passed"):
                        destination, audit = alpha_destination, alpha_audit
                        group_record["local_alpha_proof"] = proof
                except ValueError as exc:
                    group_record["local_alpha_refused"] = str(exc)
            if not audit.get("passed"):
                group_record.update(status="completed_bad_quality", deterministic_audit=audit)
                atomic_json(journal_path, journal)
                raise ValueError("Repair asset failed unchanged deterministic icon audit: " + str(audit.get("reason")))
            if hashlib.sha256(destination.read_bytes()).hexdigest() in {bindings[sid]["sha256"] for sid in members}:
                raise ValueError("Asset repair returned the identical old pixels")
            for sid in members:
                current = slots[sid]
                row = {"visual_slot_id": sid, "asset_id": asset_id, "family_key": normalize_icon_key(asset.get("family_key")),
                       "variant_key": normalize_icon_key(asset.get("variant_key")), "concept": current.get("concept"),
                       "region_id": current["region_id"], "component_id": current["component_id"],
                       "path": str(destination), "scene_src": "assets/" + destination.name,
                       "status": "generated_candidate", "generated_revision": state.revision + 1,
                       "deterministic_audit": audit, "generation": deepcopy(harness.backend.image_client.last_image_generation),
                       "asset_request_sha256": harness._asset_request_identity(current)[1],
                       "repair_transaction_sha256": txid, "replaces": bindings[sid]}
                row["pool_provenance"] = {"asset_kind": "generated_local_icon", "source_run": str(harness.run_dir),
                    "visual_slot_id": sid, "asset_id": asset_id, "model": harness.backend.image_model,
                    "candidate_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                    "asset_request_sha256": row["asset_request_sha256"],
                    "repair_transaction_sha256": txid, "generation": row["generation"]}
                if assertion:
                    row["asset_identity_assertion"] = harness._visual_asset_spec(current)[1]
                candidates = [old for old in candidates if old.get("visual_slot_id") != sid] + [row]
                for element in scene["elements"]:
                    if element.get("visual_slot_id") == sid:
                        element.update(asset_id=asset_id, src=row["scene_src"])
                record["new_assets"].append(deepcopy(row))
            group_record.update(status="audit_passed", candidate_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                                candidate_path=str(destination), deterministic_audit=audit,
                                completed_at=datetime.now(timezone.utc).isoformat())
            atomic_json(journal_path, journal)
        if state.scene != before or state.contract != contract or digest(state.critic_reports[-1]) != identity["critic_sha256"]:
            raise ValueError("Scientific state changed during asset staging")
        for sid, old in bindings.items():
            if hashlib.sha256((harness.run_dir / old["src"]).read_bytes()).hexdigest() != old["sha256"]:
                raise ValueError("An original asset changed during repair")
        validation = harness.backend._validate_scene(scene)
        if validation:
            raise ValueError("Repair scene validation failed: " + "; ".join(validation[:12]))
        # Full slot validator uses the new durable candidate records. Roll them
        # back on any failed binding/commit; generated files remain evidence.
        record["status"] = "committing"
        atomic_json(journal_path, journal)
        harness._save_icon_candidates(candidates)
        errors = harness._slot_binding_errors(scene)
        if errors:
            raise ValueError("Repair slot binding failed: " + "; ".join(errors))
        atomic_json(harness.run_dir / "scene.json", scene)
        state.scene = scene
        state.revision += 1
        harness.backend._invalidate_render_state()
        for row in record["new_assets"]:
            state.selected_assets[row["asset_id"]] = Path(row["path"])
        record.update(status="completed", revision_after=state.revision,
                      completed_at=datetime.now(timezone.utc).isoformat())
        atomic_json(journal_path, journal)
        return {"ok": True, "revision": state.revision, "transaction_sha256": txid,
                "visual_slot_ids": ids, "requires_new_quality_review": True,
                "routes_changed": False, "old_assets_preserved": True}
    except Exception as exc:
        if state.scene == before:
            harness._save_icon_candidates(previous_candidates)
            state.selected_assets = selected_before
        for group in record["asset_groups"].values():
            if group.get("status") == "dispatch_started":
                group.update(status="failed_or_unknown", error_type=type(exc).__name__,
                             error=str(exc)[:2000], automatic_retry_eligible=False,
                             generation=deepcopy(getattr(harness.backend.image_client, "last_image_generation", {})))
        record.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:2000],
                      automatic_retry_eligible=False, completed_at=datetime.now(timezone.utc).isoformat())
        atomic_json(journal_path, journal)
        # Explicit provider refusals retain their original typed path, with no
        # key/model retry added here; the existing image client owns replay.
        raise
