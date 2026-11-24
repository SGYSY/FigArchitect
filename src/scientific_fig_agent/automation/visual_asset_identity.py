"""Explicit, asserted visual identities are separate from scene placements.

No semantic inference or provider calls happen here. Assertions remain visible
to the source critic; sharing an asset does not establish scientific correctness.
"""
from copy import deepcopy


REQUEST_FIELDS = ("strategy", "category", "concept", "family_key", "variant_key",
                  "family_style_cues", "reference_crop_bbox")
COMPATIBILITY_FIELDS = ("strategy", "category", "family_key", "variant_key", "family_style_cues",
                        "read_unit", "encoding_mode", "human_authoring_route")
ASSERTION_FIELDS = ("scientific_identity", "shared_appearance_basis", "source_compatibility_basis")


def validate_asset_identities(contract):
    declarations = contract.get("visual_asset_identities", [])
    if not isinstance(declarations, list) or len(declarations) > 64:
        return ["visual_asset_identities requires at most64 explicit declarations"]
    slots = {slot.get("id"): slot for slot in contract.get("visual_slots", [])
             if isinstance(slot, dict) and isinstance(slot.get("id"), str)}
    identities, members, errors = {}, {}, []
    allowed = {"id", "canonical_slot_id", "member_slot_ids", *ASSERTION_FIELDS}
    for index, row in enumerate(declarations):
        prefix = f"visual_asset_identities[{index}]"
        if not isinstance(row, dict) or set(row) != allowed:
            errors.append(prefix + " requires exactly id, canonical_slot_id, member_slot_ids and explicit scientific/style/source bases")
            continue
        identity = row.get("id")
        if not isinstance(identity, str) or not identity.strip() or len(identity) > 128 or identity in identities:
            errors.append(prefix + " requires a unique nonempty bounded id")
            continue
        identities[identity] = row
        for field in ASSERTION_FIELDS:
            if not isinstance(row.get(field), str) or not 12 <= len(row[field].strip()) <= 2000:
                errors.append(prefix + f" requires explicit bounded {field}; this is an assertion, not verified quality")
        names = row.get("member_slot_ids")
        if (not isinstance(names, list) or not 1 <= len(names) <= 64
                or any(not isinstance(name, str) for name in names) or len(set(names)) != len(names)):
            errors.append(prefix + " requires1–64 unique member_slot_ids")
            continue
        canonical_id = row.get("canonical_slot_id")
        canonical = slots.get(canonical_id) if isinstance(canonical_id, str) else None
        if canonical is None or canonical_id not in names:
            errors.append(prefix + " canonical_slot_id must be a declared existing member")
            continue
        for name in names:
            member = slots.get(name)
            if member is None:
                errors.append(prefix + f" references unknown placement {name!r}")
                continue
            if name in members:
                errors.append(prefix + f" placement {name!r} cannot have multiple identities")
            members[name] = identity
            if member.get("asset_identity_ref") != identity:
                errors.append(prefix + f" placement {name!r} must explicitly reference this identity")
            if member.get("strategy") != "image2_icon":
                errors.append(prefix + f" placement {name!r} must already declare image2_icon; identity cannot reroute native/source media")
            for field in COMPATIBILITY_FIELDS:
                if member.get(field) != canonical.get(field):
                    errors.append(prefix + f" placement {name!r} has incompatible {field}")
    for name, slot in slots.items():
        ref = slot.get("asset_identity_ref")
        if ref is not None and (not isinstance(ref, str) or ref not in identities or members.get(name) != ref):
            errors.append(f"visual slot {name!r} asset_identity_ref lacks an exact declaration/member binding")
    return errors


def canonical_asset_slot(contract, slot):
    """Use only an explicit compatible declaration; legacy hashes stay unchanged."""
    ref = slot.get("asset_identity_ref")
    if ref is None:
        return slot, None
    errors = validate_asset_identities(contract)
    if errors:
        raise ValueError("Invalid asserted visual asset identity: " + "; ".join(errors[:12]))
    declaration = next(row for row in contract["visual_asset_identities"] if row["id"] == ref)
    canonical = next(row for row in contract["visual_slots"] if row["id"] == declaration["canonical_slot_id"])
    resolved = deepcopy(slot)
    resolved.update({key: deepcopy(canonical.get(key)) for key in REQUEST_FIELDS})
    assertion = {**deepcopy(declaration), "assertion_status": "operator_or_model_asserted_not_scientifically_verified",
                 "placement_slot_id": slot["id"], "placement_concept": slot.get("concept"),
                 "placement_reference_crop_bbox": deepcopy(slot.get("reference_crop_bbox"))}
    return resolved, assertion


def declaration_schema():
    return {"type": "array", "maxItems": 64, "items": {
        "type": "object", "additionalProperties": False,
        "properties": {"id": {"type": "string", "minLength": 1, "maxLength": 128},
            "canonical_slot_id": {"type": "string"},
            "member_slot_ids": {"type": "array", "minItems": 1, "maxItems": 64,
                                "uniqueItems": True, "items": {"type": "string"}},
            **{field: {"type": "string", "minLength": 12, "maxLength": 2000} for field in ASSERTION_FIELDS}},
        "required": ["id", "canonical_slot_id", "member_slot_ids", *ASSERTION_FIELDS]},
        "description": "Optional explicit shared-image identities. Each referenced image2_icon placement keeps its original concept/crop. "
            "Use only the same scientific entity, appearance and compatible source; not merely a family/variant name. "
            "The declaration is an assertion for the source critic, never scientific approval. Empty/omitted means no identity inference."}
