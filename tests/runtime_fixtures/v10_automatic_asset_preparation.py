"""One local-icon request fixture."""

def slot(sid="s1", *, concept="processor", strategy="image2_icon"):
    return {"id": sid, "region_id": "r", "component_id": "c", "concept": concept,
            "strategy": strategy, "category": "semantic_pictogram", "bbox": [5, 5, 80, 80],
            "family_key": "processors", "variant_key": "chip", "family_style_cues": "navy outline",
            "read_unit": "whole_semantic_token", "encoding_mode": "schematic_identity",
            "human_authoring_route": "icon_asset_library", "primitive_feasibility": "not_reasonable",
            "internal_parts_individually_editable": False, "reference_crop_bbox": [0, 0, 80, 80],
            "decision_basis": "Saved source contains this exact processor token."}
