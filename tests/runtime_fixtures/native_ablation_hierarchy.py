from copy import deepcopy

def plan(count=2):
    return {
        "canvas": {"width": 840, "height": 600, "background": "#ffffff"},
        "regions": [{"id": "canvas", "label": "Canvas", "role": "schema_container",
                     "bbox": [0, 0, 840, 600], "level": 1}],
        "components": [{"id": f"c{index}", "region_id": "canvas", "parent_component_id": None,
            "type": "process", "bbox": [15 + index % 7 * 118, 15 + index // 7 * 95, 100, 75],
            "importance": "primary", "render_strategy": "native"} for index in range(count)],
        "reading_order": [f"c{index}" for index in range(count)],
        "semantic_relations": [], "palette": {}, "typography": {}, "asset_queries": [],
        "protected_anchors": [], "visual_slots": [],
        "representation_summary": "Editable scientific process boxes and native labels.",
        "layout_system": {"primary_axis": "horizontal", "alignment_groups": [],
            "scale_groups": [], "connector_corridors": [], "component_density_targets": [],
            "reduction_policy": "Preserve all scientific processes and relations."},
    }


def scene(contract):
    result = {key: deepcopy(contract[key]) for key in ("canvas", "regions", "components")}
    result.update(metadata={}, markerColors={})
    for region in result["regions"]:
        region.pop("role", None)
    # Scene's narrower schema does not include Contract's importance field.
    for component in result["components"]:
        component.pop("importance")
    result["elements"] = [{"id": f"label-{component['id']}", "type": "text",
        "region_id": "canvas", "component_id": component["id"],
        "x": component["bbox"][0] + 8, "y": component["bbox"][1] + 18,
        "w": 84, "h": 24, "text": component["id"], "fontSize": 16,
        "fill": "#16344d", "z": 0, "layout_role": "content"} for component in contract["components"]]
    return result


def committed(harness, count=2):
    contract = plan(count)
    assert harness._validate_initial_contract(contract)["ok"] is True
    proposal = scene(contract)
    assert harness._write_scene_with_slot_bindings({"scene": proposal})["ok"] is True
    return contract, proposal


def failing(harness, ids=("c0",), level="scene"):
    report = {"accepted": False, "score": 65, "_revision": harness.backend.state.revision,
        "root_error_level": level,
        "failing_regions": [{"region_id": "canvas", "component_ids": list(ids),
            "failure_level": level, "severity": "major", "failure_types": ["label"],
            "repair_scope": "only these peer components", "evidence": "label is wrong"}]}
    harness.backend.state.critic_reports = [report]
    return report
