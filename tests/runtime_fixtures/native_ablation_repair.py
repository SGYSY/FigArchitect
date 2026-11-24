from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

def contract():
    from scientific_fig_agent.automation.contract_drafts import REQUIRED_FIELDS
    value = {key: [] for key in REQUIRED_FIELDS}
    value.update(
        canvas={"width": 800, "height": 400, "background": "#ffffff"},
        regions=[{"id": "left", "bbox": [0, 0, 380, 400]},
                 {"id": "right", "bbox": [420, 0, 380, 400]}],
        components=[{"id": "a", "region_id": "left", "render_strategy": "native", "bbox": [20, 20, 340, 360]},
                    {"id": "b", "region_id": "right", "render_strategy": "native", "bbox": [440, 20, 340, 360]}],
        palette={"ink": "#123456"}, typography={"font": "Arial"}, reading_order=["a", "b"],
        representation_summary="Editable native labeled stages.", visual_slots=[],
        layout_system={"primary_axis": "horizontal", "alignment_groups": [], "scale_groups": [],
                       "connector_corridors": [], "component_density_targets": [],
                       "reduction_policy": "Retain scientific structure."})
    return value


def scene(plan, *, duplicate=False):
    value = {key: deepcopy(plan[key]) for key in ("canvas", "regions", "components")}
    value["elements"] = [
        {"id": "label-a", "type": "text", "region_id": "left", "component_id": "a",
         "x": 70, "y": 100, "w": 220, "h": 40, "text": "Scientific input", "fontSize": 22,
         "fontFamily": "Arial", "fill": "#123456"},
        {"id": "label-b", "type": "text", "region_id": "right", "component_id": "b",
         "x": 490, "y": 100, "w": 220, "h": 40, "text": "Scientific output", "fontSize": 22,
         "fontFamily": "Arial", "fill": "#123456"}]
    if duplicate:
        value["elements"].append({**deepcopy(value["elements"][0]), "id": "label-a-copy", "z": 2})
    return value


def commit(harness, *, duplicate=False):
    plan = contract()
    result = harness._save_contract_with_representation_audit({"contract": plan})
    assert result["ok"], result
    result = harness._write_scene_with_slot_bindings({"scene": scene(plan, duplicate=duplicate)})
    assert result["ok"], result
    return plan


def review(harness, *, accepted=False):
    assert harness.backend._render_scene({})["ok"]
    assert harness._adaptive_diagnostics({})["ok"]
    candidate = harness.run_dir / "candidates" / f"revision_{harness.backend.state.revision:03d}"
    import shutil
    shutil.copy2(harness.run_dir / "diagnostics.json", candidate / "diagnostics.json")
    ask = Mock(return_value={"accepted": accepted, "score": 90 if accepted else 48,
        "failing_regions": [] if accepted else [{"region_id": "left", "failure_level": "scene",
            "failure_types": ["legibility"], "evidence": "Offline fixture review"}],
        "summary": "Offline independent review fixture"})
    harness.backend._new_review_session = Mock(return_value=SimpleNamespace(ask=ask))
    result = harness._source_critic()
    assert result["ok"], result
    assert ask.call_count == 1
    return ask, result["report"]
