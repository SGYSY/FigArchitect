"""Real-backend, no-network tests for the dedicated-build capability ablation."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

HERE = Path(__file__).resolve().parent
from scientific_fig_agent._runtime import mixed_runtime as rt, native_build_only as arm
POLICIES = Path(rt.__file__).resolve().parent / "policies"
from scientific_fig_agent.automation import sol_figure_agent as backend_module
from scientific_fig_agent.automation.evolution_runtime import policy_env


class NoNetwork:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, key):
        raise AssertionError("Network forbidden: " + key)


def helper(name):
    spec = importlib.util.spec_from_file_location("native_build_fixture_" + name, HERE / "runtime_fixtures" / (name.removeprefix("test_") + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def harness(tmp_path, monkeypatch):
    mixed = rt.load_mixed().base.mixed
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: pytest.fail("No real network permitted"))
    monkeypatch.setattr(mixed.v3, "OpenAI", NoNetwork)
    monkeypatch.setattr(backend_module, "SolSession", NoNetwork)
    monkeypatch.setattr(backend_module, "OpenAICompatibleClient", NoNetwork)
    for key in ("SCIFIG_HARNESS_ENGINEERING_JSON", "SCIFIG_ENGINEERING_POLICY_JSON",
                "SCIFIG_ENGINEERING_RUN_POLICY_JSON", "SCIFIG_PHYSICAL_LEDGER_PATH",
                "SCIFIG_PHYSICAL_LEDGER_JOB_ID"):
        monkeypatch.delenv(key, raising=False)
    p = json.loads((POLICIES / "qwen_full.json").read_text())
    for key, value in policy_env(p).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("SCIFIG_API_KEY", "offline")
    monkeypatch.setenv("SCIFIG_API_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("SCIFIG_ICON_POOL_ROOT", str(tmp_path / "empty_pool"))
    monkeypatch.setenv("SCIFIG_CAPABILITY_REGISTRY", str(tmp_path / "capabilities.json"))
    out = tmp_path / "run"
    out.mkdir()
    cls = arm.build_harness(rt.harness_class("full"), rt)
    return cls(run_dir=out, input_payload=mixed.prompt_first_payload({"prompt":
        "Show processor input and scientific output, including exact data y=2,4 at x=1,2."}),
        sketch=None, references=[], resume=False, max_turns=24, profile="quality",
        controller_model="qwen3.8-flash", strong_model="qwen3.8-flash", image_model=rt.IMAGE_MODEL,
        max_runtime_minutes=60, max_model_calls=48)


def native_plan():
    plan = helper("test_native_ablation_repair").contract()
    icon = helper("test_v10_automatic_asset_preparation").slot()
    icon.update(id="processor-native", region_id="left", component_id="a", strategy="native_vector",
        human_authoring_route="basic_diagram_tool", reference_crop_bbox=None,
        bbox=[40, 160, 100, 100], internal_parts_individually_editable=True,
        decision_basis="Model-authored connector and shape compound preserves the requested processor identity.")
    chart = {**deepcopy(icon), "id": "native-data-chart", "region_id": "right", "component_id": "b",
        "concept": "Exact y=2,4 at x=1,2", "category": "chart", "read_unit": "internally_readable_structure",
        "encoding_mode": "quantitative_or_topological", "primitive_feasibility": "straightforward",
        "bbox": [460, 160, 200, 180], "family_key": None, "variant_key": None, "family_style_cues": None,
        "decision_basis": "Native coordinates authored directly from supplied numerical data, without plotting backend."}
    plan.update(visual_slots=[icon, chart], asset_queries=[],
        representation_summary="Same semantic processor and exact data rendered entirely as editable native marks.")
    return plan


def native_scene(plan):
    scene = helper("test_native_ablation_repair").scene(plan)
    scene["elements"] += [
        {"id": "chip", "type": "rect", "region_id": "left", "component_id": "a",
         "x": 60, "y": 180, "w": 60, "h": 60, "fill": "#ffffff", "stroke": "#123456"},
        {"id": "chip-pin-left", "type": "connector", "region_id": "left", "component_id": "a",
         "points": [[45, 195], [60, 195]], "stroke": "#123456", "arrow": False},
        {"id": "chart-data", "type": "connector", "region_id": "right", "component_id": "b",
         "points": [[490, 290], [610, 210]], "stroke": "#123456", "arrow": False},
        {"id": "chart-label", "type": "text", "region_id": "right", "component_id": "b",
         "x": 490, "y": 310, "w": 180, "h": 30, "text": "(1,2), (2,4)", "fontSize": 16, "fill": "#123456"},
    ]
    return scene


def commit(h):
    plan = native_plan()
    result = h._validate_initial_contract(plan)
    assert result["ok"], result
    result = h._write_scene_with_slot_bindings({"scene": native_scene(plan)})
    assert result["ok"], result
    return plan


def test_same_semantics_icon_and_chart_accept_native_contract_and_actual_scene(harness):
    plan = commit(harness)
    assert harness.backend._validate_scene(harness.backend.state.scene) == []
    slots = harness.backend.state.contract["visual_slots"]
    assert slots[0]["category"] == "semantic_pictogram"  # No fake relabelling.
    assert slots[1]["category"] == "chart"
    assert harness._prepare_visual_assets_automatically() == (False, None)
    assert not (harness.run_dir / "python_charts").exists()
    assert not (harness.run_dir / "assets").exists()
    assert not arm.native_plan_errors(plan)


def test_no_plot_image_dispatch_raw_backend_or_automatic_shortcut(harness):
    commit(harness)
    before = deepcopy(harness.backend.state.as_record())
    for name in ("_plot_chart", "_generate_or_reuse_icon", "_generate_or_reuse_icon_legacy",
                 "_extract_source_crop", "_extract_source_crops", "_repair_visual_assets", "_resolve_visual_slots"):
        result = getattr(harness, name)({"visual_slot_ids": ["processor-native"]})
        assert result["dispatch_attempted"] is False and result["mutation_attempted"] is False, name
    assert harness.backend._generate_icon({})["dispatch_attempted"] is False
    assert harness.backend._search_assets({})["dispatch_attempted"] is False
    with pytest.raises(ValueError, match="forbids image API"):
        harness.backend.image_client.generate_image("processor", harness.run_dir / "forbidden.png")
    assert harness._resolve_visual_slot({"id": "x", "strategy": "image2_icon"})["ok"] is False
    assert harness.icon_pool.lookup("family", "variant") is None
    assert harness.backend.state.as_record() == before


@pytest.mark.parametrize("operator", ["bar_chart", "line_chart", "image"])
def test_nested_composition_shortcut_rejected_but_native_dsl_retained(harness, operator):
    commit(harness)
    result = harness._compile_composition({"component_id": "a", "composition": {
        "kind": "group", "children": [{"kind": "group", "children": [{"kind": operator}]}]}})
    assert result["error_code"] == "native_build_capability_disabled"
    result = harness._compile_composition({"component_id": "a", "composition": {
        "kind": "text", "text": "Native editable scientific label"}})
    assert result["ok"], result
    assert result["local_raster_count"] == 0
    assert harness._resolve_capability({"selected_route": "image2_icon"})["ok"] is False


@pytest.mark.parametrize("src", ["assets/old.png", "data:image/png;base64,aGVsbG8=", "data:image/svg+xml,<svg><image/></svg>"])
def test_image_embedding_raw_backend_is_rejected_atomically(harness, src):
    plan = commit(harness)
    before = deepcopy(harness.backend.state.as_record())
    proposal = native_scene(plan)
    proposal["elements"].append({"id": "image-escape", "type": "image", "region_id": "left", "component_id": "a",
        "x": 30, "y": 170, "w": 50, "h": 50, "src": src, "fit": "contain"})
    result = harness.backend._write_scene({"scene": proposal})
    assert result["ok"] is False
    assert any("native construction forbids image" in e for e in result["errors"])
    assert harness.backend.state.as_record() == before


def test_tool_schemas_prompt_and_initial_contract_cannot_force_missing_backends(harness):
    defs = harness._tool_defs()
    assert not arm.BLOCKED_TOOLS.intersection(defs)
    assert {"write_scene", "patch_scene", "compose_component", "resolve_capability"} <= set(defs)
    slot_schema = defs["save_contract"].schema["properties"]["contract"]["properties"]["visual_slots"]["items"]
    assert slot_schema["properties"]["strategy"]["enum"] == ["native_vector"]
    assert slot_schema["properties"]["human_authoring_route"]["enum"] == ["basic_diagram_tool"]
    assert "semantic_pictogram" in slot_schema["properties"]["category"]["enum"]
    assert "chart" in slot_schema["properties"]["category"]["enum"]
    message = harness._initial_user_message()
    assert "selectively generated local materials" not in message["content"][0]["text"]
    assert "image2_icon" not in harness._stage_prompt().split("NATIVE CONSTRUCTION CAPABILITY ABLATION.")[0]
    bad = native_plan()
    bad["visual_slots"][0]["strategy"] = "chart_code"
    assert not harness._validate_initial_contract(bad)["ok"]
    bad = native_plan()
    bad["components"][0]["render_strategy"] = "hybrid"
    assert not harness.backend._save_contract({"contract": bad})["ok"]
    bad = native_plan()
    bad["visual_slots"][0]["region_id"] = "wrong"
    assert not harness._validate_initial_contract(bad)["ok"]


def test_real_independent_critic_hash_binding_same_repair_budget_and_scoped_repair(harness):
    commit(harness)
    fixture = helper("test_native_ablation_repair")
    ask, report = fixture.review(harness)
    assert ask.call_count == 1
    assert report["review_mode"] == "single_source_conditioned_visual_semantic_acceptance"
    assert report["svg_sha256"] and report["png_sha256"]
    assert harness.MAX_MODEL_REPAIRS == 2 and harness.MAX_CRITIC_PASSES == 3
    assert harness._phase() == "local_repair" and harness._model_repair_allowed()
    assert "repair_scope" in harness._source_critic.__globals__["SOURCE_FIRST_CRITIC_SYSTEM"]
    assert harness._source_critic.__globals__["SOURCE_FIRST_CRITIC_SYSTEM"].count("Return only JSON:") == 1
    assert "visual_slot_reviews=[]" in harness._source_critic.__globals__["SOURCE_FIRST_CRITIC_SYSTEM"]
    # Same-scoped repair mechanisms remain exposed; wrong-region mutations
    # are still rejected by inherited evidence/inspection gates.
    result = harness._compose_component({"component_id": "b", "composition": {"kind": "text", "text": "Wrong peer"}})
    assert not result["ok"]


def test_private_class_does_not_mutate_full_or_frozen_globals():
    full = rt.harness_class("full")
    mixed = rt.load_mixed().base.mixed
    old_validator = mixed.v10.validate_visual_representation_contract
    old_runtime, old_critic = mixed.MIXED_RUNTIME, mixed.MIXED_CRITIC
    cls = arm.build_harness(full, rt)
    assert cls.__mro__[1] is full
    assert mixed.v10.validate_visual_representation_contract is old_validator
    assert mixed.MIXED_RUNTIME == old_runtime and mixed.MIXED_CRITIC == old_critic
    assert cls._source_critic.__globals__ is not full._source_critic.__globals__
    assert cls._validate_initial_contract.__globals__ is not full._validate_initial_contract.__globals__
    assert cls._request.__globals__["native_only_request"].__globals__["V3_CORE_SYSTEM"] != full._request.__globals__["native_only_request"].__globals__["V3_CORE_SYSTEM"]


def test_run_metadata_and_persistent_memory_describe_effective_capabilities(harness):
    for name in ("mixed_condition.json", "tool_routing.json"):
        value = json.loads((harness.run_dir / name).read_text())
        assert value["variant"] == "native_build_only"
        assert value["image_generation"] is False and value["maximum_local_image_assets"] == 0
        assert value["inherited_mixed_configuration"]
    memory = harness._write_memory()
    assert memory["native_build_capabilities"]["persistent_state_preserved"] is True
    assert "only local scientific visuals use raster assets" not in memory["rules_to_preserve"]
    routing = json.loads(harness.routing_path.read_text())["source_first"]
    assert routing["max_model_repairs"] == 2
    assert routing["automatic_asset_preparation"] is False
