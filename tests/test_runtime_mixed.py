"""Offline integration: real contracts/backends, synthetic local-icon reply."""
from copy import deepcopy
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
HERE=Path(__file__).resolve().parent
from scientific_fig_agent._runtime import mixed_runtime as rt
POLICIES = Path(rt.__file__).resolve().parent / "policies"
from scientific_fig_agent.automation import sol_figure_agent as backend_module
from scientific_fig_agent.automation.evolution_runtime import policy_env

class NoNetwork:
 def __init__(self,*a,**k):pass
 def __getattr__(self,key):raise AssertionError('Network client forbidden: '+key)

@pytest.fixture
def make_harness(tmp_path,monkeypatch):
 cont=rt.load_mixed();mixed=cont.base.mixed
 monkeypatch.setattr(socket.socket,'connect',lambda *a,**k:pytest.fail('No real network permitted'))
 monkeypatch.setattr(mixed.v3,'OpenAI',NoNetwork)
 monkeypatch.setattr(backend_module,'SolSession',NoNetwork)
 monkeypatch.setattr(backend_module,'OpenAICompatibleClient',NoNetwork)
 for key in ('SCIFIG_HARNESS_POLICY_JSON','SCIFIG_HARNESS_ENGINEERING_JSON','SCIFIG_ENGINEERING_POLICY_JSON','SCIFIG_ENGINEERING_RUN_POLICY_JSON'):
  monkeypatch.delenv(key,raising=False)
 monkeypatch.setenv('SCIFIG_API_KEY','offline-nonce')
 monkeypatch.setenv('SCIFIG_API_BASE_URL','http://127.0.0.1:1')
 monkeypatch.setenv('SCIFIG_ICON_POOL_ROOT',str(tmp_path/'empty_pool'))
 monkeypatch.setenv('SCIFIG_CAPABILITY_REGISTRY',str(tmp_path/'capabilities.json'))
 def make(variant):
  p=json.loads((POLICIES/f'qwen_{variant}.json').read_text())
  for key,value in policy_env(p).items():monkeypatch.setenv(key,value)
  out=tmp_path/variant;out.mkdir()
  return rt.harness_class(variant)(run_dir=out,input_payload=mixed.prompt_first_payload({'prompt':'Show scientific input A causing output B.'}),
   sketch=None,references=[],resume=False,max_turns=24,profile='quality',controller_model='qwen3.8-flash',
   strong_model='qwen3.8-flash',image_model=rt.IMAGE_MODEL,max_runtime_minutes=60,max_model_calls=48)
 return make

def load_helper(name):
 path=HERE/'runtime_fixtures'/(name.removeprefix('test_')+'.py');spec=importlib.util.spec_from_file_location('mixed_fixture_'+name,path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

@pytest.mark.parametrize('variant',rt.VARIANTS)
def test_real_contract_scene_and_mixed_tools(make_harness,variant):
 h=make_harness(variant)
 helper=load_helper('test_native_ablation_hierarchy'if variant=='no_hierarchy'else'test_native_ablation_repair')
 contract=helper.plan()if variant=='no_hierarchy'else helper.contract()
 assert h._validate_initial_contract(contract)['ok']
 assert h._write_scene_with_slot_bindings({'scene':helper.scene(contract)})['ok']
 assert h.backend._validate_scene(h.backend.state.scene)==[]
 definitions=h._tool_defs()
 assert 'generate_icon'in definitions and 'plot_chart'in definitions
 assert 'extract_source_crop'not in definitions
 assert h.MUTATING_REPAIR_TOOLS>={'compose_component'}
 assert h.MAX_MODEL_REPAIRS==(0 if variant=='no_local_model_repair'else 2)
 assert h._extract_source_crop({})['dispatch_attempted']is False

@pytest.mark.parametrize('variant',rt.VARIANTS)
def test_saved_local_icon_dispatch_is_allowed_without_real_http(make_harness,variant,monkeypatch,tmp_path):
 h=make_harness(variant);client=h.backend.image_client
 slot={'id':'icon-slot','strategy':'image2_icon','family_key':'scientific-object','variant_key':'one'}
 h._contract_visual_slot=lambda slot_id:slot if slot_id=='icon-slot'else None
 h._asset_native_checkpoint=lambda:{'ready':True}
 (h.run_dir/'figure_contract.json').write_text('{}')
 client.context.slot_id='icon-slot'
 raw=b'offline-icon-response';digest=hashlib.sha256(raw).hexdigest();payloads=[]
 class Response:
  def __enter__(self):return self
  def __exit__(self,*args):pass
  def read(self,*args):return json.dumps({'status':'completed','b64_json':base64.b64encode(raw).decode(),'image_sha256':digest,'request_id':'offline-icon-request'}).encode()
 class Opener:
  def open(self,request,timeout):
   assert timeout>=1020;payloads.append(json.loads(request.data));return Response()
 monkeypatch.setattr(rt.load_mixed().base.urllib.request,'build_opener',lambda *a:Opener())
 destination=h.run_dir/'assets'/'offline.png'
 assert client.generate_image('A scientific local object',destination)==destination
 assert destination.read_bytes()==raw and len(payloads)==1
 assert payloads[0]['visual_slot_id']=='icon-slot'and payloads[0]['native_checkpoint_ready']is True
 assert client.last_image_generation['completed_attempt']==1
 with pytest.raises(ValueError):client.generate_image('Disallowed references',h.run_dir/'x.png',reference_paths=[tmp_path/'fake.png'])
 client.context.slot_id=None
 with pytest.raises(ValueError):client.generate_image('Whole figure without slot',h.run_dir/'x.png')

@pytest.mark.parametrize('variant',rt.VARIANTS)
def test_no_initial_sketch_source_crop_or_oversized_asset_budget(make_harness,variant):
 h=make_harness(variant)
 assert rt.image_policy_errors({'visual_slots':[{'strategy':'source_crop'}]})
 assert rt.image_policy_errors({'visual_slots':[{'strategy':'image2_icon','family_key':str(i),'variant_key':'one'}for i in range(3)]})
 assert not rt.image_policy_errors({'visual_slots':[{'strategy':'image2_icon','family_key':'same','variant_key':'one'}for i in range(4)]})
 with pytest.raises(ValueError):rt.load_mixed().base.mixed.prompt_first_payload({'prompt':'x','source_image':'x.png'})
 assert h._extract_source_crops({})['error_code']=='prompt_first_no_source_image'


def test_flat_prompt_boundaries_and_scope(make_harness):
 h=make_harness('no_hierarchy');cls=type(h)
 texts=[h._initial_user_message()['content'][0]['text'],h._stage_prompt(),cls.__mro__[1]._request.__globals__['native_only_request'].__globals__['V3_CORE_SYSTEM'],cls.__mro__[1]._source_critic.__globals__['SOURCE_FIRST_CRITIC_SYSTEM']]
 for text in texts:
  assert 'hierarchical'not in text.lower(),text
 assert all('image2_icon'in text or 'Image2'in text or 'local'in text for text in texts)
 helper=load_helper('test_native_ablation_hierarchy')
 bad=helper.plan();bad['components'][0]['parent_component_id']='c1'
 assert not h._validate_initial_contract(bad)['ok']
 helper.committed(h);helper.failing(h,ids=('c0',))
 assert not h._compose_component({'component_id':'c1'})['ok']


def test_no_repair_real_review_and_initial_icons(make_harness):
 h=make_harness('no_local_model_repair');helper=load_helper('test_native_ablation_repair')
 helper.commit(h);helper.review(h)
 assert h._phase()=='export'and not h._model_repair_allowed()
 for name in ('_compose_component','_patch_scene_adaptive','_write_scene_with_slot_bindings','_generate_or_reuse_icon_legacy','_plot_chart'):
  result=getattr(h,name)({});assert result['error_code']=='no_local_model_repair',name
 assert not h.backend._save_contract({'contract':helper.contract()})['ok']


def test_one_controller_policy_only_and_exact_ablation_knobs():
 policies={v:rt.selected_policy(json.loads((POLICIES/f'qwen_{v}.json').read_text()),v)for v in rt.VARIANTS}
 for v,p in policies.items():
  assert p['budget']==policies['full']['budget']
  assert p['budget']['image_retries']==1
  assert p['routing']==policies['full']['routing']
  expected=deepcopy(policies['full']);expected['id']=p['id'];expected['repair']['max_model_repairs']=0 if v=='no_local_model_repair'else 2
  assert p==expected
 bad=deepcopy(policies['full']);bad['routing']['phases']['visual_review']['model']='glm-5.3-flash'
 with pytest.raises(ValueError):rt.selected_policy(bad,'full')

@pytest.mark.parametrize('variant',rt.VARIANTS)
def test_real_icon_contract_acceptance_all_three_conditions(make_harness,variant):
 h=make_harness(variant)
 helper=load_helper('test_native_ablation_hierarchy'if variant=='no_hierarchy'else'test_native_ablation_repair')
 plan=helper.plan()if variant=='no_hierarchy'else helper.contract()
 item=load_helper('test_v10_automatic_asset_preparation').slot()
 component=plan['components'][0];component['render_strategy']='hybrid'
 item.update(region_id=component['region_id'],component_id=component['id'],reference_crop_bbox=None,
  bbox=[component['bbox'][0]+5,component['bbox'][1]+5,50,50],decision_basis='A requested standalone scientific object token')
 plan['visual_slots']=[item];plan['asset_queries']=['processor icon']
 result=h._validate_initial_contract(plan)
 assert result['ok'],result
 assert h.backend.state.contract['visual_slots'][0]['strategy']=='image2_icon'
 assert h.backend.state.contract['visual_slots'][0]['reference_crop_bbox']is None


def test_no_repair_raw_image_paths_are_closed_after_review(make_harness):
 h=make_harness('no_local_model_repair');helper=load_helper('test_native_ablation_repair')
 helper.commit(h);helper.review(h)
 assert h.backend._generate_icon({})['error_code']=='no_local_model_repair'
 assert h._resolve_visual_slots({})['error_code']=='no_local_model_repair'
 assert h._prepare_visual_assets_automatically()==(False,None)
 with pytest.raises(ValueError):h.backend.image_client.generate_image('x',h.run_dir/'forbidden.png')


def test_source_bound_receipt_and_cross_condition_resume_rejected(tmp_path):
 original={'prompt':'Render a scientific causal relation A to B.'}
 p=json.loads((POLICIES/'qwen_full.json').read_text())
 args=SimpleNamespace(controller_model='qwen3.8-flash',strong_model='qwen3.8-flash',image_model=rt.IMAGE_MODEL,
  sketch=None,reference=[],prompt_semantic_authority=False,max_turns=24,max_runtime_minutes=60,max_model_calls=48,max_resumes=1,resume=False)
 out=tmp_path/'run';out.mkdir()
 receipt=rt.prepare_run(original,args,out,variant='full',policy=p)
 assert receipt['effective']['initial_sketch']is False
 assert receipt['effective']['image_generation']=='on_demand_local_icon_only'
 assert json.loads((out/'mixed_ablation_mode.json').read_text())==receipt
 (out/'agent_state.json').write_text('{}');args.resume=True
 assert rt.prepare_run(original,args,out,variant='full',policy=p)==receipt
 nohierarchy=json.loads((POLICIES/'qwen_no_hierarchy.json').read_text())
 with pytest.raises(ValueError):rt.prepare_run(original,args,out,variant='no_hierarchy',policy=nohierarchy)
 (out/'v10_result.json').write_text(json.dumps({'status':'complete'}))
 with pytest.raises(ValueError):rt.prepare_run(original,args,out,variant='full',policy=p)
