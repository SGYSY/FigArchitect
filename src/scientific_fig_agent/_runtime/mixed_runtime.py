"""Isolated prompt-first local-icon conditions; never edits frozen runtimes.

The two condition factories are reused with a private mixed base and mixed
validators. No native-only image-denial validator is installed. Their sole
experimental changes remain flat composition and zero post-review repair.
"""
from __future__ import annotations
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import CodeType, FunctionType, SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
from scientific_fig_agent.automation.evolution_runtime import validate_policy,policy_hash
from scientific_fig_agent.automation.native_ablations import hierarchy,repair

VARIANTS=('full','no_hierarchy','no_local_model_repair')
CONTROLLERS={'qwen':'qwen3.8-flash','glm':'glm-5.3-flash','deepseek':'deepseek-v4.1-flash'}
IMAGE_MODEL='Qwen/Qwen-Image-2.1'
FROZEN={
 'automation/sol_figure_agent_v10.py':'b9670a9a8e0179e11d3146a2f192b78fda1e39ec6a9a12ffec1c4b429242b634',
 'automation/sol_figure_agent_v3.py':'2080998e720350962de22654ffd5dbfa92c74379267477d193d719005dbd6036',
 '_runtime/sketchless_v10.py':'a91989afc965530143ef0bdc2d08cec54026d7e3bf655e4a85358cd68a6b1b0a',
 '_runtime/sketchless_v10_v2.py':'7753ee4c4cfb470dcf4441dfcb8b53bf76d86880f205d53abee0d8b402933559',
}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def verify_sources():
 for relative,expected in FROZEN.items():
  if sha(ROOT/relative)!=expected:raise ValueError('Frozen source drift: '+relative)
@lru_cache(maxsize=1)
def load_mixed():
    verify_sources()
    from . import continuation
    return continuation


def _rename_function(function,names,globals_override=None):
 def change(code):
  return code.replace(co_names=tuple(names.get(x,x)for x in code.co_names),co_consts=tuple(change(x)if isinstance(x,CodeType)else x for x in code.co_consts))
 namespace=dict(function.__globals__)
 for before,after in names.items():
  if before in namespace:namespace[after]=namespace[before]
 namespace.update(globals_override or{})
 result=FunctionType(change(function.__code__),namespace,function.__name__,function.__defaults__,function.__closure__)
 result.__kwdefaults__=function.__kwdefaults__;return result

def image_policy_errors(contract):
 mixed=load_mixed().base.mixed
 errors=mixed.no_source_errors(contract)
 if not isinstance(contract,dict):return errors
 slots=[s for s in contract.get('visual_slots',[])if isinstance(s,dict)and s.get('strategy')=='image2_icon']
 unique={(s.get('family_key'),s.get('variant_key'))for s in slots}
 if len(unique)>2:errors.append('At most two unique local icon assets are allowed per workflow')
 return errors

def representation_validator(contract,*,prompt_derived_source=False):
 mixed=load_mixed().base.mixed
 return [*mixed.mixed_representation_validator(contract,prompt_derived_source=prompt_derived_source),*image_policy_errors(contract)]

def _mixed_replacement_scope_errors(state,args):
 # Shared identity changes must remain local too; a single canvas is never a
 # grant to rewrite assets belonging to an unflagged peer component.
 basic=deepcopy(args);basic.pop('visual_asset_identity_updates',None);basic.pop('remove_visual_asset_identity_ids',None)
 errors=hierarchy._replacement_scope_errors(state,basic)
 allowed=set(hierarchy._repair_scope(state)['effective_component_ids'])
 slots={s.get('id'):s for s in state.contract.get('visual_slots',[])}
 slots.update({s.get('id'):s for s in args.get('visual_slots',[])if isinstance(s,dict)})
 identities={i.get('id'):i for i in state.contract.get('visual_asset_identities',[])if isinstance(i,dict)}
 updates=args.get('visual_asset_identity_updates')or[]
 if not isinstance(updates,list):return [*errors,'visual asset identity updates must be explicit objects']
 for update in updates:
  if not isinstance(update,dict):errors.append('visual asset identity update must be an object');continue
  previous=identities.get(update.get('id'),{})
  members=set(previous.get('member_slot_ids',[]))|set(update.get('member_slot_ids',[]))
  for slot_id in (previous.get('canonical_slot_id'),update.get('canonical_slot_id')):
   if slot_id:members.add(slot_id)
  if not members or any(slots.get(s,{}).get('component_id')not in allowed for s in members):
   errors.append('shared asset identity update escapes critic-named component scope')
 for identity_id in args.get('remove_visual_asset_identity_ids')or[]:
  identity=identities.get(identity_id,{})
  members=set(identity.get('member_slot_ids',[]))|{identity.get('canonical_slot_id')}
  if not members or any(slots.get(s,{}).get('component_id')not in allowed for s in members):
   errors.append('shared asset identity removal escapes critic-named component scope')
 return errors

@lru_cache(maxsize=1)
def _facade():
 cont=load_mixed();mixed=cont.base.mixed
 class MixedFactoryBase(cont.ContinuationHarness):
  MUTATING_REPAIR_TOOLS=cont.ContinuationHarness.MUTATING_REPAIR_TOOLS|{'compose_component'}
 # Use each actual compiled prompt boundary rather than cloning a wrapper
 # whose super() would silently retain the hierarchical instruction.
 for name in ('_initial_user_message','_stage_prompt','_source_critic','_validate_initial_contract','_replace_region_assembly'):
  setattr(MixedFactoryBase,name,getattr(mixed.PromptFirstMixedHarness,name))
 MixedFactoryBase._request=_rename_function(cont.ContinuationHarness._request,{'prompt_first_request':'native_only_request'})
 MixedFactoryBase._evolution_request_context=_rename_function(mixed.PromptFirstMixedHarness._evolution_request_context,{'prompt_first_stage_guidance':'native_stage_guidance'})
 facade=SimpleNamespace(verify_sources=mixed.verify_sources,v3=mixed.v3,v10=mixed.v10,json=json,
  NATIVE_GUIDANCE=mixed.MIXED_RUNTIME,NATIVE_RUNTIME=mixed.MIXED_RUNTIME,NATIVE_CORE=mixed.MIXED_CORE,NATIVE_CRITIC=mixed.MIXED_CRITIC,
  native_plan_errors=image_policy_errors,native_representation_validator=representation_validator,
  native_repair_guidance=mixed.mixed_repair_guidance,VariantCompatibilityError=mixed.VariantCompatibilityError)
 return SimpleNamespace(NativePointCompatHarness=MixedFactoryBase,v1=facade)

@lru_cache(maxsize=3)
def harness_class(variant):
 if variant not in VARIANTS:raise ValueError('Unknown mixed condition: '+str(variant))
 verify_sources();facade=_facade();cont=load_mixed()
 if variant=='full':base=facade.NativePointCompatHarness
 elif variant=='no_hierarchy':
  # Private function namespace: only scope validation is augmented for mixed
  # asset identities. No module globals or frozen source are patched.
  factory=FunctionType(hierarchy.build_harness.__code__,{**hierarchy.build_harness.__globals__,
   '_replacement_scope_errors':_mixed_replacement_scope_errors},hierarchy.build_harness.__name__)
  base=factory(facade)
 else:base=repair.build_harness(facade)
 class MixedConditionHarness(base):
  MIXED_EXPERIMENT_VARIANT=variant
  if variant=='no_hierarchy':
   NATIVE_ABLATION_METADATA={**base.NATIVE_ABLATION_METADATA,'schema':'scifig-mixed-flat/v1','image_generation':'on_demand_local_icons_maximum_two'}
  MUTATING_REPAIR_TOOLS=base.MUTATING_REPAIR_TOOLS|{'compose_component'}
  def __init__(self,**kwargs):
   super().__init__(**kwargs)
   # Capacity-only gateway backoff may outlast the old 330-second socket.
   # The owner still enforces the finite case deadline and physical calls.
   client_base=cont.base.LoopbackImageClient
   class CapacityAwareLocalIconClient(client_base):pass
   function=client_base.generate_image
   code=function.__code__.replace(co_consts=tuple(1020 if type(x)is int and x==330 else x for x in function.__code__.co_consts))
   dispatch=FunctionType(code,function.__globals__,function.__name__,function.__defaults__,function.__closure__)
   dispatch.__kwdefaults__=function.__kwdefaults__
   def icon_dispatch(client,*args,**kw):
    if variant=='no_local_model_repair'and client.harness._review_started():
     raise ValueError('No local icon mutation is permitted after the independent review')
    return dispatch(client,*args,**kw)
   CapacityAwareLocalIconClient.generate_image=icon_dispatch
   self.backend.image_client=CapacityAwareLocalIconClient(self)
   if variant=='no_local_model_repair':
    self.backend._generate_icon=self._guard('_generate_icon',self.backend._generate_icon)
   original=self.backend._save_contract
   def save(args):
    errors=image_policy_errors(args.get('contract'))
    if errors:return {'ok':False,'errors':errors,'dispatch_attempted':False}
    return original(args)
   self.backend._save_contract=save
   metadata={'schema':'scifig-prompt-first-mixed-condition/v1','variant':variant,
    'initial_sketch':False,'image_generation':'at most two necessary local semantic icons',
    'image_backend':self.backend.image_model,'source_crops':False,'whole_figure_image_allowed':False,
    'chart_renderer':'restricted Python to editable native SVG marks','maximum_total_components':42,
    'compose_component_repair_budget_accounting':True}
   (self.run_dir/'mixed_condition.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
  def _stage_prompt(self):return super()._stage_prompt()+'\n\n'+cont.base.POLICY
  def _initial_user_message(self):
   result=super()._initial_user_message();result['content'].append({'type':'text','text':cont.base.POLICY});return result
  def _available_names(self):
   names=super()._available_names()
   if variant=='no_local_model_repair'and self._review_started():
    names=[n for n in names if n not in {'generate_icon','generate_or_reuse_icon','prepare_visual_assets','plot_chart'}]
   return names
  def _generate_or_reuse_icon_legacy(self,args):
   if variant=='no_local_model_repair'and self._review_started():return self._denied('generate_or_reuse_icon')
   return super()._generate_or_reuse_icon_legacy(args)
  def _generate_or_reuse_icon(self,args):
   if variant=='no_local_model_repair'and self._review_started():return self._denied('generate_icon')
   return super()._generate_or_reuse_icon(args)
  def _resolve_visual_slots(self,args):
   if variant=='no_local_model_repair'and self._review_started():return self._denied('resolve_visual_slots')
   return super()._resolve_visual_slots(args)
  def _prepare_visual_assets_automatically(self):
   if variant=='no_local_model_repair'and self._review_started():return False,None
   return super()._prepare_visual_assets_automatically()
  def _plot_chart(self,args):
   if variant=='no_local_model_repair'and self._review_started():return self._denied('plot_chart')
   return super()._plot_chart(args)
 MixedConditionHarness.__name__={'full':'FullMixedHarness','no_hierarchy':'NoHierarchyMixedHarness','no_local_model_repair':'NoLocalModelRepairMixedHarness'}[variant]
 return MixedConditionHarness

def selected_policy(policy,variant):
 p=validate_policy(deepcopy(policy))
 if variant not in VARIANTS:raise ValueError('Unknown variant')
 expected=0 if variant=='no_local_model_repair'else 2
 if p['repair']['max_model_repairs']!=expected:raise ValueError('Policy repair limit must match the condition')
 if p['routing']['escalation']['enabled']:raise ValueError('One controller per arm; no escalation')
 models={p['routing']['default_model'],p['routing']['escalation']['model'],*(x['model']for x in p['routing']['phases'].values())}
 if len(models)!=1 or not models.issubset(set(CONTROLLERS.values())):raise ValueError('Every phase and critic must use the exact declared controller')
 if p['budget']['image_retries']!=1:raise ValueError('Local icons permit one physical generation attempt; no redraw retry')
 return p

def effective_settings(variant,policy):
 return {'hierarchy':variant!='no_hierarchy','maximum_total_components':42,
  'maximum_model_repairs':policy['repair']['max_model_repairs'],'initial_sketch':False,
  'image_generation':'on_demand_local_icon_only','image_model':IMAGE_MODEL,'maximum_local_image_assets':2,
  'source_crops':False,'whole_figure_image_allowed':False,'native_charts_and_text':True,
  'compose_component_uses_same_model_repair_budget':True,'external_scores_select_outputs':False}

def runtime_sources():
    """Bind resumes to this installed package's Python sources."""
    return {
        path.relative_to(ROOT).as_posix(): sha(path)
        for path in sorted(ROOT.rglob("*.py"))
        if "__pycache__" not in path.parts
    }


def prepare_run(payload,args,output,*,variant,policy):
 verify_sources();policy=selected_policy(policy,variant)
 if args.controller_model!=policy['routing']['default_model']or args.strong_model!=args.controller_model:raise ValueError('Model arguments differ from single-controller policy')
 if args.image_model!=IMAGE_MODEL:raise ValueError('Wrong declared local icon backend')
 if args.sketch or args.reference or args.prompt_semantic_authority:raise ValueError('No initial sketch/reference is allowed')
 mixed=load_mixed().base.mixed;mixed.prompt_first_payload(payload)
 output=Path(output)
 for name in ('source_sketch.png','sketch_preflight','source_crops_v6.json'):
  if(output/name).exists():raise ValueError('Forbidden source state: '+name)
 receipt={'schema':'scifig-full-mixed-ablation-run/v1','variant':variant,'authority_mode':mixed.MODE,
  'input_sha256':hashlib.sha256(canonical(payload)).hexdigest(),'policy_sha256':policy_hash(policy),'policy':policy,
  'source_sha256':runtime_sources(),'models':{'controller':args.controller_model,'critic':args.strong_model,'local_icon':args.image_model},
  'declared_limits':{k:getattr(args,k)for k in ('max_turns','max_runtime_minutes','max_model_calls','max_resumes')},
  'effective':effective_settings(variant,policy),'candidate_selection':'bounded internal candidate-bound critic; no external-score best-of'}
 marker=output/'mixed_ablation_mode.json'
 if args.resume:
  if not marker.is_file()or json.loads(marker.read_text())!=receipt:raise ValueError('Resume requires the exact same mixed workflow receipt')
  if not(output/'agent_state.json').is_file():raise ValueError('No resumable state')
  path=output/'v10_result.json'
  if path.is_file():
   result=json.loads(path.read_text())
   if result.get('status')=='complete'or result.get('operation_complete')is True:raise ValueError('Completed workflows cannot be rerolled')
 else:
  if any(output.iterdir()):raise ValueError('Cold mixed workflow requires an empty run directory')
  with marker.open('x')as stream:stream.write(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
 return receipt
