"""Prompt-first native harness with typed, bounded local-material tools.

Source modules remain frozen. This derivative enables the already reviewed
mixed route, adds the same point-format compatibility as the native Qwen arm,
and replaces only the local icon client with an authenticated loopback proxy.
"""
from copy import deepcopy
import base64
import hashlib
import json
import os
from pathlib import Path
import threading
import types
import urllib.request

from . import prompt_first_mixed_v10 as mixed
from . import sketchless_v10_v2 as points
from .chart_tool import SCHEMA as CHART_SCHEMA, create_chart

POLICY=('This experiment has NO initial whole-figure sketch. Preserve editable native SVG text, boxes, arrows, graphs and scientific topology. '
 'Choose a renderer by reading function: quantitative line/scatter/bar plots with explicit data use plot_chart (Python calculates native SceneSpec marks, not an image model); '
 'ordinary diagram geometry remains native_vector; at most TWO distinct necessary local icon/illustration assets per case use image2_icon. '
 'image2_icon is a legacy schema name: the declared local image route uses the Qwen-Image-2.1 policy; the supervisor supplies the deployment model. '
 'Use a single semantic object per generated asset, no text/labels/connectors/chart/whole panel/slide/poster. There is no requirement to generate an icon or plot in every figure. '
 'Do not invent empirical chart values. Numeric data needs an exact quote from the original prompt; otherwise use an explicitly labelled schematic. '
 'A chart_code slot must call plot_chart and include its exact elements in the scene; native topology graphs and matrices may stay native_vector. '
 'All existing contract, render, critic, repair and delivery budgets remain in force. No asset redraw retries or new full rollouts.')

class LoopbackImageClient:
    def __init__(self,harness):self.harness=harness;self.context=threading.local();self.last_image_generation=None
    def generate_image(self,prompt,destination,*,size='1024x1024',reference_paths=None,**kwargs):
        if reference_paths:raise mixed.VariantCompatibilityError('No source or reference image exists in this arm')
        slot_id=getattr(self.context,'slot_id',None)
        if not slot_id:raise mixed.VariantCompatibilityError('Image generation requires the active saved local icon slot')
        h=self.harness;slot=h._contract_visual_slot(slot_id)
        if not slot or slot.get('strategy')!='image2_icon' or not h._asset_native_checkpoint().get('ready'):
            raise mixed.VariantCompatibilityError('Accepted local slot and native checkpoint required before image dispatch')
        contract_path=h.run_dir/'figure_contract.json'
        payload={'visual_slot_id':slot_id,'asset_id':Path(destination).stem,'prompt':prompt,
          'contract_sha256':hashlib.sha256(contract_path.read_bytes()).hexdigest(),
          'native_checkpoint_ready':True,'model':h.backend.image_model}
        base=os.environ['SCIFIG_API_BASE_URL'];nonce=os.environ['SCIFIG_API_KEY']
        request=urllib.request.Request(base+'/local-icon/generate',data=json.dumps(payload,ensure_ascii=False).encode(),
          headers={'Authorization':'Bearer '+nonce,'Content-Type':'application/json'},method='POST')
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request,timeout=330)as response:result=json.loads(response.read(40*1024*1024))
        if result.get('status')!='completed':
            from scientific_fig_agent.api.client import ImageExecutionUncertain
            if result.get('status')=='transport_unknown':raise ImageExecutionUncertain('Local icon execution/billing unknown; no automatic replay')
            error=RuntimeError('Local image request did not complete: '+str(result.get('status')))
            error._scifig_image_no_retry=True;error._scifig_dispatch_attempted=True
            raise error
        raw=base64.b64decode(result.pop('b64_json'),validate=True)
        if hashlib.sha256(raw).hexdigest()!=result['image_sha256']:raise mixed.VariantCompatibilityError('Local icon response hash mismatch')
        destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():raise mixed.VariantCompatibilityError('Do not overwrite an existing local icon')
        with destination.open('xb')as stream:stream.write(raw)
        # Adapt one real completed provider request to the existing icon-pool
        # provenance schema. This is one attempt, never a synthetic retry.
        self.last_image_generation={**result,'model':h.backend.image_model,
          'completed_attempt':1,'retry_limit':1,'attempt_history':[{
            'attempt':1,'status':'success','request_id':result.get('request_id'),
            'receipt_path':result.get('receipt_path'),'provenance_path':result.get('provenance_path'),
            'model':h.backend.image_model,'source_image_sha256':result['image_sha256']} ]}
        return destination

class MixedToolHarness(mixed.PromptFirstMixedHarness):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        points.install_point_compatibility(self.backend,self.run_dir)
        self.backend.image_client=LoopbackImageClient(self)
        save=self.backend._save_contract;validate=self.backend._validate_scene;original_icon=self.backend._generate_icon
        def save_contract(args):
            contract=args.get('contract')or{}
            slots=[s for s in contract.get('visual_slots',[])if s.get('strategy')=='image2_icon']
            unique={(s.get('family_key'),s.get('variant_key'))for s in slots}
            if len(unique)>2:return {'ok':False,'errors':['This pilot allows at most2 unique local icon assets; simplify/reuse the scientific design.'],'dispatch_attempted':False}
            return save(args)
        def validate_scene(scene):
            errors=validate(scene);by_id={e.get('id'):e for e in scene.get('elements',[])}
            for slot in(self.backend.state.contract or{}).get('visual_slots',[]):
                if slot.get('strategy')!='chart_code':continue
                records=[json.loads(p.read_text())for p in(self.run_dir/'python_charts').glob('*.json')]
                if not any(r.get('visual_slot_id')==slot['id']and all(
                    e['id']in by_id and all(by_id[e['id']].get(key)==value for key,value in e.items())
                    for e in r['elements'])for r in records):
                    errors.append('chart_code slot '+str(slot['id'])+' must include exact plot_chart output elements')
            return errors
        def icon(args):
            result=original_icon(args)
            if result.get('ok'):
                path=self.run_dir/result['scene_src'];generation=dict(result.get('generation')or{})
                generation['postprocessing']={'operation':'existing_edge_connected_white_background_cleanup','final_icon_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                result['generation']=generation
            return result
        self.backend._save_contract=save_contract;self.backend._validate_scene=validate_scene;self.backend._generate_icon=icon
        (self.run_dir/'tool_routing.json').write_text(json.dumps({'schema':'native-mixed-tool-policy/v1',
          'initial_sketch':False,'image_model':self.backend.image_model,'maximum_local_image_assets':2,
          'chart_renderer':'python_native_chart','icons':'configured local image generation only','text_boxes_connectors':'native SVG',
          'whole_figure_image_allowed':False,'routing_guidance':POLICY},ensure_ascii=False,indent=2)+'\n')

    def _generate_or_reuse_icon_legacy(self,args):
        self.backend.image_client.context.slot_id=args.get('visual_slot_id')
        try:return super()._generate_or_reuse_icon_legacy(args)
        finally:self.backend.image_client.context.slot_id=None

    def _plot_chart(self,args):
        try:return create_chart(args,self.backend.state.contract or{},self._semantic_authority(),self.run_dir/'python_charts')
        except(ValueError,TypeError,KeyError)as exc:return {'ok':False,'error':str(exc),'dispatch_attempted':False,'renderer':'python_native_chart'}

    def _tool_defs(self):
        definitions=super()._tool_defs()
        definitions['plot_chart']=mixed.v3.ToolDef('plot_chart','Use restricted Python to calculate native editable axes/labels/data marks from explicit series. Returns exact SceneSpec elements to include in write_scene/patch_scene; does not call a model or mutate the scene.',deepcopy(CHART_SCHEMA),self._plot_chart,True)
        return definitions

    def _available_names(self):
        names=super()._available_names()
        if self._phase()=='assets_and_build' or(self._phase()=='local_repair'and any(n in names for n in('patch_scene','rebuild_components','replace_region_assembly'))):names.append('plot_chart')
        return list(dict.fromkeys(names))

    def _stage_prompt(self):return super()._stage_prompt()+'\n\n'+POLICY
    def _initial_user_message(self):
        result=super()._initial_user_message();result['content'].append({'type':'text','text':POLICY});return result

def main():
    func=mixed._make_main();namespace=dict(func.__globals__);namespace['SourceFirstBoundedFigureHarness']=MixedToolHarness
    types.FunctionType(func.__code__,namespace,func.__name__,func.__defaults__,func.__closure__)()

if __name__=='__main__':main()
