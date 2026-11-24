"""Child-only continuation fixes; original frozen source remains unchanged."""
import json
import re
import types
import unicodedata

from . import mixed_tools as base

def normalized_text(value):
    if not isinstance(value,str):return value
    def decode(match):
        result=json.loads('"'+match.group(0)+'"')
        return match.group(0)if any(0xD800<=ord(c)<=0xDFFF for c in result)else result
    return unicodedata.normalize('NFC',re.sub(r'(?:\\u[0-9a-fA-F]{4})+',decode,value))

def equivalent_chart_elements(expected,by_id):
    return all(e['id']in by_id and all(
      normalized_text(by_id[e['id']].get(k))==normalized_text(v)if k=='text'else by_id[e['id']].get(k)==v
      for k,v in e.items())for e in expected)

def request_method():
    mixed=base.mixed
    source=mixed._source(mixed.v3.NativeSolFigureHarness._request,'v3_request')
    source=mixed._once(source,
      '    attempt_delays = list((0, 0) if guarded_dispatch else (0, 2, 6, 14))',
      '    attempt_delays = [0] if os.environ.get("SCIFIG_RETRY_OWNER") == "gateway" else list((0, 0) if guarded_dispatch else (0, 2, 6, 14))')
    source=mixed._once(source,
      '            if guarded_dispatch and stream is not None and hasattr(stream, "close"):',
      '            if (guarded_dispatch or os.environ.get("SCIFIG_RETRY_OWNER") == "gateway") and stream is not None and hasattr(stream, "close"):')
    prompt_request=mixed._compile(mixed.v3.NativeSolFigureHarness._request,source,{'V3_CORE_SYSTEM':mixed.MIXED_CORE})
    wrapper=mixed.PromptFirstMixedHarness._request;namespace=dict(wrapper.__globals__)
    namespace['prompt_first_request']=prompt_request
    return types.FunctionType(wrapper.__code__,namespace,wrapper.__name__,wrapper.__defaults__,wrapper.__closure__),prompt_request

class ContinuationHarness(base.MixedToolHarness):
    def __init__(self,**kwargs):
        super().__init__(**kwargs);original=self.backend._validate_scene
        def validate(scene):
            errors=original(scene);by_id={e.get('id'):e for e in scene.get('elements',[])}
            for slot in(self.backend.state.contract or{}).get('visual_slots',[]):
                if slot.get('strategy')!='chart_code':continue
                records=[json.loads(p.read_text())for p in(self.run_dir/'python_charts').glob('*.json')]
                if any(r.get('visual_slot_id')==slot['id']and equivalent_chart_elements(r['elements'],by_id)for r in records):
                    exact='chart_code slot '+str(slot['id'])+' must include exact plot_chart output elements'
                    errors=[e for e in errors if e!=exact]
            return errors
        self.backend._validate_scene=validate

ContinuationHarness._request,PROMPT_REQUEST=request_method()
