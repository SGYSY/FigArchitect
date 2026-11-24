"""Restricted Python data-to-native-chart tool; no arbitrary code or raster plot.

The supplied series and source quotation are persisted. Quantitative values
must cite the original prompt; explicitly synthetic schematic values are
marked in native text. This tool does not invent measurements or call a model.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

COLORS = ('#2878B5', '#E1812C', '#359C7D')

SCHEMA = {'type':'object','additionalProperties':False,'properties':{
 'visual_slot_id':{'type':'string'},'kind':{'type':'string','enum':['line','scatter','bar']},
 'bbox':{'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4},
 'series':{'type':'array','minItems':1,'maxItems':3,'items':{'type':'object','additionalProperties':False,'properties':{
   'name':{'type':'string'},'points':{'type':'array','minItems':1,'maxItems':32,'items':{'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2}}},'required':['name','points']}},
 'x_label':{'type':'string'},'y_label':{'type':'string'},
 'schematic':{'type':'boolean'},'data_source_quote':{'type':'string'}},
 'required':['visual_slot_id','kind','bbox','series','x_label','y_label','schematic','data_source_quote']}

def create_chart(args, contract, original_prompt, output_dir):
    slot=next((s for s in contract.get('visual_slots',[])if s.get('id')==args.get('visual_slot_id')),None)
    if not slot or slot.get('strategy')!='chart_code' or slot.get('category')!='chart':
        raise ValueError('plot_chart requires a saved chart/chart_code visual slot')
    quote=args.get('data_source_quote','')
    schematic=args.get('schematic') is True
    if not schematic and (not isinstance(quote,str)or len(quote.strip())<4 or quote not in original_prompt):
        raise ValueError('Quantitative plot requires an exact source quotation from the original prompt')
    kind=args.get('kind');series=args.get('series')
    if kind not in {'line','scatter','bar'}or not isinstance(series,list)or not 1<=len(series)<=3:
        raise ValueError('Only line/scatter/bar with1-3 explicit series are available')
    finite=lambda n:type(n)in(int,float)and math.isfinite(n)
    bbox=args.get('bbox')
    if not isinstance(bbox,list)or len(bbox)!=4 or not all(finite(n)for n in bbox):raise ValueError('Finite bbox required')
    x,y,w,h=bbox
    if w<180 or h<130:raise ValueError('Native chart needs at least180x130 scene units')
    component=next((c for c in contract.get('components',[])if c.get('id')==slot.get('component_id')),None)
    if component and isinstance(component.get('bbox'),list):
        cx,cy,cw,ch=component['bbox']
        if x<cx or y<cy or x+w>cx+cw or y+h>cy+ch:raise ValueError('Chart escapes its declared component')
    points=[]
    for s in series:
        pp=s.get('points')
        if not isinstance(pp,list)or not 1<=len(pp)<=32 or any(not isinstance(p,list)or len(p)!=2 or not all(finite(n)for n in p)for p in pp):
            raise ValueError('Explicit finite[x,y] pairs required, max32 per series')
        points.extend(pp)
    if not schematic:
        numeric_tokens={float(value)for value in re.findall(r'(?<![A-Za-z0-9_.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',quote)}
        if any(float(value)not in numeric_tokens for point in points for value in point):
            raise ValueError('Every nonschematic series coordinate must appear as a numeric token in the exact source quote')
    xs=[p[0]for p in points];ys=[p[1]for p in points]
    xmin,xmax=min(xs),max(xs);ymin,ymax=min(ys),max(ys)
    if kind=='bar':ymin=min(0,ymin);ymax=max(0,ymax)
    if xmin==xmax:xmin-=.5;xmax+=.5
    if ymin==ymax:ymin-=.5;ymax+=.5
    left,top,right,bottom=x+46,y+24,x+w-12,y+h-38
    xx=lambda n:left+(n-xmin)/(xmax-xmin)*(right-left)
    yy=lambda n:bottom-(n-ymin)/(ymax-ymin)*(bottom-top)
    encoded=json.dumps(args,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    digest=hashlib.sha256(encoded).hexdigest();prefix='chart_'+re.sub(r'[^A-Za-z0-9_]','_',slot['id'])[:25]+'_'+digest[:8]
    elements=[]
    def add(t,**kw):
        elements.append({'id':prefix+'_'+str(len(elements)),'type':t,'region_id':slot['region_id'],
          'component_id':slot['component_id'],'z':5,'layout_role':'content',**kw})
    def line(a,b,color='#536476',width=1.2):add('connector',points=[a,b],stroke=color,strokeWidth=width,arrow=False)
    def text(txt,tx,ty,tw=90,th=18):add('text',x=tx,y=ty,w=tw,h=th,text=str(txt),fontSize=11,fill='#33485C',align='left')
    line([left,top],[left,bottom]);line([left,bottom],[right,bottom])
    for i in range(3):
        xv=xmin+(xmax-xmin)*i/2;yv=ymin+(ymax-ymin)*i/2
        line([xx(xv),bottom],[xx(xv),bottom+4]);text(format(xv,'.3g'),xx(xv)-13,bottom+5,50)
        line([left-4,yy(yv)],[left,yy(yv)]);text(format(yv,'.3g'),x+2,yy(yv)-7,42)
    text(args.get('x_label',''),left+(right-left)/3,y+h-17,(right-left)*2/3)
    text(args.get('y_label',''),x+2,y+2,w-4)
    if schematic:text('Schematic',right-74,top-16,74)
    for index,s in enumerate(series):
        color=COLORS[index];pp=s['points']
        if kind=='line':
            for a,b in zip(pp,pp[1:]):line([xx(a[0]),yy(a[1])],[xx(b[0]),yy(b[1])],color,2)
        for p in pp:
            if kind=='bar':
                bw=min(20,(right-left)/max(1,len(pp)*len(series))*0.55);bx=xx(p[0])+index*bw-bw*len(series)/2
                by=yy(max(0,p[1]));bh=abs(yy(p[1])-yy(0))
                add('rect',x=bx,y=by,w=bw,h=max(.1,bh),fill=color,stroke='none')
            else:add('ellipse',x=xx(p[0])-2.7,y=yy(p[1])-2.7,w=5.4,h=5.4,fill=color,stroke='none')
        if len(series)>1:text(s['name'],left+index*(right-left)/len(series),top+2,(right-left)/len(series))
    record={'schema':'python-native-chart/v1','renderer':'python_native_chart','external_library':'none',
      'scientific_data_supplied_by_controller':True,'schematic':schematic,'source_quote':quote,
      'source_validation':'exact quotation plus numeric-token inclusion; a consistency proxy, not scientific ground-truth validation',
      'spec':deepcopy(args),'spec_sha256':digest,'axis_limits':[xmin,xmax,ymin,ymax],
      'visual_slot_id':slot['id'],'elements':elements,'element_ids':[e['id']for e in elements],
      'all_axes_labels_marks_native':True,'model_or_image_calls':0}
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    path=output_dir/(digest+'.json')
    if not path.exists():path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    return {'ok':True,'renderer':'python_native_chart','path':str(path),'visual_slot_id':slot['id'],
      'spec_sha256':digest,'schematic':schematic,'elements':elements,
      'instruction':'Include these exact native elements in the next write_scene/patch_scene; the tool does not mutate a reviewed scene.'}
