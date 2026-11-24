import fs from "node:fs/promises";
import path from "node:path";
import { createPaintCompiler } from "./scene_paint.mjs";

const [, , sceneArg, reportArg] = process.argv;
if(!sceneArg||!reportArg) throw new Error("Usage: node scene_diagnostics.mjs scene.json report.json");
const scene=JSON.parse(await fs.readFile(path.resolve(sceneArg),"utf8"));
const W=Number(scene.canvas.width),H=Number(scene.canvas.height), issues=[];
const elements=scene.elements||[];
const paints=createPaintCompiler(value=>String(value));
for(const item of [{id:"canvas",fill:scene.canvas.background},...elements]){
  for(const value of [item.fill,item.stroke,...(item.runs||[]).map(run=>run.fill)]){
    if(value===undefined)continue;
    try{paints.paint(value,item);}catch(error){issues.push({severity:"error",code:"unsupported_paint",id:item.id,detail:error.message});}
  }
}

for(const item of elements){
  if(["rect","ellipse","text","image"].includes(item.type)){
    const x=Number(item.x),y=Number(item.y),w=Number(item.w),h=Number(item.h);
    if(x<0||y<0||x+w>W||y+h>H) issues.push({severity:"error",code:"out_of_canvas",id:item.id});
  }
  if(item.type==="text"){
    const lines=Array.isArray(item.runs)&&item.runs.length?[item.runs.map(run=>run.text||"").join("")]:Array.isArray(item.lines)?item.lines:String(item.text||"").split("\n");
    const size=Number(item.fontSize??20),w=Number(item.w||0),h=Number(item.h||0);
    const requiredW=Math.max(...lines.map(line=>String(line).length*size*0.53),0);
    const requiredH=lines.length*Number(item.lineHeight||size*1.12);
    if(requiredW>w*1.08) issues.push({severity:"warning",code:"estimated_text_overflow_x",id:item.id,required:Math.round(requiredW),available:w});
    if(requiredH>h*1.08) issues.push({severity:"warning",code:"estimated_text_overflow_y",id:item.id,required:Math.round(requiredH),available:h});
  }
  if(item.type==="connector"){
    const points=item.points||[];
    if(points.length<2) issues.push({severity:"error",code:"connector_missing_path",id:item.id});
    if(points.some(p=>p[0]<0||p[1]<0||p[0]>W||p[1]>H)) issues.push({severity:"error",code:"connector_out_of_canvas",id:item.id});
  }
}

const report={
  schema:"scientific_figure_scene_diagnostics/v1",
  passed:!issues.some(i=>i.severity==="error"),
  summary:{
    element_count:elements.length,
    text_count:elements.filter(e=>e.type==="text").length,
    connector_count:elements.filter(e=>e.type==="connector").length,
    raster_image_count:elements.filter(e=>e.type==="image").length,
    top_level_regions:Number(scene.metadata?.top_level_regions||0),
    warning_count:issues.filter(i=>i.severity==="warning").length,
    error_count:issues.filter(i=>i.severity==="error").length,
  },
  issues,
};
await fs.mkdir(path.dirname(path.resolve(reportArg)),{recursive:true});
await fs.writeFile(path.resolve(reportArg),JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify(report.summary));
