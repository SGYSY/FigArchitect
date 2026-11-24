"""Mechanical, nonsemantic conditioning for retrieved scientific references.

Source panels remain audit material. Only finite visual parameters and a newly
drawn palette/line/geometry/type specimen may enter generation or visual review.
No source crop, text recognition, model call or original spatial pattern is used.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import tempfile
from typing import Any

from PIL import Image, ImageDraw, ImageFont

VERSION = "nonsemantic-reference-conditioning/v1"
BOARD_SIZE = (1200, 520)
_COLOR = re.compile(r"#[0-9a-fA-F]{6}\Z")
_READING = {"left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top", "radial"}


def _encoded(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",delete=False) as stream:
        temporary=Path(stream.name)
        stream.write(data)
    try:temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)


def _number(value: Any, default: float, lower: float, upper: float) -> float:
    return float(value) if type(value) in (int, float) and math.isfinite(value) and lower <= value <= upper else float(default)


def _colors(value: Any) -> list[str]:
    if isinstance(value, str):
        value = re.findall(r"#[0-9a-fA-F]{6}(?![0-9a-fA-F])", value)
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(x.upper() for x in value if isinstance(x, str) and _COLOR.fullmatch(x)))[:7]


def safe_style(value: Any) -> dict:
    """Project untrusted transfer metadata; no free text survives this boundary."""
    value = value if isinstance(value, dict) else {}
    line = value.get("line_and_border_language", "")
    line = line.lower() if isinstance(line, str) else ""
    typography = value.get("typography", "")
    typography = typography.lower() if isinstance(typography, str) else ""
    font = value.get("font_family")
    if not isinstance(font,str) or font not in {"sans_serif", "serif"}:
        font = "serif" if "serif" in typography and "sans" not in typography else "sans_serif"
    return {"background":_colors(value.get("background"))[:1] or ["#FFFFFF"],
            "palette":_colors(value.get("palette")) or ["#4A86A8", "#DAB7A5", "#B9D7CB"],
            "ink":(_colors([value.get("ink")]) or ["#25313C"])[0],
            "stroke_width_px":_number(value.get("stroke_width_px"), 2 if "thin" in line else 5 if "thick" in line else 3, 1, 8),
            "corner_radius_px":_number(value.get("corner_radius_px"), 14 if "round" in line else 0, 0, 30),
            "font_family":font,
            "arrowhead":"open" if value.get("arrowhead") == "open" else "filled"}


def safe_structure(value: Any) -> dict:
    value = value if isinstance(value, dict) else {}
    result = {}
    order = value.get("reading_order")
    if isinstance(order, str):
        order = re.sub(r"[ -]+", "_", order.strip().lower())
        if order in _READING: result["reading_order"] = order
    for key in ("panel_count", "column_count", "row_count"):
        if type(value.get(key)) is int and 1 <= value[key] <= 12: result[key] = value[key]
    for key in ("whitespace_fraction", "primary_area_fraction"):
        if type(value.get(key)) in (int, float) and math.isfinite(value[key]) and 0 <= value[key] <= 1:
            result[key] = float(value[key])
    # No entities, connector endpoints, arbitrary descriptions, or graph edges
    # are transferred from another paper into the task's scientific topology.
    return result


def safe_executable_style(value: Any) -> dict:
    """StyleSpec can be reference-derived too: no free-form notes may return."""
    if not isinstance(value,dict):return {}
    result={}
    for key,allowed in {
        "authority":{"reference","paper_conservative"},
        "style_family":{"restrained_academic","flat_vector","technical_schematic","editorial_infographic","biological_illustration"},
        "title_policy":{"none","compact","prominent"},
        "panel_policy":{"minimal","selective","card_based"},
    }.items():
        item=value.get(key)
        if isinstance(item,str) and item in allowed:result[key]=item
    font=value.get("font_family")
    if isinstance(font,str):
        if font in {"Arial","Helvetica","sans-serif","Arial, Helvetica, sans-serif","DejaVu Sans"}:
            result["font_family"]=font
        elif font in {"Times New Roman","serif","DejaVu Serif"}:result["font_family"]=font
    for key in ("background","text_color","muted_text_color","line_color","panel_fill","secondary_fill"):
        colors=_colors([value.get(key)])
        if colors:result[key]=colors[0]
    accents=_colors(value.get("accent_colors"))
    if accents:result["accent_colors"]=accents[:4]
    for key,(lower,upper) in {"container_corner_radius":(0,16),"module_corner_radius":(0,14),
        "stroke_width":(.6,2.5),"connector_width":(.8,3),"max_accent_colors":(1,4)}.items():
        item=value.get(key)
        if type(item) in (int,float) and math.isfinite(item) and lower<=item<=upper:
            result[key]=int(item) if key=="max_accent_colors" else float(item)
    for key in ("allow_gradients","allow_shadows","allow_decorative_icons"):
        if type(value.get(key)) is bool:result[key]=value[key]
    return result


def project_references(references: Any, styles: Any = None) -> dict:
    if not isinstance(references, dict):
        references = {"figure":references, "style":styles or []}
    selected = references.get("selected_references") or {}
    if not isinstance(selected, dict): selected = {}
    projected = {"conditioning_policy":{"version":VERSION,
        "semantic_authority":"scientific_content_contract",
        "structure_delivery":"role_safe_topology_parameters", "style_delivery":"nonsemantic_style_board"}}
    for role in ("structure_reference", "style_reference"):
        item = selected.get(role)
        if not isinstance(item, dict): continue
        spec = item.get("transfer_spec")
        projected[role] = {"transfer_spec":safe_structure(spec) if role == "structure_reference" else safe_style(spec)}
    return {"selected_references":projected, "figure":[], "style":[], "skill":[]}


def _pixel_style(path: Path, spec: Any) -> dict:
    params = safe_style(spec)
    with Image.open(path) as source:
        # Palette extraction discards coordinates and text/image geometry.
        rgba=source.convert("RGBA")
        image=Image.alpha_composite(Image.new("RGBA",rgba.size,"white"),rgba).convert("RGB")
        image.thumbnail((384,384), Image.Resampling.LANCZOS)
        pixels = list((getattr(image,"get_flattened_data",None) or image.getdata)())
        corners = [image.getpixel(p) for p in ((0,0),(image.width-1,0),(0,image.height-1),(image.width-1,image.height-1))]
        background = tuple(int(median(c[i] for c in corners)) for i in range(3))
        quantized = image.quantize(colors=16, method=Image.Quantize.MEDIANCUT)
        palette = quantized.getpalette()
        ordered = sorted(quantized.getcolors() or [], key=lambda row:(-row[0],row[1]))
        fills=[]
        for _,index in ordered:
            color = tuple(palette[index*3:index*3+3])
            if max(color)-min(color) < 18 or sum(abs(a-b) for a,b in zip(color,background)) < 70: continue
            if all(sum((a-b)**2 for a,b in zip(color,prior)) > 900 for prior in fills): fills.append(color)
            if len(fills)==7: break
        dark = [p for p in pixels if max(p) < 120 and max(p)-min(p) < 55]
        if dark: params["ink"] = "#"+"".join(f"{int(median(p[i] for p in dark)):02X}" for i in range(3))
        params["background"] = ["#"+"".join(f"{c:02X}" for c in background)]
        if fills: params["palette"] = ["#"+"".join(f"{c:02X}" for c in color) for color in fills]
    return params


def _font(family: str, size: int):
    options = (["DejaVuSerif.ttf", "/System/Library/Fonts/Supplemental/Times New Roman.ttf"] if family == "serif" else
               ["DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"])
    for name in options:
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    try: return ImageFont.load_default(size=size)
    except TypeError: return ImageFont.load_default()


def _render_board(params: dict) -> bytes:
    params = safe_style(params)
    board = Image.new("RGB",BOARD_SIZE,params["background"][0])
    draw = ImageDraw.Draw(board)
    colors,ink,width = params["palette"],params["ink"],int(round(params["stroke_width_px"]))
    for i,color in enumerate(colors):
        x=50+i*156
        draw.rounded_rectangle((x,35,x+120,110),radius=int(params["corner_radius_px"]),fill=color,outline=ink,width=width)
    # Every location, glyph and shape is authored here, never copied/cropped
    # from source pixels. No scientific labels or source panel topology survive.
    for i,weight in enumerate((width,max(1,width-1),min(8,width+1))):
        y=175+i*45
        draw.line((55,y,430,y),fill=ink,width=weight)
        head=[(430,y),(413,y-8),(413,y+8)]
        if params["arrowhead"]=="filled":draw.polygon(head,fill=ink)
        else:draw.line((413,y-8,430,y,413,y+8),fill=ink,width=weight)
    for i in range(8):draw.line((540+i*23,175,551+i*23,175),fill=ink,width=width)
    draw.line((540,240,720,240,720,200),fill=ink,width=width)
    draw.polygon(((720,190),(712,205),(728,205)),fill=ink)
    radius=int(params["corner_radius_px"])
    draw.rounded_rectangle((830,155,970,265),radius=radius,fill=colors[0],outline=ink,width=width)
    draw.ellipse((1015,155,1125,265),fill=colors[-1],outline=ink,width=width)
    for i,size in enumerate((22,34,48)):
        draw.text((65+i*230,365),"Aa",font=_font(params["font_family"],size),fill=ink)
    draw.polygon(((880,350),(820,445),(940,445)),fill=colors[min(1,len(colors)-1)],outline=ink,width=width)
    draw.rounded_rectangle((1000,350,1135,445),radius=radius,fill=colors[0],outline=ink,width=width)
    stream=io.BytesIO();board.save(stream,format="PNG")
    return stream.getvalue()


def _verified_board(path: Path) -> dict | None:
    try:
        meta=json.loads(path.with_suffix(".json").read_text())
        if not isinstance(meta,dict):return None
        if meta.get("schema")!=VERSION or meta.get("board_sha256")!=_sha(path.read_bytes()):return None
        params=safe_style(meta.get("visual_parameters"))
        if _sha(_render_board(params))!=meta["board_sha256"]:return None
        return params
    except (OSError,ValueError,TypeError,KeyError):return None


def style_board(path: Path, output_dir: Path, spec: Any = None) -> tuple[Path,dict]:
    path=Path(path)
    verified=_verified_board(path)
    params=verified if verified is not None else _pixel_style(path,spec)
    data=_render_board(params)
    destination=Path(output_dir)/"reference_conditioning"/f"style_board_{_sha(_encoded(params))[:20]}.png"
    if not destination.is_file() or destination.read_bytes()!=data:_write(destination,data)
    _write(destination.with_suffix(".json"),_encoded({"schema":VERSION,"board_sha256":_sha(data),
        "visual_parameters":params,"source_pixels_copied":False,"source_text_rendered":False,
        "board_size":list(BOARD_SIZE),
        "feature_method":"pixel_color_statistics; allowlisted_transfer_stroke_corner_type; defaults_for_unspecified_features",
        "source_geometry_or_font_recognition":False}))
    return destination,params


def condition_paths(paths: list[Path], output_dir: Path) -> list[Path]:
    """Public legacy boundary: raw panels cannot escape via resizing/fallback."""
    prepared=[];audit=[]
    for value in paths:
        path=Path(value)
        board,params=style_board(path,output_dir)
        if board not in prepared:prepared.append(board)
        audit.append({"source_path":str(path.resolve()),"source_sha256":_sha(path.read_bytes()),
                      "board_path":str(board.resolve()),"board_sha256":_sha(board.read_bytes()),
                      "visual_parameters":params})
    _write(Path(output_dir)/"reference_conditioning"/"path_conditioning.json",_encoded({
        "schema":VERSION,"raw_scientific_panels_sent":False,"inputs":audit}))
    return prepared


def prepare_reference_conditioning(references: Any, output_dir: Path) -> dict:
    output_dir=Path(output_dir)
    selected=references.get("selected_references",{}) if isinstance(references,dict) else {}
    if not isinstance(selected,dict):selected={}
    model=project_references(references)
    paths=[];sources=[]
    for role in ("structure_reference","style_reference"):
        item=selected.get(role)
        if not isinstance(item,dict):continue
        filename=item.get("filename")
        if not filename:continue
        if not isinstance(filename,str) or Path(filename).name!=filename:
            raise ValueError("Materialized reference filename must be a local basename")
        source=output_dir/filename
        if not source.is_file():continue
        sources.append({"role":role,"path":str(source.resolve()),"sha256":_sha(source.read_bytes())})
        if role=="style_reference":
            board,params=style_board(source,output_dir,item.get("transfer_spec"))
            paths.append(board)
            model["selected_references"][role]={"transfer_spec":params}
    manifest={"schema":VERSION,"state":"prepared_not_dispatched","sources":sources,"raw_scientific_panels_sent":False,
              "structure_pixels_sent":False,"model_references":model,
              "boards":[{"path":str(p.resolve()),"sha256":_sha(p.read_bytes())} for p in paths]}
    manifest_path=output_dir/"reference_conditioning"/"manifest.json"
    _write(manifest_path,_encoded(manifest))
    return {"model_references":model,"image_paths":paths,"audit_manifest":manifest_path}
