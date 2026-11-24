from __future__ import annotations
from scientific_fig_agent.assembly.svg_rasterizer import render_svg
from scientific_fig_agent.assembly.svg_text import source_text

import argparse
import copy
import json
import math
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import ImageFont


ROOT = Path(__file__).resolve().parents[1]
RENDERER = ROOT / "assembly" / "procedural_scene_renderer.mjs"


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _lines(element: dict[str, Any]) -> list[str]:
    raw = element.get("lines")
    if isinstance(raw, list):
        return [str(line) for line in raw]
    return str(element.get("text") or "").split("\n")


def _rendered_lines(element: dict[str, Any]) -> list[str]:
    """Return the exact visible wording expected from editable text runs."""
    runs = element.get("runs")
    if isinstance(runs, list) and runs and all(isinstance(run, dict) for run in runs):
        visible = "".join(str(run.get("text") or "") for run in runs)
        if visible:
            return visible.split("\n")
    return _lines(element)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_index(svg_path: Path) -> tuple[dict[str, ET.Element], set[str]]:
    root = ET.parse(svg_path).getroot()
    by_id: dict[str, ET.Element] = {}
    markers: set[str] = set()
    for node in root.iter():
        node_id = node.attrib.get("id")
        if node_id:
            by_id[node_id] = node
            if _local_name(node.tag) == "marker":
                markers.add(node_id)
    return by_id, markers


def _font_path(*, bold: bool) -> str | None:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf" if bold else "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    return next((path for path in candidates if Path(path).is_file()), None)


def _font(size: float, *, bold: bool) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = _font_path(bold=bold)
    if path:
        try:
            return ImageFont.truetype(path, max(1, round(size)))
        except OSError:
            pass
    return ImageFont.load_default()


def _measure_line(text: str, size: float, *, bold: bool) -> tuple[float, float]:
    font = _font(size, bold=bold)
    left, top, right, bottom = font.getbbox(text or " ")
    return float(max(0, right - left)), float(max(0, bottom - top))


def _text_glyph_bbox(element: dict[str, Any]) -> tuple[float, float, float, float] | None:
    x = _number(element.get("x"))
    y = _number(element.get("y"))
    w = _number(element.get("w"))
    h = _number(element.get("h"))
    size = _number(element.get("fontSize"), 20.0)
    line_height = _number(element.get("lineHeight"), size * 1.12)
    lines = _lines(element)
    # An explicit empty lines list renders no plain text. Rich runs can
    # still render a line; keep the original line count for its baseline.
    glyph_lines = lines or _rendered_lines(element)
    if not glyph_lines:
        return None
    align = str(element.get("align") or "middle")
    anchor = x if align == "left" else x + w if align == "right" else x + w / 2
    total = line_height * len(lines)
    first_baseline = y + ((h - total) / 2 if h > 0 else 0) + line_height * 0.78
    bounds: list[tuple[float, float, float, float]] = []
    for index, line in enumerate(glyph_lines):
        width, glyph_height = _measure_line(line, size, bold=bool(element.get("bold")))
        left = anchor if align == "left" else anchor - width if align == "right" else anchor - width / 2
        baseline = first_baseline + index * line_height
        bounds.append((left, baseline - max(glyph_height, size * 0.78), left + width, baseline + size * 0.22))
    return (
        min(item[0] for item in bounds),
        min(item[1] for item in bounds),
        max(item[2] for item in bounds),
        max(item[3] for item in bounds),
    )


def _contains(rect: dict[str, Any], x: float, y: float, *, slack: float = 0.0) -> bool:
    return (
        _number(rect.get("x")) - slack <= x <= _number(rect.get("x")) + _number(rect.get("w")) + slack
        and _number(rect.get("y")) - slack <= y <= _number(rect.get("y")) + _number(rect.get("h")) + slack
    )


def _parent_rect(text: dict[str, Any], elements: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    cx = _number(text.get("x")) + _number(text.get("w")) / 2
    cy = _number(text.get("y")) + _number(text.get("h")) / 2
    candidates = []
    for element in elements:
        if element.get("type") != "rect" or not _contains(element, cx, cy, slack=1.0):
            continue
        if _number(element.get("z")) > _number(text.get("z")):
            continue
        same_component = (
            bool(text.get("component_id"))
            and element.get("component_id") == text.get("component_id")
        )
        same_region = (
            bool(text.get("region_id"))
            and element.get("region_id") == text.get("region_id")
        )
        if not (same_component or same_region):
            continue
        area = max(1.0, _number(element.get("w")) * _number(element.get("h")))
        text_area = max(1.0, _number(text.get("w")) * _number(text.get("h")))
        # A nearby swatch/plot cell is not automatically the text's parent,
        # and a whole region is too coarse to be a local refit target.  The
        # intended containing card is normally comparable in area to the text
        # slot.  This rejects both tiny incidental geometry and huge panels.
        if area < text_area * 0.72 or area > text_area * 12.0:
            continue
        candidates.append((0 if same_component else 1, area, element))
    return min(candidates, key=lambda item: (item[0], item[1]))[2] if candidates else None


def _escaped(inner: tuple[float, float, float, float], outer: dict[str, Any], *, padding: float = 0.0) -> bool:
    ox = _number(outer.get("x")) + padding
    oy = _number(outer.get("y")) + padding
    oright = _number(outer.get("x")) + _number(outer.get("w")) - padding
    obottom = _number(outer.get("y")) + _number(outer.get("h")) - padding
    return inner[0] < ox or inner[1] < oy or inner[2] > oright or inner[3] > obottom


def _escape_distance(inner: tuple[float, float, float, float], outer: dict[str, Any]) -> float:
    ox = _number(outer.get("x"))
    oy = _number(outer.get("y"))
    oright = ox + _number(outer.get("w"))
    obottom = oy + _number(outer.get("h"))
    return max(0.0, ox - inner[0], oy - inner[1], inner[2] - oright, inner[3] - obottom)


def _luminance(color: Any, default: float) -> float:
    value = str(color or "").strip().lstrip("#")
    if len(value) == 3:
        value = "".join(char * 2 for char in value)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", value):
        return default
    channels = [int(value[index:index + 2], 16) / 255 for index in (0, 2, 4)]
    linear = [channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4 for channel in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


@dataclass
class FidelityAudit:
    scene_path: Path
    svg_path: Path
    scene: dict[str, Any]
    text_ledger: list[dict[str, Any]]
    edge_ledger: list[dict[str, Any]]
    issues: list[dict[str, Any]]

    @property
    def hard_issues(self) -> list[dict[str, Any]]:
        return [item for item in self.issues if item.get("severity") in {"major", "blocking"}]

    def report(self) -> dict[str, Any]:
        counts = {
            severity: sum(item.get("severity") == severity for item in self.issues)
            for severity in ("blocking", "major", "warning", "advisory")
        }
        return {
            "schema": "scientific_figure_fidelity_guard/v7",
            "scene": str(self.scene_path),
            "svg": str(self.svg_path),
            "accepted": not self.hard_issues,
            "summary": {
                "text_records": len(self.text_ledger),
                "edge_records": len(self.edge_ledger),
                "issue_counts": counts,
                "hard_issue_count": len(self.hard_issues),
                "affected_parent_regions": sorted({
                    str(item.get("region_id")) for item in self.hard_issues if item.get("region_id")
                }),
            },
            "issues": self.issues,
            "repair_policy": {
                "scope": "smallest failing parent component or region",
                "preserve": ["top-level regions", "cross-region topology", "passed parents"],
                "strong_model_escalation": "only after deterministic local repair cannot clear a hard issue",
            },
        }


def audit_scene(scene_path: Path, svg_path: Path) -> FidelityAudit:
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    elements = [item for item in scene.get("elements", []) if isinstance(item, dict)]
    by_id, marker_ids = _xml_index(svg_path)
    text_ledger: list[dict[str, Any]] = []
    edge_ledger: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    for element in elements:
        if element.get("type") != "text":
            continue
        element_id = str(element.get("id") or "")
        ledger_lines = _lines(element)
        expected_lines = _rendered_lines(element)
        svg_node = by_id.get(element_id)
        # A rendered text line may be split into editable ``tspan`` runs for
        # subscripts, superscripts, or mixed emphasis.  ``Element.text`` is
        # empty in that representation even though the visible line is fully
        # preserved.  Flatten each text subtree so the fidelity gate compares
        # visible wording rather than the renderer's internal node shape.
        actual_lines = [] if svg_node is None else [
            source_text(node)
            for node in svg_node.iter()
            if _local_name(node.tag) == "text"
        ]
        glyph_bbox = _text_glyph_bbox(element)
        declared_w = _number(element.get("w"))
        max_width = max((_measure_line(line, _number(element.get("fontSize"), 20), bold=bool(element.get("bold")))[0] for line in expected_lines), default=0)
        parent = _parent_rect(element, elements)
        record = {
            "id": element_id,
            "region_id": element.get("region_id"),
            "component_id": element.get("component_id"),
            "ledger_lines": ledger_lines,
            "expected_lines": expected_lines,
            "rendered_lines": actual_lines,
            "font_size": _number(element.get("fontSize"), 20),
            "declared_bbox": [
                _number(element.get("x")), _number(element.get("y")), declared_w, _number(element.get("h")),
            ],
            "estimated_glyph_bbox": None if glyph_bbox is None else [round(value, 2) for value in glyph_bbox],
            "estimated_max_line_width": round(max_width, 2),
            "parent_rect_id": parent.get("id") if parent else None,
            "exact_text_preserved": actual_lines == expected_lines,
        }
        text_ledger.append(record)
        common = {
            "element_id": element_id,
            "region_id": element.get("region_id"),
            "component_id": element.get("component_id"),
            "parent_rect_id": record["parent_rect_id"],
            "repair_scope": element.get("component_id") or element.get("region_id") or element_id,
        }
        if not expected_lines and str(element.get("text") or "").strip():
            # Do not reinterpret lines=[] as text or silently pass a label
            # which the renderer has suppressed. Preserve the model mistake
            # as a content diagnostic, without inventing glyph geometry.
            issues.append({
                "severity": "blocking", "code": "critical_text_suppressed_by_empty_lines", **common,
                "declared_text": str(element["text"]), "expected": expected_lines,
                "actual": actual_lines,
                "reason": "Explicit empty lines overrides nonempty text in the renderer",
            })
        if svg_node is None:
            issues.append({"severity": "blocking", "code": "critical_text_missing", **common})
        elif actual_lines != expected_lines:
            issues.append({
                "severity": "blocking", "code": "critical_text_changed", **common,
                "expected": expected_lines, "actual": actual_lines,
            })
        if declared_w > 0 and max_width > declared_w - 2:
            # Font metrics differ slightly between SVG/PPT/browser backends.
            # Small overruns are review warnings; only a substantial overrun is
            # allowed to trigger an automatic local refit.
            width_ratio = max_width / max(1.0, declared_w)
            issues.append({
                # SVG text is not clipped by its declared bbox. Width overflow
                # becomes a hard defect only when the actual glyphs also leave
                # a contrast-bearing parent; that is checked below.
                "severity": "warning",
                "code": "text_real_width_exceeds_slot", **common,
                "required_width": round(max_width + 4, 2), "available_width": declared_w,
                "width_ratio": round(width_ratio, 3),
            })
        if glyph_bbox is not None and parent is not None and _escaped(glyph_bbox, parent):
            distance = _escape_distance(glyph_bbox, parent)
            text_luma = _luminance(element.get("fill"), 0.1)
            parent_luma = _luminance(parent.get("fill"), 0.95)
            contrast_boundary = text_luma > 0.72 and parent_luma < 0.55
            materially_misaligned = distance > max(8.0, _number(element.get("fontSize"), 20) * 0.65)
            issues.append({
                "severity": "major" if contrast_boundary or materially_misaligned else "warning",
                "code": "text_glyphs_escape_parent", **common,
                "estimated_glyph_bbox": record["estimated_glyph_bbox"],
                "parent_bbox": [parent.get("x"), parent.get("y"), parent.get("w"), parent.get("h")],
                "escape_distance": round(distance, 2),
                "contrast_boundary": contrast_boundary,
            })
        if _number(element.get("fontSize"), 20) < 11:
            issues.append({"severity": "advisory", "code": "text_below_preferred_readability", **common})

    marker_pattern = re.compile(r"url\(#([^\)]+)\)")
    for element in elements:
        if element.get("type") != "connector":
            continue
        element_id = str(element.get("id") or "")
        svg_node = by_id.get(element_id)
        explicit = "arrow" in element
        expected_arrow = element.get("arrow") is True
        marker_end = None if svg_node is None else svg_node.attrib.get("marker-end")
        marker_match = marker_pattern.fullmatch(marker_end or "")
        marker_id = marker_match.group(1) if marker_match else None
        points = element.get("points") if isinstance(element.get("points"), list) else []
        nonzero = len(points) >= 2 and any(
            math.dist([_number(points[0][0]), _number(points[0][1])], [_number(point[0]), _number(point[1])]) > 0.1
            for point in points[1:] if isinstance(point, list) and len(point) >= 2
        )
        record = {
            "id": element_id,
            "region_id": element.get("region_id"),
            "component_id": element.get("component_id"),
            "layout_role": element.get("layout_role"),
            "arrow_explicit": explicit,
            "arrow_expected": expected_arrow,
            "svg_path_present": svg_node is not None,
            "marker_end": marker_end,
            "marker_resolves": marker_id in marker_ids if marker_id else not expected_arrow,
            "nonzero_path": nonzero,
        }
        edge_ledger.append(record)
        common = {
            "element_id": element_id,
            "region_id": element.get("region_id"),
            "component_id": element.get("component_id"),
            "repair_scope": element.get("component_id") or element.get("region_id") or element_id,
        }
        if svg_node is None or not nonzero:
            issues.append({"severity": "blocking", "code": "semantic_edge_missing_or_zero_length", **common})
        if not explicit:
            issues.append({
                "severity": "advisory", "code": "connector_direction_not_explicit", **common,
                "reason": "V7 treats omitted arrow as a non-directional vector primitive",
            })
        if expected_arrow and not marker_end:
            issues.append({"severity": "blocking", "code": "required_arrowhead_missing", **common})
        elif expected_arrow and marker_id not in marker_ids:
            issues.append({
                "severity": "blocking", "code": "required_arrowhead_marker_unresolved", **common,
                "marker_id": marker_id,
            })
        elif not expected_arrow and marker_end:
            issues.append({"severity": "major", "code": "unexpected_arrowhead_on_nondirectional_primitive", **common})

    return FidelityAudit(scene_path, svg_path, scene, text_ledger, edge_ledger, issues)


def _fit_text(element: dict[str, Any], parent: dict[str, Any] | None) -> None:
    size = _number(element.get("fontSize"), 20)
    padding = max(1.0, min(8.0, size * 0.28))
    if parent is not None:
        if _number(parent.get("h")) <= size * 2.0:
            padding = 1.0
        element["x"] = round(_number(parent.get("x")) + padding, 2)
        element["w"] = round(max(8.0, _number(parent.get("w")) - 2 * padding), 2)
        element["align"] = "middle"
        py = _number(parent.get("y")) + padding
        ph = max(8.0, _number(parent.get("h")) - 2 * padding)
        current_y = _number(element.get("y"))
        current_h = _number(element.get("h"))
        if current_y < py or current_y + current_h > py + ph:
            element["y"] = round(py, 2)
            element["h"] = round(ph, 2)
    width = max(8.0, _number(element.get("w")) - 2)
    floor = min(size, 10.0)
    while size > floor:
        required = max((_measure_line(line, size, bold=bool(element.get("bold")))[0] for line in _lines(element)), default=0)
        if required <= width:
            break
        size -= 0.5
    element["fontSize"] = round(max(floor, size), 1)


def repair_scene(audit: FidelityAudit) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    repaired = copy.deepcopy(audit.scene)
    elements = [item for item in repaired.get("elements", []) if isinstance(item, dict)]
    by_id = {str(item.get("id")): item for item in elements}
    actions: list[dict[str, Any]] = []
    affected_text_ids = {
        str(issue.get("element_id"))
        for issue in audit.hard_issues
        if str(issue.get("code")).startswith("text_")
    }
    for element_id in sorted(affected_text_ids):
        element = by_id.get(element_id)
        if not element or element.get("type") != "text":
            continue
        before = {key: element.get(key) for key in ("x", "y", "w", "h", "fontSize", "align")}
        parent = _parent_rect(element, elements)
        _fit_text(element, parent)
        after = {key: element.get(key) for key in before}
        if before != after:
            actions.append({
                "action": "local_text_refit",
                "element_id": element_id,
                "parent_rect_id": parent.get("id") if parent else None,
                "before": before,
                "after": after,
            })
    # The renderer now materializes every explicitly requested marker and never
    # guesses directionality for an omitted arrow field. No layout or topology
    # change is needed for connector repair.
    for issue in audit.hard_issues:
        if issue.get("code") in {"required_arrowhead_missing", "required_arrowhead_marker_unresolved"}:
            actions.append({
                "action": "renderer_marker_materialization",
                "element_id": issue.get("element_id"),
                "topology_changed": False,
            })
    return repaired, actions


def write_audit(audit: FidelityAudit, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "critical_text_ledger.json").write_text(
        json.dumps(audit.text_ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "semantic_edge_ledger.json").write_text(
        json.dumps(audit.edge_ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "v7_fidelity_report.json").write_text(
        json.dumps(audit.report(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def render_repair(audit: FidelityAudit, output_dir: Path) -> FidelityAudit:
    output_dir.mkdir(parents=True, exist_ok=True)
    repaired, actions = repair_scene(audit)
    # Scene image paths are relative to the original run directory.  The V7
    # shadow artifact lives elsewhere, so make only those source references
    # absolute; this does not alter their pixels or editability policy.
    for element in repaired.get("elements", []):
        if isinstance(element, dict) and element.get("type") == "image" and element.get("src"):
            source = Path(str(element["src"]))
            if not source.is_absolute():
                element["src"] = str((audit.scene_path.parent / source).resolve())
    scene_path = output_dir / "scene.json"
    svg_path = output_dir / "final.svg"
    png_path = output_dir / "final.png"
    scene_path.write_text(json.dumps(repaired, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    subprocess.run(["node", str(RENDERER), str(scene_path), str(svg_path)], check=True, timeout=120)
    render_svg(svg_path, png_path)
    repaired_audit = audit_scene(scene_path, svg_path)
    write_audit(repaired_audit, output_dir)
    (output_dir / "v7_repair_actions.json").write_text(
        json.dumps(actions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    source_png = audit.scene_path.parent / "final.png"
    if source_png.is_file():
        shutil.copy2(source_png, output_dir / "before.png")
    return repaired_audit


def main() -> int:
    parser = argparse.ArgumentParser(description="V7 text and connector fidelity guard")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = (args.output_dir or run_dir / "v7_fidelity").resolve()
    audit = audit_scene(run_dir / "scene.json", run_dir / "final.svg")
    write_audit(audit, output_dir)
    final = render_repair(audit, output_dir / "repaired") if args.repair else audit
    print(json.dumps(final.report()["summary"], ensure_ascii=False))
    return 0 if final.report()["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
