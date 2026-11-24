from __future__ import annotations

import copy
from typing import Any


def _bbox(value: Any) -> list[float]:
    try:
        values = [float(item) for item in value]
        return values if len(values) == 4 else [0.0, 0.0, 1.0, 1.0]
    except (TypeError, ValueError):
        return [0.0, 0.0, 1.0, 1.0]


def _intersection_area(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _largest_empty_slot(region: list[float], occupied: list[list[float]]) -> list[float]:
    x, y, w, h = region
    margin = max(6.0, min(w, h) * 0.02)
    title = min(max(34.0, h * 0.1), 64.0)
    content = [x + margin, y + title, max(1.0, w - 2 * margin), max(1.0, h - title - margin)]
    cols, rows = 10, 8
    cell_w, cell_h = content[2] / cols, content[3] / rows
    blocked = [[False] * cols for _ in range(rows)]
    for row in range(rows):
        for col in range(cols):
            cell = [content[0] + col * cell_w, content[1] + row * cell_h, cell_w, cell_h]
            blocked[row][col] = any(_intersection_area(cell, box) > cell_w * cell_h * 0.18 for box in occupied)
    best = (0, 0, 1, 1, 0.0)
    for r1 in range(rows):
        for c1 in range(cols):
            if blocked[r1][c1]:
                continue
            for r2 in range(r1, rows):
                for c2 in range(c1, cols):
                    if any(blocked[rr][cc] for rr in range(r1, r2 + 1) for cc in range(c1, c2 + 1)):
                        continue
                    area = (r2 - r1 + 1) * (c2 - c1 + 1)
                    if area > best[4]:
                        best = (r1, c1, r2, c2, float(area))
    r1, c1, r2, c2, _ = best
    return [
        round(content[0] + c1 * cell_w, 2),
        round(content[1] + r1 * cell_h, 2),
        round((c2 - c1 + 1) * cell_w, 2),
        round((r2 - r1 + 1) * cell_h, 2),
    ]


def semantic_capacity_plan(
    scene: dict[str, Any], semantic_report: dict[str, Any] | None = None
) -> dict[str, Any]:
    regions = {str(item.get("id")): item for item in scene.get("regions", []) if isinstance(item, dict)}
    components = [item for item in scene.get("components", []) if isinstance(item, dict)]
    elements = [item for item in scene.get("elements", []) if isinstance(item, dict)]
    blocking_by_region: dict[str, list[str]] = {}
    for item in (semantic_report or {}).get("blocking_regions", []):
        if isinstance(item, dict):
            blocking_by_region[str(item.get("region_id") or "")] = [str(v) for v in item.get("claim_ids", [])]
    critical_components_by_region: dict[str, set[str]] = {}
    for item in (semantic_report or {}).get("claim_reviews", []):
        if not isinstance(item, dict) or item.get("priority") != "critical":
            continue
        region_id = str(item.get("region_id") or "")
        component_id = str(item.get("component_id") or "")
        if region_id and component_id:
            critical_components_by_region.setdefault(region_id, set()).add(component_id)
    result = []
    for region_id, region in regions.items():
        rb = _bbox(region.get("bbox"))
        component_rows = [item for item in components if str(item.get("region_id") or "") == region_id]
        occupied = [_bbox(item.get("bbox")) for item in component_rows]
        area = max(1.0, rb[2] * rb[3])
        declared = sum(min(area, max(0.0, box[2] * box[3])) for box in occupied)
        claim_ids = blocking_by_region.get(region_id, [])
        critical_components = sorted(critical_components_by_region.get(region_id, set()))
        optional_components = [
            str(item.get("id")) for item in component_rows
            if str(item.get("importance") or "secondary") in {"secondary", "supporting"}
            and str(item.get("id")) not in critical_components
        ]
        result.append({
            "region_id": region_id,
            "bbox": rb,
            "declared_component_fill_ratio": round(declared / area, 3),
            "largest_empty_slot": _largest_empty_slot(rb, occupied),
            "blocking_claim_ids": claim_ids,
            "locked_critical_component_ids": critical_components,
            "optional_component_ids": optional_components,
            "reflow_mode": (
                "parent_local_repack" if claim_ids and declared / area >= 0.72
                else "fill_empty_slot" if claim_ids else "locked"
            ),
        })
    return {
        "schema": "semantic_parent_capacity/v8",
        "policy": {
            "top_level_region_geometry": "locked",
            "cross_region_topology": "locked",
            "critical_claim_content": "locked",
            "parent_internal_layout": "revisable_when_blocking_claims_exist",
            "optional_decoration": "first_to_compact_or_remove",
        },
        "regions": result,
    }


def repair_component_metadata_containment(scene: dict[str, Any], *, padding: float = 4.0) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Expand invisible component metadata around its visible atoms.

    A component bbox is a logical parent, not a visible clipping frame. When
    every child is already inside the correct first-level region, moving the
    visible children to satisfy an undersized metadata bbox is wasteful and can
    damage a good layout. This repair changes only component bboxes and never
    crosses a top-level region boundary.
    """
    value = copy.deepcopy(scene)
    regions = {str(item.get("id")): item for item in value.get("regions", []) if isinstance(item, dict)}
    elements = [item for item in value.get("elements", []) if isinstance(item, dict)]
    changes: list[dict[str, Any]] = []
    for component in value.get("components", []):
        if not isinstance(component, dict):
            continue
        cid = str(component.get("id") or "")
        rid = str(component.get("region_id") or "")
        region = regions.get(rid)
        children = [item for item in elements if str(item.get("component_id") or "") == cid]
        if not region or not children:
            continue
        boxes = []
        for item in children:
            if isinstance(item.get("points"), list) and item.get("points"):
                points = [p for p in item["points"] if isinstance(p, list) and len(p) >= 2]
                if points:
                    xs = [float(p[0]) for p in points]
                    ys = [float(p[1]) for p in points]
                    boxes.append([min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)])
                    continue
            if all(item.get(key) is not None for key in ("x", "y")):
                w = float(item.get("w") or item.get("size") or 1.0)
                h = float(item.get("h") or item.get("size") or 1.0)
                boxes.append([float(item["x"]), float(item["y"]), w, h])
        if not boxes:
            continue
        x1 = min(box[0] for box in boxes) - padding
        y1 = min(box[1] for box in boxes) - padding
        x2 = max(box[0] + box[2] for box in boxes) + padding
        y2 = max(box[1] + box[3] for box in boxes) + padding
        rb = _bbox(region.get("bbox"))
        # If a visible child truly escapes the top-level region, preserve the
        # error for the ordinary localized repair loop.
        if x1 < rb[0] or y1 < rb[1] or x2 > rb[0] + rb[2] or y2 > rb[1] + rb[3]:
            continue
        old = _bbox(component.get("bbox"))
        union = [min(old[0], x1), min(old[1], y1), max(old[0] + old[2], x2), max(old[1] + old[3], y2)]
        new = [round(union[0], 2), round(union[1], 2), round(union[2] - union[0], 2), round(union[3] - union[1], 2)]
        if new != old:
            component["bbox"] = new
            changes.append({"component_id": cid, "region_id": rid, "old_bbox": old, "new_bbox": new})
    return value, changes
