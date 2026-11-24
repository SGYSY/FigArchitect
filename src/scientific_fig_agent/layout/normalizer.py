from __future__ import annotations

from copy import deepcopy
from typing import Any


def normalize_layout(
    layout: dict[str, Any],
    canvas: dict[str, Any],
    margin: float = 44.0,
) -> dict[str, Any]:
    """Fit all planned regions inside the canvas without changing topology."""
    normalized = deepcopy(layout)
    regions = normalized.get("regions", [])
    if not regions:
        return normalized

    width = float(canvas["width"])
    height = float(canvas["height"])
    boxes = [region.get("position", [0, 0, 0, 0]) for region in regions]
    min_x = min(float(box[0]) for box in boxes)
    min_y = min(float(box[1]) for box in boxes)
    max_x = max(float(box[0]) + float(box[2]) for box in boxes)
    max_y = max(float(box[1]) + float(box[3]) for box in boxes)
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)

    usable_width = max(1.0, width - margin * 2)
    usable_height = max(1.0, height - margin * 2)
    scale = min(usable_width / span_x, usable_height / span_y)
    offset_x = margin + (usable_width - span_x * scale) / 2
    offset_y = margin + (usable_height - span_y * scale) / 2

    for region in regions:
        x, y, region_width, region_height = (float(value) for value in region["position"])
        region["position"] = [
            round(offset_x + (x - min_x) * scale, 2),
            round(offset_y + (y - min_y) * scale, 2),
            round(region_width * scale, 2),
            round(region_height * scale, 2),
        ]

    normalized["normalization"] = {
        "source_bounds": [min_x, min_y, max_x, max_y],
        "canvas": [width, height],
        "margin": margin,
        "scale": round(scale, 5),
    }
    return normalized
