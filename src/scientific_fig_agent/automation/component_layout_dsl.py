from __future__ import annotations

"""A small, deterministic layout language for editable scientific components.

The language is intentionally topic agnostic.  The agent chooses and nests the
operators; this module only turns the chosen composition into canonical
SceneSpec atoms.  Text, charts and connectors are always native SVG/PPT
primitives.  Raster assets are restricted to explicit image/icon leaves.
"""

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


class CompositionError(ValueError):
    pass


@dataclass
class CompileResult:
    elements: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    used_operators: set[str] = field(default_factory=set)


class ComponentLayoutCompiler:
    """Compile a recursive layout tree into the existing canonical primitives."""

    LEAF_KINDS = {
        "text", "shape", "image", "token_row", "bar_chart", "line_chart",
        "matrix", "network",
    }
    CONTAINER_KINDS = {"group", "card", "sequence"}

    def __init__(self, *, region_id: str, component_id: str, bbox: list[float]) -> None:
        if len(bbox) != 4 or any(not isfinite(float(value)) for value in bbox):
            raise CompositionError("component bbox must contain four finite numbers")
        self.region_id = region_id
        self.component_id = component_id
        self.bbox = [float(value) for value in bbox]
        if self.bbox[2] <= 0 or self.bbox[3] <= 0:
            raise CompositionError("component bbox must have positive width and height")
        self.result = CompileResult()
        self._counter = 0

    def _id(self, hint: str) -> str:
        self._counter += 1
        clean = "".join(char if char.isalnum() or char in "-_" else "-" for char in hint).strip("-")
        return f"{self.component_id}--{clean or 'atom'}-{self._counter:03d}"

    def _base(self, kind: str, z: float = 3) -> dict[str, Any]:
        return {
            "id": self._id(kind),
            "type": kind,
            "region_id": self.region_id,
            "component_id": self.component_id,
            "z": z,
            "layout_role": "content",
        }

    @staticmethod
    def _inset(box: list[float], padding: float) -> list[float]:
        x, y, w, h = box
        p = max(0.0, min(float(padding), min(w, h) / 2 - 0.5))
        return [x + p, y + p, max(1.0, w - 2 * p), max(1.0, h - 2 * p)]

    @staticmethod
    def _slots(
        box: list[float], *, direction: str, count: int, gap: float,
        weights: list[float] | None = None, columns: int = 2,
    ) -> list[list[float]]:
        if count <= 0:
            return []
        x, y, w, h = box
        gap = max(0.0, float(gap))
        if direction == "overlay":
            return [box[:] for _ in range(count)]
        if direction == "grid":
            cols = max(1, min(int(columns), count))
            rows = (count + cols - 1) // cols
            cw = max(1.0, (w - gap * (cols - 1)) / cols)
            rh = max(1.0, (h - gap * (rows - 1)) / rows)
            return [
                [x + (index % cols) * (cw + gap), y + (index // cols) * (rh + gap), cw, rh]
                for index in range(count)
            ]
        values = weights if isinstance(weights, list) and len(weights) == count else [1.0] * count
        values = [max(0.05, float(value)) for value in values]
        total = sum(values)
        if direction == "column":
            usable = max(1.0, h - gap * (count - 1))
            cursor = y
            slots = []
            for value in values:
                size = usable * value / total
                slots.append([x, cursor, w, size])
                cursor += size + gap
            return slots
        usable = max(1.0, w - gap * (count - 1))
        cursor = x
        slots = []
        for value in values:
            size = usable * value / total
            slots.append([cursor, y, size, h])
            cursor += size + gap
        return slots

    def compile(self, spec: dict[str, Any]) -> CompileResult:
        if not isinstance(spec, dict):
            raise CompositionError("composition spec must be an object")
        self._compile_node(spec, self.bbox, depth=0)
        if not self.result.elements:
            raise CompositionError("composition produced no editable atoms")
        return self.result

    def _compile_node(self, node: dict[str, Any], box: list[float], *, depth: int) -> None:
        if depth > 8:
            raise CompositionError("composition nesting exceeds 8 levels")
        kind = str(node.get("kind") or "").strip()
        if kind not in self.LEAF_KINDS | self.CONTAINER_KINDS:
            raise CompositionError(f"unsupported composition kind: {kind}")
        self.result.used_operators.add(kind)
        if kind in {"group", "card"}:
            self._compile_container(node, box, depth=depth)
        elif kind == "sequence":
            self._compile_sequence(node, box, depth=depth)
        else:
            getattr(self, f"_compile_{kind}")(node, box)

    def _compile_container(self, node: dict[str, Any], box: list[float], *, depth: int) -> None:
        if node.get("kind") == "card" or node.get("background"):
            atom = self._base("rect", float(node.get("z", 1)))
            atom.update({
                "x": box[0], "y": box[1], "w": box[2], "h": box[3],
                "rx": float(node.get("rx", 10)),
                "fill": str(node.get("fill") or "#FFFFFF"),
                "stroke": str(node.get("stroke") or "#B8CADB"),
                "strokeWidth": float(node.get("stroke_width", 1.2)),
            })
            self.result.elements.append(atom)
        children = node.get("children") or []
        if not isinstance(children, list) or not children:
            raise CompositionError("group/card requires children")
        inner = self._inset(box, float(node.get("padding", 8)))
        direction = str(node.get("direction") or "column")
        slots = self._slots(
            inner, direction=direction, count=len(children), gap=float(node.get("gap", 8)),
            weights=node.get("weights"), columns=int(node.get("columns", 2)),
        )
        for child, slot in zip(children, slots):
            if not isinstance(child, dict):
                raise CompositionError("every child must be an object")
            self._compile_node(child, slot, depth=depth + 1)

    def _compile_text(self, node: dict[str, Any], box: list[float]) -> None:
        value = str(node.get("text") or "")
        if not value:
            raise CompositionError("text leaf requires text")
        atom = self._base("text", float(node.get("z", 5)))
        atom.update({
            "x": box[0], "y": box[1], "w": box[2], "h": box[3], "text": value,
            "fontSize": max(11.0, float(node.get("font_size", 13))),
            "lineHeight": max(11.0, float(node.get("line_height", node.get("font_size", 13) * 1.2))),
            "bold": bool(node.get("bold", False)),
            "fill": str(node.get("color") or "#173B67"),
            "align": str(node.get("align") or "left"),
        })
        self.result.elements.append(atom)

    def _compile_shape(self, node: dict[str, Any], box: list[float]) -> None:
        shape = str(node.get("shape") or "rect")
        if shape not in {"rect", "ellipse"}:
            raise CompositionError("shape must be rect or ellipse")
        atom = self._base(shape, float(node.get("z", 2)))
        atom.update({
            "x": box[0], "y": box[1], "w": box[2], "h": box[3],
            "fill": str(node.get("fill") or "#EAF2F8"),
            "stroke": str(node.get("stroke") or "#486581"),
            "strokeWidth": float(node.get("stroke_width", 1.4)),
        })
        if shape == "rect":
            atom["rx"] = float(node.get("rx", 8))
        self.result.elements.append(atom)

    def _compile_image(self, node: dict[str, Any], box: list[float]) -> None:
        src = str(node.get("src") or "")
        if not src:
            raise CompositionError("image leaf requires a reviewed run-relative src")
        atom = self._base("image", float(node.get("z", 3)))
        atom.update({
            "x": box[0], "y": box[1], "w": box[2], "h": box[3],
            "src": src, "fit": str(node.get("fit") or "contain"),
            "semantic_concept": str(node.get("semantic_concept") or "local visual asset"),
        })
        self.result.elements.append(atom)

    def _compile_token_row(self, node: dict[str, Any], box: list[float]) -> None:
        count = max(1, int(node.get("count", 4)))
        gap = max(1.0, float(node.get("gap", 5)))
        size = min(float(node.get("size", min(box[3], 24))), box[3], max(2.0, (box[2] - gap * (count - 1)) / count))
        atom = self._base("tokenRow", float(node.get("z", 3)))
        atom.update({
            "x": box[0], "y": box[1] + max(0.0, (box[3] - size) / 2),
            "count": count, "size": size, "gap": gap,
            "shape": str(node.get("shape") or "rect"),
            "fill": str(node.get("fill") or "#78A6D8"),
            "stroke": str(node.get("stroke") or "#173B67"), "strokeWidth": 1,
            "rx": float(node.get("rx", 3)),
        })
        self.result.elements.append(atom)

    def _chart_frame(self, box: list[float], node: dict[str, Any]) -> tuple[list[float], float, float]:
        left, bottom, top, right = 34.0, 30.0, 16.0, 10.0
        plot = [box[0] + left, box[1] + top, max(10.0, box[2] - left - right), max(10.0, box[3] - top - bottom)]
        for name, points in (
            ("x-axis", [[plot[0], plot[1] + plot[3]], [plot[0] + plot[2], plot[1] + plot[3]]]),
            ("y-axis", [[plot[0], plot[1]], [plot[0], plot[1] + plot[3]]]),
        ):
            atom = self._base("connector", 2)
            atom.update({"points": points, "stroke": str(node.get("axis_color") or "#486581"), "strokeWidth": 1.4, "arrow": False, "marker": "blue"})
            atom["id"] = self._id(name)
            self.result.elements.append(atom)
        return plot, left, bottom

    def _compile_bar_chart(self, node: dict[str, Any], box: list[float]) -> None:
        series = node.get("series") or []
        if not isinstance(series, list) or not series:
            raise CompositionError("bar_chart requires one or more series")
        values = [item.get("values") or [] for item in series if isinstance(item, dict)]
        groups = max((len(item) for item in values), default=0)
        if groups == 0:
            raise CompositionError("bar_chart series values may not be empty")
        plot, _, _ = self._chart_frame(box, node)
        max_value = max([float(v) for row in values for v in row] + [1.0])
        group_w = plot[2] / groups
        bar_w = max(2.0, min(group_w * 0.75 / len(values), 28.0))
        colors = node.get("colors") or ["#6E9FD2", "#F07B5A", "#54B6A8", "#B08BD2"]
        for s_index, row in enumerate(values):
            for index, raw in enumerate(row):
                value = max(0.0, float(raw))
                height = plot[3] * value / max_value
                x = plot[0] + index * group_w + (group_w - bar_w * len(values)) / 2 + s_index * bar_w
                atom = self._base("rect", 3)
                atom.update({"x": x, "y": plot[1] + plot[3] - height, "w": bar_w - 1, "h": max(1.0, height), "rx": 1, "fill": str(colors[s_index % len(colors)]), "stroke": "none", "strokeWidth": 0})
                self.result.elements.append(atom)
        labels = node.get("labels") or []
        for index, label in enumerate(labels[:groups]):
            self._compile_text({"kind": "text", "text": str(label), "font_size": 11, "align": "middle", "color": node.get("label_color", "#486581")}, [plot[0] + index * group_w, plot[1] + plot[3] + 4, group_w, 22])

    def _compile_line_chart(self, node: dict[str, Any], box: list[float]) -> None:
        series = node.get("series") or []
        if not isinstance(series, list) or not series:
            raise CompositionError("line_chart requires series")
        rows = [item.get("values") or [] for item in series if isinstance(item, dict)]
        max_len = max((len(row) for row in rows), default=0)
        if max_len < 2:
            raise CompositionError("line_chart requires at least two points")
        plot, _, _ = self._chart_frame(box, node)
        flat = [float(value) for row in rows for value in row]
        low, high = min(flat), max(flat)
        span = max(1e-6, high - low)
        colors = node.get("colors") or ["#2B68A5", "#E87818", "#087F83"]
        for s_index, row in enumerate(rows):
            points = []
            for index, raw in enumerate(row):
                px = plot[0] + plot[2] * index / max(1, len(row) - 1)
                py = plot[1] + plot[3] * (1 - (float(raw) - low) / span)
                points.append([px, py])
                marker = self._base("ellipse", 4)
                marker.update({"x": px - 3, "y": py - 3, "w": 6, "h": 6, "fill": str(colors[s_index % len(colors)]), "stroke": "#FFFFFF", "strokeWidth": 1})
                self.result.elements.append(marker)
            line = self._base("connector", 3)
            line.update({"points": points, "stroke": str(colors[s_index % len(colors)]), "strokeWidth": 2.5, "arrow": False, "marker": "blue"})
            self.result.elements.append(line)

    def _compile_matrix(self, node: dict[str, Any], box: list[float]) -> None:
        values = node.get("values") or []
        if not isinstance(values, list) or not values or not all(isinstance(row, list) and row for row in values):
            raise CompositionError("matrix requires a non-empty two-dimensional values array")
        rows, cols = len(values), max(len(row) for row in values)
        palette = node.get("palette") or ["#EEF4FB", "#B9D2EA", "#72A6D3", "#2B68A5"]
        flat = [float(value) for row in values for value in row]
        low, high = min(flat), max(flat)
        span = max(1e-6, high - low)
        cw, rh = box[2] / cols, box[3] / rows
        for r_index, row in enumerate(values):
            for c_index, raw in enumerate(row):
                bucket = min(len(palette) - 1, int((float(raw) - low) / span * len(palette)))
                atom = self._base("rect", 3)
                atom.update({"x": box[0] + c_index * cw, "y": box[1] + r_index * rh, "w": cw, "h": rh, "rx": 0, "fill": str(palette[bucket]), "stroke": "#FFFFFF", "strokeWidth": 1})
                self.result.elements.append(atom)

    def _compile_network(self, node: dict[str, Any], box: list[float]) -> None:
        nodes = node.get("nodes") or []
        edges = node.get("edges") or []
        if not isinstance(nodes, list) or not nodes:
            raise CompositionError("network requires nodes")
        positions: dict[str, tuple[float, float]] = {}
        for index, item in enumerate(nodes):
            if not isinstance(item, dict):
                continue
            key = str(item.get("id") or index)
            px = box[0] + float(item.get("x", (index + 1) / (len(nodes) + 1))) * box[2]
            py = box[1] + float(item.get("y", 0.5)) * box[3]
            positions[key] = (px, py)
        for edge in edges:
            if not isinstance(edge, list) or len(edge) != 2 or str(edge[0]) not in positions or str(edge[1]) not in positions:
                continue
            atom = self._base("connector", 2)
            atom.update({"points": [list(positions[str(edge[0])]), list(positions[str(edge[1])])], "stroke": str(node.get("edge_color") or "#486581"), "strokeWidth": 1.6, "arrow": bool(node.get("directed", False)), "marker": "blue"})
            self.result.elements.append(atom)
        radius = max(5.0, min(float(node.get("node_size", 16)), min(box[2], box[3]) / 6))
        for index, item in enumerate(nodes):
            if not isinstance(item, dict):
                continue
            key = str(item.get("id") or index)
            px, py = positions[key]
            atom = self._base("ellipse", 4)
            atom.update({"x": px - radius / 2, "y": py - radius / 2, "w": radius, "h": radius, "fill": str(item.get("fill") or "#78A6D8"), "stroke": str(node.get("stroke") or "#173B67"), "strokeWidth": 1.4})
            self.result.elements.append(atom)

    def _compile_sequence(self, node: dict[str, Any], box: list[float], *, depth: int) -> None:
        children = node.get("children") or []
        if not isinstance(children, list) or len(children) < 2:
            raise CompositionError("sequence requires at least two children")
        direction = str(node.get("direction") or "row")
        slots = self._slots(self._inset(box, float(node.get("padding", 2))), direction="column" if direction == "column" else "row", count=len(children), gap=float(node.get("gap", 22)), weights=node.get("weights"))
        for index, (child, slot) in enumerate(zip(children, slots)):
            self._compile_node(child, slot, depth=depth + 1)
            if index == len(slots) - 1:
                continue
            if direction == "column":
                points = [[slot[0] + slot[2] / 2, slot[1] + slot[3]], [slots[index + 1][0] + slots[index + 1][2] / 2, slots[index + 1][1]]]
            else:
                points = [[slot[0] + slot[2], slot[1] + slot[3] / 2], [slots[index + 1][0], slots[index + 1][1] + slots[index + 1][3] / 2]]
            atom = self._base("connector", 2)
            atom.update({"points": points, "stroke": str(node.get("connector_color") or "#486581"), "strokeWidth": float(node.get("connector_width", 2.4)), "arrow": True, "marker": str(node.get("marker") or "blue")})
            self.result.elements.append(atom)


def validate_compiled_elements(elements: list[dict[str, Any]], bbox: list[float]) -> list[str]:
    """Fast fixture checks before a candidate is allowed into the scene."""
    errors: list[str] = []
    x, y, w, h = [float(value) for value in bbox]
    for item in elements:
        kind = item.get("type")
        if kind in {"rect", "ellipse", "text", "image"}:
            ix, iy, iw, ih = [float(item.get(key, 0)) for key in ("x", "y", "w", "h")]
            if ix < x - 0.5 or iy < y - 0.5 or ix + iw > x + w + 0.5 or iy + ih > y + h + 0.5:
                errors.append(f"{item.get('id')}: escapes component bbox")
        if kind == "text" and float(item.get("fontSize", 0)) < 11:
            errors.append(f"{item.get('id')}: native text below 11 px")
        if kind == "image" and any(key in item for key in ("text", "lines")):
            errors.append(f"{item.get('id')}: raster leaf may not carry visible text")
    return errors
