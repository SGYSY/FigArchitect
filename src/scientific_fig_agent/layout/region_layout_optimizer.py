from __future__ import annotations

import math
from typing import Any


class RegionLayoutOptimizer:
    """Select a deterministic region layout from scored visual-budget candidates.

    The optimizer works after icon routing, so it scores the visible foreground
    dimensions of each bitmap rather than treating every outer image box as an
    equally dense square.
    """

    def select(
        self,
        region: dict[str, Any],
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Any]:
        if not items or width < 48 or height < 36:
            return self._empty("insufficient_body")
        if region.get("structural_only") or region.get("region_template") == "quality_gate":
            return self._empty("structural_or_specialized_template")
        visual_items = [item for item in items if item.get("asset_href")]
        topology_first = str(region.get("render_strategy", "")) == "topology_first"
        nested_visual_count = sum(
            1
            for item in items
            for child in item.get("submodules", [])
            if child.get("asset_href")
        )
        nested_count = sum(len(item.get("submodules", [])) for item in items)
        if not topology_first and not visual_items and not nested_visual_count:
            return self._empty("no_routed_bitmap_assets")

        density = self._density_class(len(items), width, height)
        priorities = self._priorities(region, items)
        default_visible = self._default_visible_short(items, width, height)
        legacy_fill, legacy_overlap, legacy_cramped = self._legacy_layout_metrics(
            items, width, height, priorities
        )
        if (
            len(items) == 1
            and str(region.get("visual_mode", "")) == "illustration_flow"
            and height <= 100
        ):
            return {
                **self._empty("compact_icon_only_region"),
                "density_class": density,
                "default_visible_short": round(default_visible, 3),
                "default_fill_ratio": round(legacy_fill, 4),
                "legacy_bbox_overlap": legacy_overlap,
                "legacy_bbox_cramped": legacy_cramped,
                "priorities": priorities,
            }
        visual_count = max(
            1,
            len(items) if topology_first else len(visual_items) + nested_visual_count,
        )
        should_apply = bool(
            (topology_first and len(items) >= 2)
            or density == "dense"
            or nested_count >= 4
            or legacy_overlap
            or (legacy_cramped and width * height / max(1, len(items)) >= 4000)
            or (
                legacy_fill < 0.045
                and width * height / visual_count >= 6000
                and len(items) <= 4
            )
            or default_visible < 20.0
            or (
                len(items) <= 4
                and width * height / max(1, len(items)) >= 4200
                and default_visible < (30.0 if len(items) == 1 else 25.0)
            )
        )
        if not should_apply:
            return {
                **self._empty("legacy_layout_is_sufficient"),
                "density_class": density,
                "default_visible_short": round(default_visible, 3),
                "default_fill_ratio": round(legacy_fill, 4),
                "legacy_bbox_overlap": legacy_overlap,
                "legacy_bbox_cramped": legacy_cramped,
                "priorities": priorities,
            }

        ordered = (
            self._topological_order(region, items)
            if topology_first
            else sorted(
                items,
                key=lambda item: (
                    -priorities.get(str(item.get("id")), 0.0),
                    items.index(item),
                ),
            )
        )
        candidates: list[dict[str, Any]] = []
        if topology_first:
            sketch_candidate = self._sketch_candidate(ordered, x, y, width, height)
            if sketch_candidate:
                candidates.append(sketch_candidate)
            candidates.append(self._layered_dag_candidate(region, ordered, x, y, width, height))
            hub_candidate = self._hub_candidate(region, ordered, x, y, width, height)
            if hub_candidate:
                candidates.append(hub_candidate)
            lane_candidate = self._group_lane_candidate(region, ordered, x, y, width, height)
            if lane_candidate:
                candidates.append(lane_candidate)
            candidates.extend(self._grid_candidates(ordered, x, y, width, height))
        else:
            candidates.extend(self._grid_candidates(ordered, x, y, width, height))
            candidates.append(self._flow_candidate(ordered, x, y, width, height))
            if len(ordered) >= 2:
                candidates.append(self._hero_candidate(ordered, x, y, width, height))
            if self._checklist_fraction(ordered) >= 0.5:
                candidates.append(self._checklist_candidate(ordered, x, y, width, height))

        scored = []
        for candidate in candidates:
            score, metrics = self._score_candidate(
                region,
                ordered,
                candidate,
                priorities,
                width,
                height,
                density,
            )
            scored.append({**candidate, "score": round(score, 4), "metrics": metrics})
        scored.sort(key=lambda item: (-float(item["score"]), str(item["name"])))
        winner = scored[0]
        return {
            "applied": True,
            "reason": "foreground_aware_visual_budget",
            "density_class": density,
            "selected_layout": winner["name"],
            "selected_score": winner["score"],
            "positions": winner["positions"],
            "subregions": winner.get("subregions", []),
            "priorities": priorities,
            "default_visible_short": round(default_visible, 3),
            "default_fill_ratio": round(legacy_fill, 4),
            "legacy_bbox_overlap": legacy_overlap,
            "legacy_bbox_cramped": legacy_cramped,
            "candidate_scores": [
                {
                    "layout": item["name"],
                    "score": item["score"],
                    "subregion_count": len(item.get("subregions", [])),
                    **item["metrics"],
                }
                for item in scored
            ],
        }

    @staticmethod
    def _empty(reason: str) -> dict[str, Any]:
        return {
            "applied": False,
            "reason": reason,
            "density_class": "unknown",
            "selected_layout": "legacy",
            "selected_score": 0.0,
            "positions": {},
            "priorities": {},
            "candidate_scores": [],
        }

    @staticmethod
    def _density_class(count: int, width: float, height: float) -> str:
        area_per_item = width * height / max(1, count)
        if count >= 6 or area_per_item < 5200:
            return "dense"
        if count <= 2 and area_per_item >= 12000:
            return "sparse"
        return "standard"

    @classmethod
    def _priorities(
        cls,
        region: dict[str, Any],
        items: list[dict[str, Any]],
    ) -> dict[str, float]:
        degree: dict[str, int] = {str(item.get("id")): 0 for item in items}
        for edge in region.get("local_connections", []):
            source = str(edge.get("source", ""))
            target = str(edge.get("target", ""))
            if source in degree:
                degree[source] += 1
            if target in degree:
                degree[target] += 1
        values: dict[str, float] = {}
        for index, item in enumerate(items):
            item_id = str(item.get("id", f"item_{index}"))
            surface = " ".join(
                str(item.get(key, ""))
                for key in ("label", "detail", "kind", "object_type", "group")
            ).lower()
            score = 1.0
            if str(item.get("importance", "")).lower() == "primary":
                score += 2.0
            if any(
                token in surface
                for token in (
                    "output", "result", "matrix", "model", "filter", "validation",
                    "evidence", "synthesis", "analysis", "candidate", "registry",
                )
            ):
                score += 0.8
            if any(token in surface for token in ("caption", "metadata", "status", "detail")):
                score -= 0.25
            score += min(1.2, degree.get(item_id, 0) * 0.35)
            score += max(0.0, 0.18 - index * 0.02)
            values[item_id] = round(max(0.25, score), 3)
        return values

    @classmethod
    def _default_visible_short(
        cls,
        items: list[dict[str, Any]],
        width: float,
        height: float,
    ) -> float:
        columns = len(items) if height <= 90 and width >= len(items) * 62 else (2 if len(items) >= 4 else 1)
        rows = math.ceil(len(items) / max(1, columns))
        cell_width = max(18.0, (width - 10 * max(0, columns - 1)) / max(1, columns))
        cell_height = max(18.0, (height - 9 * max(0, rows - 1)) / max(1, rows))
        values = [cls._predicted_visible_short(item, cell_width, cell_height, False) for item in items]
        return cls._median(values)

    @classmethod
    def _legacy_layout_metrics(
        cls,
        items: list[dict[str, Any]],
        width: float,
        height: float,
        priorities: dict[str, float],
    ) -> tuple[float, bool, bool]:
        bbox_items = [item for item in items if item.get("bbox")]
        boxes: dict[str, tuple[float, float, float, float]] = {}
        if len(bbox_items) >= min(1, len(items)):
            for item in bbox_items:
                bx, by, bw, bh = (float(value) for value in item["bbox"])
                boxes[str(item["id"])] = (
                    bx * width,
                    by * height,
                    max(12.0, bw * width),
                    max(12.0, bh * height),
                )
        else:
            count = len(items)
            columns = count if height <= 90 and width >= count * 62 else (2 if count >= 4 else 1)
            rows = math.ceil(count / max(1, columns))
            gap_x, gap_y = 10.0, 9.0
            cell_width = (width - gap_x * max(0, columns - 1)) / max(1, columns)
            cell_height = (height - gap_y * max(0, rows - 1)) / max(1, rows)
            for index, item in enumerate(items):
                row, column = divmod(index, columns)
                boxes[str(item["id"])] = (
                    column * (cell_width + gap_x),
                    row * (cell_height + gap_y),
                    cell_width,
                    cell_height,
                )
        overlap = False
        cramped = False
        values = list(boxes.items())
        for index, (_left_id, left) in enumerate(values):
            for _right_id, right in values[index + 1:]:
                intersection_width = max(0.0, min(left[0] + left[2], right[0] + right[2]) - max(left[0], right[0]))
                intersection_height = max(0.0, min(left[1] + left[3], right[1] + right[3]) - max(left[1], right[1]))
                intersection = intersection_width * intersection_height
                if intersection / max(1.0, min(left[2] * left[3], right[2] * right[3])) > 0.08:
                    overlap = True
        for item in items:
            box = boxes.get(str(item.get("id")))
            if item.get("asset_href") and box and (box[2] < 40.0 or box[3] < 28.0):
                cramped = True
        fill_area = 0.0
        max_priority = max(priorities.values(), default=1.0)
        for item in items:
            if not item.get("asset_href") or str(item.get("id")) not in boxes:
                continue
            box = boxes[str(item["id"])]
            width_ratio, height_ratio = cls._content_ratios(item)
            visible = cls._predicted_visible_short(
                item,
                box[2],
                box[3],
                priorities.get(str(item["id"]), 0.0) >= max_priority,
            )
            outer = cls._predicted_outer_size(
                box[2], box[3], visible, width_ratio, height_ratio
            )
            fill_area += outer * outer * width_ratio * height_ratio
        return fill_area / max(1.0, width * height), overlap, cramped

    @staticmethod
    def _topological_order(
        region: dict[str, Any],
        items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Keep graph reading order stable without letting priority scramble flow."""
        item_lookup = {str(item.get("id")): item for item in items}
        original = {str(item.get("id")): index for index, item in enumerate(items)}
        incoming = {item_id: 0 for item_id in item_lookup}
        outgoing: dict[str, list[str]] = {item_id: [] for item_id in item_lookup}
        for edge in region.get("local_connections", []):
            source = str(edge.get("source", ""))
            target = str(edge.get("target", ""))
            if source in item_lookup and target in item_lookup and source != target:
                outgoing[source].append(target)
                incoming[target] += 1
        queue = sorted(
            (item_id for item_id, degree in incoming.items() if degree == 0),
            key=lambda item_id: original[item_id],
        )
        ordered_ids: list[str] = []
        while queue:
            item_id = queue.pop(0)
            ordered_ids.append(item_id)
            for target in outgoing[item_id]:
                incoming[target] -= 1
                if incoming[target] == 0:
                    queue.append(target)
                    queue.sort(key=lambda value: original[value])
        ordered_ids.extend(
            item_id for item_id in item_lookup if item_id not in ordered_ids
        )
        return [item_lookup[item_id] for item_id in ordered_ids]

    @staticmethod
    def _sketch_candidate(
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Any] | None:
        if sum(bool(item.get("bbox")) for item in items) < max(2, len(items) - 1):
            return None
        positions: dict[str, list[float]] = {}
        for item in items:
            bbox = item.get("bbox")
            if not bbox:
                return None
            bx, by, bw, bh = (float(value) for value in bbox)
            left = x + max(0.0, min(0.94, bx)) * width
            top = y + max(0.0, min(0.94, by)) * height
            cell_width = max(42.0, min(width, bw * width))
            cell_height = max(38.0, min(height, bh * height))
            cell_width = min(cell_width, x + width - left)
            cell_height = min(cell_height, y + height - top)
            positions[str(item["id"])] = [left, top, cell_width, cell_height]
        return {"name": "sketch_geometry", "positions": positions}

    @classmethod
    def _layered_dag_candidate(
        cls,
        region: dict[str, Any],
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Any]:
        ids = [str(item.get("id")) for item in items]
        item_lookup = {str(item.get("id")): item for item in items}
        rank = {item_id: 0 for item_id in ids}
        edges = [
            (str(edge.get("source", "")), str(edge.get("target", "")))
            for edge in region.get("local_connections", [])
            if str(edge.get("source", "")) in rank
            and str(edge.get("target", "")) in rank
            and str(edge.get("source", "")) != str(edge.get("target", ""))
            and str(edge.get("kind", "")) != "correction_loop"
            and str(edge.get("style", "")) != "dashed"
        ]
        incoming = {item_id: 0 for item_id in ids}
        outgoing: dict[str, list[str]] = {item_id: [] for item_id in ids}
        for source, target in edges:
            incoming[target] += 1
            outgoing[source].append(target)
        queue = [item_id for item_id in ids if incoming[item_id] == 0]
        visited: set[str] = set()
        while queue:
            source = queue.pop(0)
            visited.add(source)
            for target in outgoing[source]:
                rank[target] = max(rank[target], rank[source] + 1)
                incoming[target] -= 1
                if incoming[target] == 0:
                    queue.append(target)
        # Undeclared cycles remain common in model sketches. Preserve their
        # input order as a compact backbone instead of collapsing every node
        # into one final layer.
        unresolved = [item_id for item_id in ids if item_id not in visited]
        base = max(rank.values(), default=0)
        for index, item_id in enumerate(unresolved):
            rank[item_id] = max(rank[item_id], base + index)
        used = sorted(set(rank.values()))
        compact_rank = {value: index for index, value in enumerate(used)}
        layers: dict[int, list[str]] = {}
        for item_id in ids:
            layers.setdefault(compact_rank[rank[item_id]], []).append(item_id)
        horizontal = width >= height * 0.9
        gap = 12.0
        positions: dict[str, list[float]] = {}
        if horizontal:
            layer_width = (width - gap * max(0, len(layers) - 1)) / max(1, len(layers))
            for layer_index, layer_ids in sorted(layers.items()):
                row_height = (height - gap * max(0, len(layer_ids) - 1)) / max(1, len(layer_ids))
                for row, item_id in enumerate(layer_ids):
                    item = item_lookup[item_id]
                    module_height = row_height
                    module_y = y + row * (row_height + gap)
                    if not item.get("submodules") and row_height > 112.0:
                        module_height = 96.0
                        module_y += (row_height - module_height) / 2
                    positions[item_id] = [
                        x + layer_index * (layer_width + gap),
                        module_y,
                        layer_width,
                        module_height,
                    ]
        else:
            layer_height = (height - gap * max(0, len(layers) - 1)) / max(1, len(layers))
            for layer_index, layer_ids in sorted(layers.items()):
                column_width = (width - gap * max(0, len(layer_ids) - 1)) / max(1, len(layer_ids))
                for column, item_id in enumerate(layer_ids):
                    item = item_lookup[item_id]
                    module_width = column_width
                    module_x = x + column * (column_width + gap)
                    if not item.get("submodules") and column_width > 170.0:
                        module_width = 150.0
                        module_x += (column_width - module_width) / 2
                    positions[item_id] = [
                        module_x,
                        y + layer_index * (layer_height + gap),
                        module_width,
                        layer_height,
                    ]
        return {"name": "topology_layered_dag", "positions": positions}

    @staticmethod
    def _hub_candidate(
        region: dict[str, Any],
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Any] | None:
        if len(items) < 4:
            return None
        ids = [str(item.get("id")) for item in items]
        degree = {item_id: 0 for item_id in ids}
        predecessors: dict[str, set[str]] = {item_id: set() for item_id in ids}
        successors: dict[str, set[str]] = {item_id: set() for item_id in ids}
        for edge in region.get("local_connections", []):
            source, target = str(edge.get("source", "")), str(edge.get("target", ""))
            if source in degree and target in degree and source != target:
                degree[source] += 1
                degree[target] += 1
                successors[source].add(target)
                predecessors[target].add(source)
        hub = max(ids, key=lambda item_id: (degree[item_id], -ids.index(item_id)))
        if degree[hub] < 3:
            return None
        left = [item_id for item_id in ids if item_id in predecessors[hub]]
        right = [item_id for item_id in ids if item_id in successors[hub]]
        remaining = [item_id for item_id in ids if item_id != hub and item_id not in left + right]
        for index, item_id in enumerate(remaining):
            (left if index % 2 == 0 else right).append(item_id)
        gap = 12.0
        hub_width = max(82.0, width * 0.28)
        side_width = max(50.0, (width - hub_width - gap * 2) / 2)
        hub_height = min(height * 0.54, max(58.0, height / max(1, min(2, len(items)))))
        positions = {
            hub: [x + side_width + gap, y + (height - hub_height) / 2, hub_width, hub_height]
        }
        for side_index, side_ids in enumerate((left, right)):
            if not side_ids:
                continue
            cell_height = (height - gap * max(0, len(side_ids) - 1)) / len(side_ids)
            side_x = x if side_index == 0 else x + side_width + gap * 2 + hub_width
            for row, item_id in enumerate(side_ids):
                positions[item_id] = [
                    side_x,
                    y + row * (cell_height + gap),
                    side_width,
                    cell_height,
                ]
        return {"name": "topology_central_hub", "positions": positions}

    @classmethod
    def _group_lane_candidate(
        cls,
        region: dict[str, Any],
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Any] | None:
        if height < 150.0:
            return None
        groups: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            group = str(item.get("group", "")).strip()
            if not group:
                group = cls._state_group(item)
            groups.setdefault(group, []).append(item)
        if len(groups) < 2 or len(groups) > 5:
            return None
        horizontal = width >= height
        lane_gap = 10.0
        positions: dict[str, list[float]] = {}
        subregions: list[dict[str, Any]] = []
        if horizontal:
            lane_width = (width - lane_gap * (len(groups) - 1)) / len(groups)
            for lane_index, (group, members) in enumerate(groups.items()):
                lane_x = x + lane_index * (lane_width + lane_gap)
                header = 18.0
                gap = 7.0
                body_height = height - header
                cell_height = (body_height - gap * max(0, len(members) - 1)) / len(members)
                subregions.append({"id": f"lane_{lane_index}", "label": group, "bbox": [lane_x, y, lane_width, height]})
                for row, item in enumerate(members):
                    positions[str(item["id"])] = [lane_x + 5, y + header + row * (cell_height + gap), lane_width - 10, cell_height]
        else:
            lane_height = (height - lane_gap * (len(groups) - 1)) / len(groups)
            for lane_index, (group, members) in enumerate(groups.items()):
                lane_y = y + lane_index * (lane_height + lane_gap)
                header = 18.0
                gap = 7.0
                body_width = width - 10
                cell_width = (body_width - gap * max(0, len(members) - 1)) / len(members)
                subregions.append({"id": f"lane_{lane_index}", "label": group, "bbox": [x, lane_y, width, lane_height]})
                for column, item in enumerate(members):
                    positions[str(item["id"])] = [x + 5 + column * (cell_width + gap), lane_y + header, cell_width, lane_height - header - 5]
        return {"name": "topology_state_lanes", "positions": positions, "subregions": subregions}

    @staticmethod
    def _state_group(item: dict[str, Any]) -> str:
        surface = " ".join(str(item.get(key, "")) for key in ("label", "detail")).lower()
        if "frozen" in surface or "freeze" in surface:
            return "Frozen"
        if any(token in surface for token in ("trainable", "tuned", "learned", "updated")):
            return "Trainable"
        if "shared" in surface:
            return "Shared"
        if any(token in surface for token in ("loss", "objective", "supervision")):
            return "Objective"
        if any(token in surface for token in ("output", "prediction", "answer", "action")):
            return "Outputs"
        return "Core"

    @staticmethod
    def _grid_candidates(
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> list[dict[str, Any]]:
        count = len(items)
        aspect = width / max(1.0, height)
        ideal = max(1, min(count, round(math.sqrt(count * aspect))))
        choices = sorted({max(1, ideal - 1), ideal, min(count, ideal + 1)})
        result = []
        for columns in choices:
            rows = math.ceil(count / columns)
            gap_x, gap_y = 9.0, 8.0
            cell_width = (width - gap_x * (columns - 1)) / columns
            cell_height = (height - gap_y * (rows - 1)) / rows
            positions = {}
            for index, item in enumerate(items):
                row, column = divmod(index, columns)
                fitted_height = cell_height
                fitted_y = y + row * (cell_height + gap_y)
                if not item.get("submodules") and cell_height > 122.0:
                    fitted_height = 104.0
                    fitted_y += (cell_height - fitted_height) / 2
                positions[str(item["id"])] = [
                    x + column * (cell_width + gap_x),
                    fitted_y,
                    cell_width,
                    fitted_height,
                ]
            result.append({"name": f"balanced_grid_{columns}x{rows}", "positions": positions})
        return result

    @staticmethod
    def _flow_candidate(
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Any]:
        count = len(items)
        horizontal = width / max(1.0, height) >= 1.35
        gap = 9.0
        positions = {}
        if horizontal:
            columns = count if width / count >= 58 else max(2, int(width // 62))
            rows = math.ceil(count / columns)
            cell_width = (width - gap * (columns - 1)) / columns
            cell_height = (height - gap * (rows - 1)) / rows
            for index, item in enumerate(items):
                row, column = divmod(index, columns)
                positions[str(item["id"])] = [
                    x + column * (cell_width + gap),
                    y + row * (cell_height + gap),
                    cell_width,
                    cell_height,
                ]
        else:
            cell_height = (height - gap * (count - 1)) / count
            for index, item in enumerate(items):
                positions[str(item["id"])] = [x, y + index * (cell_height + gap), width, cell_height]
        return {"name": "flow_sequence", "positions": positions}

    @staticmethod
    def _hero_candidate(
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Any]:
        primary, satellites = items[0], items[1:]
        gap = 10.0
        positions: dict[str, list[float]] = {}
        if width >= height * 1.2:
            hero_width = width * 0.43
            positions[str(primary["id"])] = [x, y, hero_width, height]
            remaining_x = x + hero_width + gap
            remaining_width = width - hero_width - gap
            columns = min(2, len(satellites))
            rows = math.ceil(len(satellites) / max(1, columns))
            cell_width = (remaining_width - gap * max(0, columns - 1)) / max(1, columns)
            cell_height = (height - gap * max(0, rows - 1)) / max(1, rows)
            for index, item in enumerate(satellites):
                row, column = divmod(index, columns)
                positions[str(item["id"])] = [
                    remaining_x + column * (cell_width + gap),
                    y + row * (cell_height + gap),
                    cell_width,
                    cell_height,
                ]
        else:
            hero_height = height * 0.43
            positions[str(primary["id"])] = [x, y, width, hero_height]
            remaining_y = y + hero_height + gap
            remaining_height = height - hero_height - gap
            columns = min(2, len(satellites))
            rows = math.ceil(len(satellites) / max(1, columns))
            cell_width = (width - gap * max(0, columns - 1)) / max(1, columns)
            cell_height = (remaining_height - gap * max(0, rows - 1)) / max(1, rows)
            for index, item in enumerate(satellites):
                row, column = divmod(index, columns)
                positions[str(item["id"])] = [
                    x + column * (cell_width + gap),
                    remaining_y + row * (cell_height + gap),
                    cell_width,
                    cell_height,
                ]
        return {"name": "hero_satellites", "positions": positions}

    @staticmethod
    def _checklist_candidate(
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Any]:
        columns = 2 if len(items) >= 5 and width >= 240 else 1
        rows = math.ceil(len(items) / columns)
        gap = 5.0
        cell_width = (width - gap * (columns - 1)) / columns
        cell_height = (height - gap * (rows - 1)) / rows
        positions = {}
        for index, item in enumerate(items):
            row, column = divmod(index, columns)
            positions[str(item["id"])] = [
                x + column * (cell_width + gap),
                y + row * (cell_height + gap),
                cell_width,
                cell_height,
            ]
        return {"name": "checklist", "positions": positions}

    @classmethod
    def _score_candidate(
        cls,
        region: dict[str, Any],
        items: list[dict[str, Any]],
        candidate: dict[str, Any],
        priorities: dict[str, float],
        width: float,
        height: float,
        density: str,
    ) -> tuple[float, dict[str, Any]]:
        positions = candidate["positions"]
        visible = []
        fill_area = 0.0
        cramped = 0
        primary_visible = 0.0
        secondary_visible = []
        max_priority = max(priorities.values()) if priorities else 1.0
        for item in items:
            box = positions[str(item["id"])]
            item_width, item_height = float(box[2]), float(box[3])
            value = cls._predicted_visible_short(
                item,
                item_width,
                item_height,
                priorities.get(str(item["id"]), 0.0) >= max_priority,
            )
            visible.append(value)
            width_ratio, height_ratio = cls._content_ratios(item)
            outer = cls._predicted_outer_size(item_width, item_height, value, width_ratio, height_ratio)
            fill_area += outer * outer * width_ratio * height_ratio
            if item_width < 42 or item_height < 34:
                cramped += 1
            if priorities.get(str(item["id"]), 0.0) >= max_priority:
                primary_visible = max(primary_visible, value)
            else:
                secondary_visible.append(value)

        median_visible = cls._median(visible)
        min_visible = min(visible) if visible else 0.0
        fill_ratio = fill_area / max(1.0, width * height)
        target_fill = 0.12 if density == "dense" else 0.085
        legibility = min(1.0, median_visible / 25.0)
        minimum = min(1.0, min_visible / 14.0)
        # Filling more of the available panel is desirable until the visual
        # begins to crowd the text.  The former symmetric penalty treated a
        # healthy 18--22% icon fill as worse than a visibly empty 7% panel.
        fill_score = min(1.0, fill_ratio / target_fill)
        if fill_ratio > 0.30:
            fill_score *= max(0.0, 1.0 - (fill_ratio - 0.30) / 0.25)
        hierarchy = 0.5
        if secondary_visible and primary_visible:
            hierarchy = min(1.0, primary_visible / max(1.0, cls._median(secondary_visible) * 1.25))
        elif primary_visible:
            hierarchy = 1.0
        composition = str(region.get("composition", ""))
        topology_bonus = 0.0
        if candidate["name"] == "flow_sequence" and composition == "flow":
            topology_bonus = 0.03
        if candidate["name"] == "checklist" and cls._checklist_fraction(items) >= 0.5:
            topology_bonus = 0.08
        if candidate["name"] == "hero_satellites" and max_priority >= 2.5:
            topology_bonus = 0.06
        topology_metrics = cls._topology_metrics(region, items, positions, width, height)
        if str(region.get("render_strategy", "")) == "topology_first":
            name = str(candidate.get("name", ""))
            if name == "topology_layered_dag":
                topology_bonus += 0.08
            elif name == "topology_central_hub" and topology_metrics["hub_degree"] >= 3:
                topology_bonus += 0.1
            elif name == "topology_state_lanes" and topology_metrics["group_count"] >= 2:
                topology_bonus += 0.09
            elif name == "sketch_geometry":
                topology_bonus += 0.025
            score = (
                topology_metrics["label_fit_score"] * 0.25
                + topology_metrics["edge_score"] * 0.23
                + topology_metrics["minimum_cell_score"] * 0.17
                + topology_metrics["module_fill_score"] * 0.12
                + topology_metrics["group_cohesion_score"] * 0.08
                + hierarchy * 0.08
                + minimum * 0.07
                + topology_bonus
                - topology_metrics["edge_crossings"] / max(1, topology_metrics["edge_count"]) * 0.18
                - topology_metrics["backward_edges"] / max(1, topology_metrics["edge_count"]) * 0.1
            )
        else:
            score = (
                legibility * 0.38
                + minimum * 0.17
                + fill_score * 0.2
                + hierarchy * 0.17
                + topology_bonus
                - cramped / max(1, len(items)) * 0.15
                - max(0.0, 24.0 - min_visible) * 0.04
            )
        return score, {
            "predicted_visible_short_median": round(median_visible, 3),
            "predicted_visible_short_min": round(min_visible, 3),
            "predicted_fill_ratio": round(fill_ratio, 4),
            "hierarchy_score": round(hierarchy, 3),
            "cramped_cells": cramped,
            **topology_metrics,
        }

    @classmethod
    def _topology_metrics(
        cls,
        region: dict[str, Any],
        items: list[dict[str, Any]],
        positions: dict[str, list[float]],
        width: float,
        height: float,
    ) -> dict[str, Any]:
        item_lookup = {str(item.get("id")): item for item in items}
        label_scores: list[float] = []
        minimum_scores: list[float] = []
        module_area = 0.0
        for item_id, item in item_lookup.items():
            box = positions.get(item_id)
            if not box:
                continue
            cell_width, cell_height = float(box[2]), float(box[3])
            label = str(item.get("label", ""))
            # Topology modules use a small glyph plus at most two native-text
            # lines.  Score the actual label budget rather than the icon size.
            needed_width = min(150.0, max(48.0, len(label) * 2.45 + 22.0))
            needed_height = 48.0 if len(label) <= 20 else 60.0
            label_scores.append(
                min(1.0, cell_width / needed_width, cell_height / needed_height)
            )
            minimum_scores.append(min(1.0, cell_width / 64.0, cell_height / 44.0))
            module_area += max(0.0, cell_width) * max(0.0, cell_height)

        edges = []
        for edge in region.get("local_connections", []):
            source = str(edge.get("source", ""))
            target = str(edge.get("target", ""))
            if source in positions and target in positions and source != target:
                edges.append((source, target))
        centers = {
            item_id: (
                float(box[0]) + float(box[2]) / 2,
                float(box[1]) + float(box[3]) / 2,
            )
            for item_id, box in positions.items()
        }
        crossings = 0
        for index, first in enumerate(edges):
            for second in edges[index + 1:]:
                if set(first) & set(second):
                    continue
                if cls._segments_cross(
                    centers[first[0]], centers[first[1]], centers[second[0]], centers[second[1]]
                ):
                    crossings += 1
        diagonal = math.hypot(width, height)
        lengths = [
            math.hypot(
                centers[target][0] - centers[source][0],
                centers[target][1] - centers[source][1],
            ) / max(1.0, diagonal)
            for source, target in edges
        ]
        horizontal = width >= height * 0.9
        backward_edges = sum(
            (
                centers[target][0] + 2 < centers[source][0]
                if horizontal
                else centers[target][1] + 2 < centers[source][1]
            )
            for source, target in edges
        )
        mean_length = sum(lengths) / max(1, len(lengths))
        edge_score = max(0.0, min(1.0, 1.0 - mean_length * 0.72))

        groups: dict[str, list[tuple[float, float]]] = {}
        for item_id, item in item_lookup.items():
            if item_id not in centers:
                continue
            group = str(item.get("group", "")).strip() or cls._state_group(item)
            groups.setdefault(group, []).append(centers[item_id])
        cohesion_values = []
        for points in groups.values():
            if len(points) <= 1:
                continue
            pair_distances = [
                math.hypot(left[0] - right[0], left[1] - right[1]) / max(1.0, diagonal)
                for index, left in enumerate(points)
                for right in points[index + 1:]
            ]
            cohesion_values.append(max(0.0, 1.0 - sum(pair_distances) / len(pair_distances)))
        degree = {item_id: 0 for item_id in item_lookup}
        for source, target in edges:
            degree[source] += 1
            degree[target] += 1
        module_fill = module_area / max(1.0, width * height)
        module_fill_score = min(1.0, module_fill / 0.62)
        if module_fill > 0.82:
            module_fill_score *= max(0.0, 1.0 - (module_fill - 0.82) / 0.18)
        return {
            "label_fit_score": round(cls._median(label_scores), 3),
            "minimum_cell_score": round(min(minimum_scores, default=0.0), 3),
            "module_fill_score": round(module_fill_score, 3),
            "group_cohesion_score": round(cls._median(cohesion_values) if cohesion_values else 0.75, 3),
            "edge_score": round(edge_score, 3),
            "edge_count": len(edges),
            "edge_crossings": crossings,
            "backward_edges": backward_edges,
            "mean_edge_length": round(mean_length, 3),
            "group_count": len(groups),
            "hub_degree": max(degree.values(), default=0),
        }

    @staticmethod
    def _segments_cross(
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
        d: tuple[float, float],
    ) -> bool:
        def orientation(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

        first = orientation(a, b, c)
        second = orientation(a, b, d)
        third = orientation(c, d, a)
        fourth = orientation(c, d, b)
        return first * second < 0 and third * fourth < 0

    @classmethod
    def _predicted_visible_short(
        cls,
        item: dict[str, Any],
        width: float,
        height: float,
        primary: bool,
    ) -> float:
        width_ratio, height_ratio = cls._content_ratios(item)
        if height >= 58 and width >= 60:
            cap = 72.0 if primary else 58.0
            outer = min(cap, width * 0.66, max(18.0, height - 18.0), height * 0.62)
        elif width < 64:
            outer = min(42.0, max(16.0, width - 6.0), max(16.0, height - 17.0))
        else:
            outer = min(46.0, max(16.0, height - 6.0), max(18.0, width * 0.3))
        compensation = max(1.0, min(1.35, (0.68 / max(0.18, width_ratio * height_ratio)) ** 0.5))
        outer *= compensation
        return min(outer * width_ratio, outer * height_ratio)

    @staticmethod
    def _predicted_outer_size(
        width: float,
        height: float,
        visible_short: float,
        width_ratio: float,
        height_ratio: float,
    ) -> float:
        return min(
            max(16.0, visible_short / max(0.12, min(width_ratio, height_ratio))),
            max(16.0, width - 4.0),
            max(16.0, height - 8.0),
        )

    @staticmethod
    def _content_ratios(item: dict[str, Any]) -> tuple[float, float]:
        try:
            width = max(0.12, min(1.0, float(item.get("asset_content_width_ratio", 1.0))))
            height = max(0.12, min(1.0, float(item.get("asset_content_height_ratio", 1.0))))
        except (TypeError, ValueError):
            return 1.0, 1.0
        return width, height

    @staticmethod
    def _checklist_fraction(items: list[dict[str, Any]]) -> float:
        checks = sum(
            1
            for item in items
            if str(item.get("kind", item.get("object_type", ""))).lower()
            in {"check", "question", "metric", "text"}
        )
        return checks / max(1, len(items))

    @staticmethod
    def _median(values: list[float]) -> float:
        if not values:
            return 0.0
        ordered = sorted(float(value) for value in values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2.0
