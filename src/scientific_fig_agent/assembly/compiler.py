from __future__ import annotations

import math
from typing import Any

from scientific_fig_agent.layout.region_layout_optimizer import RegionLayoutOptimizer


Box = tuple[float, float, float, float]


class FigureAssemblyCompiler:
    """Compile a region bill of materials into a constraint-scored placement.

    This first implementation deliberately uses deterministic candidate search
    instead of a heavyweight solver.  Its public AssemblySpec is solver-neutral,
    so candidate selection can later be replaced by CP-SAT/Cassowary without
    changing renderers, diagnostics, or saved run artifacts.
    """

    SCHEMA = "scientific_figure_assembly_spec/v1"

    def compile_region(
        self,
        region: dict[str, Any],
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        config = dict(config or {})
        region_assembly_id = str(
            region.get("assembly_id") or f"R_{region.get('region_id', 'unknown')}"
        )
        legacy = RegionLayoutOptimizer().select(region, items, x, y, width, height)
        priorities = dict(legacy.get("priorities", {})) or self._priorities(items)
        components = self._components(region_assembly_id, items)
        relations = self._relations(region, items)
        constraints = self._constraints(region, items, x, y, width, height)
        density = self._density_class(items, width, height, relations)
        coordinate_locked = bool(
            region.get("geometry_source") in {
                "sketch_locked_bbox",
                "adaptive_semantic_contract",
            }
            or (region.get("sketch_contract") or {}).get("coordinate_locked")
        )

        candidates: list[dict[str, Any]] = []
        legacy_positions = self._coerce_positions(legacy.get("positions", {}))
        if self._complete(items, legacy_positions):
            candidates.append(
                self._candidate("legacy_optimizer", legacy_positions, legacy.get("subregions", []))
            )

        sketch_positions = self._sketch_positions(items, x, y, width, height)
        if self._complete(items, sketch_positions):
            candidates.append(self._candidate("sketch_affine", sketch_positions))
            relaxed_sketch = self._expand_sketch_positions(
                sketch_positions,
                density,
                x,
                y,
                width,
                height,
            )
            candidates.append(
                self._candidate("constraint_sketch_relaxed", relaxed_sketch)
            )

        topology_positions = self._topology_positions(
            region, items, x, y, width, height
        )
        if self._complete(items, topology_positions):
            candidates.append(self._candidate("constraint_topology", topology_positions))

        grid_positions = self._grid_positions(items, x, y, width, height)
        if self._complete(items, grid_positions):
            candidates.append(self._candidate("constraint_grid", grid_positions))

        hero_positions = self._hero_positions(
            items, priorities, x, y, width, height
        )
        if self._complete(items, hero_positions):
            candidates.append(self._candidate("constraint_hero", hero_positions))

        scored: list[dict[str, Any]] = []
        excluded_layouts = {
            str(value) for value in config.get("excluded_layouts", []) if value
        }
        for candidate in candidates:
            if candidate["name"] in excluded_layouts:
                continue
            # A coordinate-locked sketch is an assembly drawing, not a loose
            # aesthetic hint.  When every component has a sketch bbox, retain
            # that geometry exactly and do not let a generic grid/topology
            # candidate silently redesign the scientific structure.
            if (
                coordinate_locked
                and sketch_positions
                and candidate["name"] != "sketch_affine"
            ):
                continue
            positions = self._clamp_positions(
                candidate["positions"], x, y, width, height
            )
            score, metrics, violations = self._score(
                region,
                items,
                relations,
                positions,
                priorities,
                density,
                x,
                y,
                width,
                height,
                config,
            )
            scored.append(
                {
                    **candidate,
                    "positions": positions,
                    "score": round(score, 4),
                    "metrics": metrics,
                    "violations": violations,
                }
            )
        scored.sort(key=lambda value: (-float(value["score"]), value["name"]))

        minimum_score = float(config.get("minimum_candidate_score", 0.42))
        fallback_enabled = bool(config.get("fallback_to_legacy", True))
        winner = scored[0] if scored else None
        fallback_reason = ""
        if winner and winner["score"] < minimum_score and fallback_enabled:
            legacy_winner = next(
                (item for item in scored if item["name"] == "legacy_optimizer"),
                None,
            )
            if legacy_winner is not None:
                winner = legacy_winner
                fallback_reason = "assembly_score_below_threshold"

        applied = bool(winner and self._complete(items, winner["positions"]))
        selected_positions = winner["positions"] if applied else legacy_positions
        selected_name = winner["name"] if winner else "legacy_fallback"
        selected_score = float(winner["score"]) if winner else 0.0
        selected_violations = list(winner.get("violations", [])) if winner else [
            {"type": "no_complete_candidate", "severity": "error"}
        ]

        resolved_relations = self._resolve_ports(relations, selected_positions)
        return {
            "schema": self.SCHEMA,
            "mode": "constraint_candidate_solver",
            "enabled": True,
            "region_id": str(region.get("region_id", "")),
            "assembly_id": region_assembly_id,
            "status": "solved" if applied else "legacy_fallback",
            "density_class": density,
            "coordinate_locked": coordinate_locked,
            "components": components,
            "relations": resolved_relations,
            "constraints": constraints,
            "selected_layout": selected_name,
            "selected_score": round(selected_score, 4),
            "positions": {
                item_id: [round(value, 3) for value in box]
                for item_id, box in selected_positions.items()
            },
            "priorities": priorities,
            "violations": selected_violations,
            "fallback_reason": fallback_reason,
            "excluded_layouts": sorted(excluded_layouts),
            "candidate_scores": [
                {
                    "layout": item["name"],
                    "score": item["score"],
                    **item["metrics"],
                    "violation_count": len(item["violations"]),
                }
                for item in scored
            ],
            "legacy_layout_decision": legacy,
            "layout_decision": {
                "applied": applied,
                "reason": "figure_assembly_spec" if applied else "assembly_failed",
                "density_class": density,
                "selected_layout": selected_name,
                "selected_score": round(selected_score, 4),
                "positions": {
                    item_id: [round(value, 3) for value in box]
                    for item_id, box in selected_positions.items()
                },
                "subregions": list(winner.get("subregions", [])) if winner else [],
                "priorities": priorities,
                "candidate_scores": [
                    {
                        "layout": item["name"],
                        "score": item["score"],
                        **item["metrics"],
                    }
                    for item in scored
                ],
                "assembly_id": region_assembly_id,
            },
        }

    @staticmethod
    def _components(
        region_assembly_id: str,
        items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        components: list[dict[str, Any]] = []
        for index, item in enumerate(items, start=1):
            component_id = str(item.get("assembly_id") or f"{region_assembly_id}.E{index:02d}")
            kind = str(item.get("object_type", item.get("kind", "module"))).lower()
            components.append(
                {
                    "id": component_id,
                    "semantic_id": str(item.get("id", "")),
                    "kind": kind,
                    "label": str(item.get("label", "")),
                    "detail": str(item.get("detail", "")),
                    "importance": str(item.get("importance", "secondary")),
                    "bbox_hint": list(item.get("bbox") or []),
                    "asset": {
                        "slot_id": f"{component_id}.ICON",
                        "href": str(item.get("asset_href", "")),
                        "strategy": str(item.get("asset_strategy", "native_svg")),
                        "provenance": str(item.get("asset_provenance", "")),
                        "foreground_width_ratio": float(
                            item.get("asset_content_width_ratio", 1.0) or 1.0
                        ),
                        "foreground_height_ratio": float(
                            item.get("asset_content_height_ratio", 1.0) or 1.0
                        ),
                        "ink_coverage": float(item.get("asset_ink_coverage", 0.0) or 0.0),
                    },
                    "text_slots": [
                        {"id": f"{component_id}.TITLE", "role": "title"},
                        {"id": f"{component_id}.DETAIL", "role": "detail"},
                    ],
                    "ports": ["input_left", "input_top", "output_right", "feedback_bottom"],
                    "subcomponents": [
                        str(child.get("assembly_id") or f"{component_id}.S{child_index:02d}")
                        for child_index, child in enumerate(item.get("submodules", []), start=1)
                    ],
                }
            )
        return components

    @staticmethod
    def _relations(
        region: dict[str, Any],
        items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        assembly_by_semantic = {
            str(item.get("id")): str(item.get("assembly_id") or item.get("id"))
            for item in items
        }
        relations: list[dict[str, Any]] = []
        for index, relation in enumerate(region.get("local_connections", []), start=1):
            source = str(relation.get("source", ""))
            target = str(relation.get("target", ""))
            relations.append(
                {
                    "id": str(
                        relation.get("assembly_id")
                        or f"{region.get('assembly_id', 'R')}.L{index:02d}"
                    ),
                    "semantic_source": source,
                    "semantic_target": target,
                    "source": assembly_by_semantic.get(source, source),
                    "target": assembly_by_semantic.get(target, target),
                    "kind": str(relation.get("kind", "data_flow")),
                    "style": str(relation.get("style", "solid")),
                }
            )
        return relations

    @classmethod
    def _constraints(
        cls,
        region: dict[str, Any],
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> list[dict[str, Any]]:
        constraints: list[dict[str, Any]] = [
            {
                "type": "inside",
                "strength": "required",
                "container": str(region.get("assembly_id", region.get("region_id", ""))),
                "bbox": [x, y, width, height],
            },
            {"type": "non_overlap", "strength": "required"},
            {"type": "minimum_legible_size", "strength": "required"},
            {"type": "preserve_semantic_relations", "strength": "required"},
        ]
        for item in items:
            item_id = str(item.get("assembly_id") or item.get("id"))
            bbox = item.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                constraints.append(
                    {
                        "type": "absolute_bbox_hint",
                        "strength": "strong",
                        "target": item_id,
                        "normalized_bbox": [round(float(value), 5) for value in bbox],
                    }
                )
        for left, right in zip(items, items[1:]):
            left_id = str(left.get("assembly_id") or left.get("id"))
            right_id = str(right.get("assembly_id") or right.get("id"))
            relation = cls._relative_relation(left.get("bbox"), right.get("bbox"))
            if relation:
                constraints.append(
                    {
                        "type": relation,
                        "strength": "medium",
                        "left": left_id,
                        "right": right_id,
                    }
                )
        return constraints

    @staticmethod
    def _relative_relation(left: Any, right: Any) -> str:
        if not (
            isinstance(left, (list, tuple))
            and isinstance(right, (list, tuple))
            and len(left) == 4
            and len(right) == 4
        ):
            return ""
        left_center = (float(left[0]) + float(left[2]) / 2, float(left[1]) + float(left[3]) / 2)
        right_center = (float(right[0]) + float(right[2]) / 2, float(right[1]) + float(right[3]) / 2)
        dx = right_center[0] - left_center[0]
        dy = right_center[1] - left_center[1]
        if abs(dx) >= abs(dy) * 1.2:
            return "left_of" if dx > 0 else "right_of"
        if abs(dy) >= abs(dx) * 1.2:
            return "above" if dy > 0 else "below"
        return "reading_order"

    @staticmethod
    def _priorities(items: list[dict[str, Any]]) -> dict[str, float]:
        return {
            str(item.get("id")): round(
                2.0 if str(item.get("importance", "")).lower() == "primary" else 1.0,
                3,
            )
            for item in items
        }

    @staticmethod
    def _density_class(
        items: list[dict[str, Any]],
        width: float,
        height: float,
        relations: list[dict[str, Any]],
    ) -> str:
        nested = sum(len(item.get("submodules", [])) for item in items)
        label_units = sum(
            max(1.0, (len(str(item.get("label", ""))) + len(str(item.get("detail", "")))) / 28)
            for item in items
        )
        information_units = len(items) + nested * 0.75 + len(relations) * 0.45 + label_units * 0.35
        units_per_area = information_units / max(1.0, width * height / 10000.0)
        if information_units >= 8 or units_per_area >= 1.25:
            return "dense"
        if information_units <= 3.2 and units_per_area <= 0.55:
            return "sparse"
        return "standard"

    @staticmethod
    def _candidate(
        name: str,
        positions: dict[str, Box],
        subregions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {"name": name, "positions": positions, "subregions": list(subregions or [])}

    @staticmethod
    def _coerce_positions(raw: dict[str, Any]) -> dict[str, Box]:
        positions: dict[str, Box] = {}
        for item_id, box in raw.items():
            if isinstance(box, (list, tuple)) and len(box) == 4:
                positions[str(item_id)] = tuple(float(value) for value in box)
        return positions

    @staticmethod
    def _complete(items: list[dict[str, Any]], positions: dict[str, Box]) -> bool:
        return bool(items) and all(str(item.get("id")) in positions for item in items)

    @staticmethod
    def _sketch_positions(
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Box]:
        if sum(
            isinstance(item.get("bbox"), (list, tuple)) and len(item["bbox"]) == 4
            for item in items
        ) < len(items):
            return {}
        positions: dict[str, Box] = {}
        for item in items:
            bx, by, bw, bh = (float(value) for value in item["bbox"])
            bx, by = max(0.0, min(0.96, bx)), max(0.0, min(0.96, by))
            bw, bh = max(0.04, min(1.0 - bx, bw)), max(0.04, min(1.0 - by, bh))
            positions[str(item["id"])] = (
                x + bx * width,
                y + by * height,
                max(28.0, bw * width),
                max(24.0, bh * height),
            )
        return positions

    @classmethod
    def _grid_positions(
        cls,
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Box]:
        count = len(items)
        if not count:
            return {}
        best_columns = 1
        best_cost = float("inf")
        region_aspect = width / max(1.0, height)
        for columns in range(1, min(4, count) + 1):
            rows = math.ceil(count / columns)
            cell_aspect = (width / columns) / max(1.0, height / rows)
            ragged = (rows * columns - count) / max(1, count)
            cost = abs(math.log(max(0.05, cell_aspect / max(0.05, region_aspect)))) + ragged * 0.45
            if cost < best_cost:
                best_columns, best_cost = columns, cost
        rows = math.ceil(count / best_columns)
        gap_x, gap_y = 10.0, 9.0
        cell_width = (width - gap_x * max(0, best_columns - 1)) / best_columns
        cell_height = (height - gap_y * max(0, rows - 1)) / rows
        positions: dict[str, Box] = {}
        for index, item in enumerate(items):
            row, column = divmod(index, best_columns)
            positions[str(item["id"])] = (
                x + column * (cell_width + gap_x),
                y + row * (cell_height + gap_y),
                cell_width,
                cell_height,
            )
        return positions

    @classmethod
    def _expand_sketch_positions(
        cls,
        positions: dict[str, Box],
        density: str,
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Box]:
        """Preserve sketch centers while spending more of the visual budget."""
        current_fill = sum(box[2] * box[3] for box in positions.values()) / max(
            1.0, width * height
        )
        target_fill = {"sparse": 0.48, "standard": 0.58, "dense": 0.68}[density]
        if current_fill <= 0 or current_fill >= target_fill * 0.92:
            return dict(positions)
        desired_scale = min(2.05, math.sqrt(target_fill / current_fill))
        best = dict(positions)
        for step in range(8):
            scale = 1.0 + (desired_scale - 1.0) * (7 - step) / 7
            candidate: dict[str, Box] = {}
            for item_id, box in positions.items():
                center_x = box[0] + box[2] / 2
                center_y = box[1] + box[3] / 2
                item_width = box[2] * scale
                item_height = box[3] * scale
                candidate[item_id] = (
                    center_x - item_width / 2,
                    center_y - item_height / 2,
                    item_width,
                    item_height,
                )
            candidate = cls._clamp_positions(candidate, x, y, width, height)
            overlap = 0.0
            values = list(candidate.values())
            for index, left in enumerate(values):
                for right in values[index + 1 :]:
                    overlap += cls._intersection_area(left, right)
            if overlap / max(1.0, width * height) <= 0.018:
                return candidate
            best = candidate
        return best

    @classmethod
    def _topology_positions(
        cls,
        region: dict[str, Any],
        items: list[dict[str, Any]],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Box]:
        ids = [str(item.get("id")) for item in items]
        if len(ids) < 2:
            return {}
        rank = {item_id: 0 for item_id in ids}
        incoming = {item_id: 0 for item_id in ids}
        outgoing = {item_id: [] for item_id in ids}
        valid_edges = []
        for edge in region.get("local_connections", []):
            source, target = str(edge.get("source", "")), str(edge.get("target", ""))
            if source in rank and target in rank and source != target:
                valid_edges.append((source, target))
                outgoing[source].append(target)
                incoming[target] += 1
        if not valid_edges:
            return {}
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
        for index, item_id in enumerate(item_id for item_id in ids if item_id not in visited):
            rank[item_id] = max(rank.values(), default=0) + index + 1
        compact = {value: index for index, value in enumerate(sorted(set(rank.values())))}
        layers: dict[int, list[str]] = {}
        for item_id in ids:
            layers.setdefault(compact[rank[item_id]], []).append(item_id)
        horizontal = width >= height * 0.85
        gap = 10.0
        positions: dict[str, Box] = {}
        if horizontal:
            cell_width = (width - gap * max(0, len(layers) - 1)) / len(layers)
            for layer_index, layer_ids in sorted(layers.items()):
                cell_height = (height - gap * max(0, len(layer_ids) - 1)) / len(layer_ids)
                for row, item_id in enumerate(layer_ids):
                    positions[item_id] = (
                        x + layer_index * (cell_width + gap),
                        y + row * (cell_height + gap),
                        cell_width,
                        cell_height,
                    )
        else:
            cell_height = (height - gap * max(0, len(layers) - 1)) / len(layers)
            for layer_index, layer_ids in sorted(layers.items()):
                cell_width = (width - gap * max(0, len(layer_ids) - 1)) / len(layer_ids)
                for column, item_id in enumerate(layer_ids):
                    positions[item_id] = (
                        x + column * (cell_width + gap),
                        y + layer_index * (cell_height + gap),
                        cell_width,
                        cell_height,
                    )
        return positions

    @staticmethod
    def _hero_positions(
        items: list[dict[str, Any]],
        priorities: dict[str, float],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Box]:
        if not 2 <= len(items) <= 5 or width < 180 or height < 110:
            return {}
        hero = max(items, key=lambda item: priorities.get(str(item.get("id")), 0.0))
        rest = [item for item in items if item is not hero]
        horizontal = width >= height * 1.15
        positions: dict[str, Box] = {}
        gap = 11.0
        if horizontal:
            hero_width = width * 0.57
            positions[str(hero["id"])] = (x, y, hero_width, height)
            rest_width = width - hero_width - gap
            rest_height = (height - gap * max(0, len(rest) - 1)) / len(rest)
            for index, item in enumerate(rest):
                positions[str(item["id"])] = (
                    x + hero_width + gap,
                    y + index * (rest_height + gap),
                    rest_width,
                    rest_height,
                )
        else:
            hero_height = height * 0.57
            positions[str(hero["id"])] = (x, y, width, hero_height)
            rest_height = height - hero_height - gap
            rest_width = (width - gap * max(0, len(rest) - 1)) / len(rest)
            for index, item in enumerate(rest):
                positions[str(item["id"])] = (
                    x + index * (rest_width + gap),
                    y + hero_height + gap,
                    rest_width,
                    rest_height,
                )
        return positions

    @staticmethod
    def _clamp_positions(
        positions: dict[str, Box],
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> dict[str, Box]:
        clamped: dict[str, Box] = {}
        right, bottom = x + width, y + height
        for item_id, (left, top, item_width, item_height) in positions.items():
            item_width = max(12.0, min(width, item_width))
            item_height = max(12.0, min(height, item_height))
            left = min(max(x, left), right - item_width)
            top = min(max(y, top), bottom - item_height)
            clamped[item_id] = (left, top, item_width, item_height)
        return clamped

    @classmethod
    def _score(
        cls,
        region: dict[str, Any],
        items: list[dict[str, Any]],
        relations: list[dict[str, Any]],
        positions: dict[str, Box],
        priorities: dict[str, float],
        density: str,
        x: float,
        y: float,
        width: float,
        height: float,
        config: dict[str, Any],
    ) -> tuple[float, dict[str, float], list[dict[str, Any]]]:
        violations: list[dict[str, Any]] = []
        expected = {str(item.get("id")) for item in items}
        completeness = len(expected & set(positions)) / max(1, len(expected))
        if completeness < 1:
            violations.append({"type": "missing_component", "severity": "error"})

        overlap_area = 0.0
        boxes = [(item_id, positions[item_id]) for item_id in expected if item_id in positions]
        for index, (left_id, left) in enumerate(boxes):
            for right_id, right in boxes[index + 1 :]:
                overlap = cls._intersection_area(left, right)
                overlap_area += overlap
                denominator = max(1.0, min(left[2] * left[3], right[2] * right[3]))
                ratio = overlap / denominator
                if ratio > 0.08:
                    violations.append(
                        {
                            "type": "component_overlap",
                            "severity": "error" if ratio > 0.18 else "warning",
                            "targets": [left_id, right_id],
                            "ratio": round(ratio, 4),
                        }
                    )
        overlap_ratio = overlap_area / max(1.0, width * height)

        fill_ratio = sum(box[2] * box[3] for _, box in boxes) / max(1.0, width * height)
        target_fill = {"sparse": 0.58, "standard": 0.67, "dense": 0.76}[density]
        fill_score = max(0.0, 1.0 - abs(fill_ratio - target_fill) / max(0.2, target_fill))

        sketch_total = 0.0
        sketch_count = 0
        for item in items:
            bbox = item.get("bbox")
            actual = positions.get(str(item.get("id")))
            if not actual or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            expected_center = (
                x + (float(bbox[0]) + float(bbox[2]) / 2) * width,
                y + (float(bbox[1]) + float(bbox[3]) / 2) * height,
            )
            actual_center = (actual[0] + actual[2] / 2, actual[1] + actual[3] / 2)
            distance = math.hypot(
                (actual_center[0] - expected_center[0]) / max(1.0, width),
                (actual_center[1] - expected_center[1]) / max(1.0, height),
            )
            sketch_total += max(0.0, 1.0 - distance / 0.55)
            sketch_count += 1
        sketch_score = sketch_total / sketch_count if sketch_count else 0.72

        topology_hits = 0
        topology_total = 0
        horizontal = width >= height * 0.85
        semantic_positions = positions
        for relation in relations:
            source = semantic_positions.get(str(relation.get("semantic_source")))
            target = semantic_positions.get(str(relation.get("semantic_target")))
            if not source or not target:
                continue
            topology_total += 1
            source_center = (source[0] + source[2] / 2, source[1] + source[3] / 2)
            target_center = (target[0] + target[2] / 2, target[1] + target[3] / 2)
            correction = relation.get("kind") == "correction_loop" or relation.get("style") == "dashed"
            ordered = (
                target_center[0] >= source_center[0] - 2
                if horizontal
                else target_center[1] >= source_center[1] - 2
            )
            topology_hits += int(ordered or correction)
        topology_score = topology_hits / topology_total if topology_total else 0.82

        foreground_scores = []
        label_scores = []
        minimum_foreground = float(config.get("minimum_foreground_short", 22.0))
        for item in items:
            box = positions.get(str(item.get("id")))
            if not box:
                continue
            width_ratio = float(item.get("asset_content_width_ratio", 1.0) or 1.0)
            height_ratio = float(item.get("asset_content_height_ratio", 1.0) or 1.0)
            foreground_short = min(box[2] * width_ratio, box[3] * height_ratio)
            foreground_scores.append(min(1.0, foreground_short / max(1.0, minimum_foreground * 1.45)))
            if item.get("asset_href") and foreground_short < minimum_foreground:
                violations.append(
                    {
                        "type": "foreground_too_small",
                        "severity": "warning",
                        "target": str(item.get("id")),
                        "visible_short": round(foreground_short, 2),
                    }
                )
            text_length = len(str(item.get("label", ""))) + len(str(item.get("detail", ""))) * 0.45
            capacity = max(1.0, box[2] / 7.2) * max(1.0, min(3.0, box[3] / 22.0))
            label_scores.append(min(1.0, capacity / max(1.0, text_length)))
        foreground_score = sum(foreground_scores) / max(1, len(foreground_scores))
        label_score = sum(label_scores) / max(1, len(label_scores))

        priority_score = 1.0
        if priorities and boxes:
            primary_id = max(priorities, key=priorities.get)
            primary_box = positions.get(primary_id)
            if primary_box:
                primary_area = primary_box[2] * primary_box[3]
                median_area = sorted(box[2] * box[3] for _, box in boxes)[len(boxes) // 2]
                priority_score = min(1.0, primary_area / max(1.0, median_area))

        hard_errors = sum(item.get("severity") == "error" for item in violations)
        score = (
            completeness * 0.17
            + fill_score * 0.23
            + sketch_score * 0.11
            + topology_score * 0.17
            + foreground_score * 0.13
            + label_score * 0.11
            + priority_score * 0.08
            - min(0.55, overlap_ratio * 4.5)
            - hard_errors * 0.16
        )
        return (
            max(0.0, min(1.0, score)),
            {
                "completeness": round(completeness, 4),
                "fill_ratio": round(fill_ratio, 4),
                "fill_score": round(fill_score, 4),
                "sketch_score": round(sketch_score, 4),
                "topology_score": round(topology_score, 4),
                "foreground_score": round(foreground_score, 4),
                "label_fit_score": round(label_score, 4),
                "priority_score": round(priority_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
            },
            violations,
        )

    @staticmethod
    def _intersection_area(left: Box, right: Box) -> float:
        overlap_width = max(
            0.0, min(left[0] + left[2], right[0] + right[2]) - max(left[0], right[0])
        )
        overlap_height = max(
            0.0, min(left[1] + left[3], right[1] + right[3]) - max(left[1], right[1])
        )
        return overlap_width * overlap_height

    @staticmethod
    def _resolve_ports(
        relations: list[dict[str, Any]],
        positions: dict[str, Box],
    ) -> list[dict[str, Any]]:
        resolved = []
        for relation in relations:
            source = positions.get(str(relation.get("semantic_source")))
            target = positions.get(str(relation.get("semantic_target")))
            source_port, target_port = "output_right", "input_left"
            if source and target:
                dx = (target[0] + target[2] / 2) - (source[0] + source[2] / 2)
                dy = (target[1] + target[3] / 2) - (source[1] + source[3] / 2)
                if abs(dy) > abs(dx):
                    source_port, target_port = (
                        ("feedback_bottom", "input_top")
                        if dy >= 0
                        else ("input_top", "feedback_bottom")
                    )
                elif dx < 0:
                    source_port, target_port = "input_left", "output_right"
            resolved.append(
                {
                    **relation,
                    "source_port": source_port,
                    "target_port": target_port,
                }
            )
        return resolved
