from __future__ import annotations

from typing import Any


class FigureAssemblyIndexer:
    """Attach stable hierarchical IDs before assets are routed or rendered.

    Semantic IDs remain untouched because connectors and downstream diagnostics
    already depend on them.  Assembly IDs form a parallel, deterministic
    namespace that maps regions, components, text blocks, assets, and relations
    back to one authoritative bill of materials.
    """

    @classmethod
    def attach(cls, region_plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for region_index, region in enumerate(region_plan, start=1):
            region_id = f"R{region_index:02d}"
            region["assembly_id"] = region_id
            for element_index, element in enumerate(
                region.get("semantic_elements", []), start=1
            ):
                element_id = f"{region_id}.E{element_index:02d}"
                element["assembly_id"] = element_id
                for child_index, child in enumerate(
                    element.get("submodules", []), start=1
                ):
                    child["assembly_id"] = f"{element_id}.S{child_index:02d}"
            for relation_index, relation in enumerate(
                region.get("local_connections", []), start=1
            ):
                relation["assembly_id"] = f"{region_id}.L{relation_index:02d}"
        return region_plan
