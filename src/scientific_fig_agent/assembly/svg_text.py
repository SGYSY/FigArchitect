"""Reconstruct Unicode notation emitted as font-independent editable tspans.

Only our exact, reversible rendering is decoded. An arbitrary source hint is
never evidence that the visible character or its mathematical position exists.
"""
from __future__ import annotations

import json
from pathlib import Path
from xml.etree.ElementTree import Element

SCRIPT_CHARS = json.loads(Path(__file__).with_name("unicode_scripts.json").read_text())


def source_text(node: Element) -> str:
    original = node.get("data-unicode-script")
    if (original and node.tag.rsplit("}", 1)[-1] == "tspan" and not len(node)
            and set(node.attrib) == {"data-unicode-script", "baseline-shift", "font-size"}):
        mapping = [SCRIPT_CHARS.get(char) for char in original]
        if (all(mapping)
                and len({entry["shift"] for entry in mapping}) == 1
                and node.get("baseline-shift") == mapping[0]["shift"]
                and node.get("font-size") == "0.7em"
                and node.text == "".join(entry["text"] for entry in mapping)):
            return original
    return (node.text or "") + "".join(source_text(child) + (child.tail or "") for child in node)
