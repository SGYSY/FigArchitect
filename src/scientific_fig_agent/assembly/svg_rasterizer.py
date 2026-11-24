"""One SVG→PNG path for generation, critic observations and delivery.

Install the pinned renderer with ``npm ci --prefix scientific_fig_agent/assembly``.
SCIFIG_NODE_BINARY/NODE_PATH may select a preconfigured runtime. There is no
silent sips/Pillow fallback: it would make the judge see a different drawing.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).with_name("rasterize_svg.cjs")


class SvgRasterizationError(RuntimeError):
    pass


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rasterization_matches(svg: Path, png: Path, report: Path | None = None) -> bool:
    """An mtime alone cannot establish that a preview belongs to an SVG."""
    try:
        data = json.loads((report or png.with_suffix(".raster.json")).read_text())
        return (
            data.get("schema") == "svg_rasterization/v1"
            and data.get("engine") == "sharp/librsvg"
            and data.get("svg_sha256") == _digest(svg)
            and data.get("png_sha256") == _digest(png)
        )
    except (OSError, ValueError, TypeError):
        return False


def render_svg(svg: Path, png: Path, *, timeout: int = 90) -> dict:
    """Publish an atomic PNG and a hash-bound provenance sidecar.

    On failure, the previous PNG is preserved but callers must not use it as a
    current observation. ``rasterization_matches`` detects a stale artifact.
    """
    svg, png = Path(svg).resolve(), Path(png).resolve()
    source_hash = _digest(svg)
    png.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".svg-preview-", suffix=".png", dir=png.parent)
    os.close(descriptor)
    scratch = Path(temporary)
    report_tmp = scratch.with_suffix(".json")
    try:
        result = subprocess.run(
            [os.environ.get("SCIFIG_NODE_BINARY", "node"), str(SCRIPT), str(svg), str(scratch)],
            check=True, capture_output=True, text=True, timeout=timeout,
        )
        metadata = json.loads(result.stdout)
        with Image.open(scratch) as preview:
            preview.verify()
            if preview.size != (metadata["width"], metadata["height"]):
                raise ValueError("renderer dimensions disagree with PNG")
        if _digest(svg) != source_hash:
            raise ValueError("source SVG changed during rasterization")
        report = {
            "schema": "svg_rasterization/v1", "created_at": datetime.now(timezone.utc).isoformat(),
            "source_svg": str(svg), "output_png": str(png),
            "svg_sha256": source_hash, "png_sha256": _digest(scratch), **metadata,
        }
        report_tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        os.replace(scratch, png)
        os.replace(report_tmp, png.with_suffix(".raster.json"))
        return report
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        detail = exc.stderr[-1200:] if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        raise SvgRasterizationError(
            f"SVG preview failed (no alternate drawing substituted): {detail}. "
            "Check Node and run npm ci --prefix scientific_fig_agent/assembly."
        ) from exc
    finally:
        scratch.unlink(missing_ok=True)
        report_tmp.unlink(missing_ok=True)
