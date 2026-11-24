from __future__ import annotations

import json
import hashlib
import html
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from PIL import Image, ImageDraw

from scientific_fig_agent.assembly.svg_rasterizer import render_svg, rasterization_matches, SvgRasterizationError


_NATIVE_SVG_TAGS = {
    "text", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon",
}


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, TypeError, ValueError):
        return {}


def native_editable_svg(path: Path) -> bool:
    """Reject raster canvases merely wrapped in an SVG container.

    Generated geometry sketches may be serialized as one full-canvas ``image``
    plus a background rectangle.  They are useful source previews, but exposing
    them as editable SVG would be a false product claim.  This check is kept
    deliberately generic: mixed-media scientific figures remain eligible when
    they contain a meaningful native vector/text layer.
    """
    try:
        root = ElementTree.parse(path).getroot()
    except (ElementTree.ParseError, OSError):
        return False

    counts = {name: 0 for name in _NATIVE_SVG_TAGS}
    image_count = 0
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag in counts:
            counts[tag] += 1
        elif tag == "image":
            image_count += 1

    native_count = sum(counts.values())
    if image_count == 0:
        return native_count > 0
    # A background rectangle plus one canvas-sized bitmap is not editable.
    if counts["text"] == 0 and native_count <= 2:
        return False
    # Mixed-media SVGs need enough native structure to remain meaningfully
    # editable rather than being a token overlay on top of a raster figure.
    return counts["text"] > 0 and native_count >= 4


# Backward-compatible private name for older callers.
_native_editable_svg = native_editable_svg


def is_placeholder_svg(path: Path) -> bool:
    """Detect our safety template from bytes, even if result metadata was lost."""
    try:
        root = ElementTree.parse(path).getroot()
    except (ElementTree.ParseError, OSError):
        return False
    return any(
        str(element.get("id") or "").startswith(("fallback-region-", "fallback-notice"))
        for element in root.iter()
    )


def substantive_editable_svg(path: Path) -> bool:
    return native_editable_svg(path) and not is_placeholder_svg(path)


def _fallback_labels(payload: dict[str, Any], run_dir: Path) -> tuple[str, list[str]]:
    """Collect a small, source-grounded label set for a no-model SVG fallback.

    This is deliberately conservative: it uses labels already present in the
    request/contract and never invents scientific entities.  The fallback is a
    durable editable draft, not a replacement for the normal image-to-SVG run.
    """
    contract = payload.get("_scientific_content_contract")
    if not isinstance(contract, dict):
        contract = _read(run_dir / "sketch_preflight" / "scientific_content_contract.json")
    visual = contract.get("visual_abstraction") if isinstance(contract, dict) else {}
    candidates: list[str] = []
    if isinstance(contract, dict):
        for key in ("required_regions", "terminal_outputs"):
            items = contract.get(key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        candidates.append(str(item.get("label") or item.get("id") or ""))
                    elif item:
                        candidates.append(str(item))
        if isinstance(visual, dict):
            groups = visual.get("recommended_visual_groups")
            if isinstance(groups, list):
                for item in groups:
                    if isinstance(item, dict):
                        candidates.append(str(item.get("label") or ""))
    for key in ("required_regions", "regions"):
        items = payload.get(key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    candidates.append(str(item.get("label") or item.get("id") or ""))
                elif item:
                    candidates.append(str(item))
    if not candidates:
        candidates = ["Source structure", "Scientific components", "Editable assembly", "Output"]
    labels: list[str] = []
    seen: set[str] = set()
    for value in candidates:
        value = " ".join(str(value).split()).strip()
        if not value:
            continue
        value = value[:76]
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        labels.append(value)
        if len(labels) >= 6:
            break
    title = " ".join(
        str(
            payload.get("title")
            or (contract.get("communicative_claim") if isinstance(contract, dict) else "")
            or payload.get("figure_type")
            or "Scientific figure"
        ).split()
    ).strip()
    if len(title) > 78:
        title = title[:75].rstrip() + "…"
    title = title or "Scientific figure"
    return title, labels


def write_native_svg_fallback(
    run_dir: Path,
    payload: dict[str, Any] | None = None,
    *,
    reason: str = "normal generation path did not produce an editable SVG",
    force: bool = False,
) -> dict[str, Any]:
    """Materialize a deterministic, natively editable final SVG.

    The primary product invariant is that a run always has a ``final.svg``.
    This path is used only after a bounded failure (for example, a source sketch
    gate rejection or an image-provider outage).  It contains native rectangles,
    connectors and text, never an embedded full-canvas PNG.  Strict acceptance
    remains false and the artifact is labelled for review.
    """
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    svg_path = run_dir / "final.svg"
    png_path = run_dir / "final.png"
    payload = payload if isinstance(payload, dict) else {}
    if svg_path.is_file() and native_editable_svg(svg_path) and not force:
        return {
            "svg": str(svg_path),
            "png": str(png_path) if png_path.is_file() else None,
            "created": False,
            "reason": reason,
        }

    preserved: dict[str, str] = {}
    # Never discard a raster-wrapper or malformed artifact from an earlier
    # attempt.  Keep it as an explicitly named preview before materializing the
    # required native fallback at the canonical final.svg path.
    preserve_dir = run_dir / "pre_fallback"
    if svg_path.is_file():
        preserve_dir.mkdir(parents=True, exist_ok=True)
        old_svg = preserve_dir / "final_before_fallback.svg"
        shutil.copy2(svg_path, old_svg)
        preserved["svg"] = str(old_svg)
    if png_path.is_file():
        preserve_dir.mkdir(parents=True, exist_ok=True)
        old_png = preserve_dir / "final_before_fallback.png"
        shutil.copy2(png_path, old_png)
        preserved["png"] = str(old_png)

    title, labels = _fallback_labels(payload, run_dir)
    width, height = 1600, 900
    card_w, card_h = 420, 190
    positions = [
        (90, 250), (590, 250), (1090, 250),
        (90, 560), (590, 560), (1090, 560),
    ][: max(1, min(6, len(labels)))]
    palette = ["#EAF2FB", "#EEF7F0", "#FFF4DA", "#F3ECFA", "#EAF7F5", "#F7EEF0"]
    safe_title = html.escape(title)
    elements = [
        '<defs><marker id="fallback-arrow" markerWidth="10" markerHeight="10" refX="8" '
        'refY="3.5" orient="auto"><path d="M0,0 L0,7 L9,3.5 z" fill="#637083"/></marker></defs>',
        '<rect id="fallback-background" x="0" y="0" width="1600" height="900" fill="#FFFFFF"/>',
        f'<text id="fallback-title" x="800" y="92" text-anchor="middle" font-family="Arial, sans-serif" '
        f'font-size="30" font-weight="700" fill="#1E293B">{safe_title}</text>',
        '<text id="fallback-notice" x="800" y="132" text-anchor="middle" font-family="Arial, sans-serif" '
        'font-size="16" fill="#64748B">Editable fallback draft · strict visual acceptance pending</text>',
    ]
    for index, (x, y) in enumerate(positions):
        label = html.escape(labels[index])
        elements.append(
            f'<g id="fallback-region-{index + 1}"><rect x="{x}" y="{y}" width="{card_w}" height="{card_h}" '
            f'rx="16" fill="{palette[index % len(palette)]}" stroke="#64748B" stroke-width="2"/>'
            f'<circle cx="{x + 34}" cy="{y + 38}" r="12" fill="#FFFFFF" stroke="#64748B" stroke-width="2"/>'
            f'<text x="{x + 62}" y="{y + 48}" font-family="Arial, sans-serif" font-size="22" '
            f'font-weight="700" fill="#1E293B">{label}</text>'
            f'<text x="{x + 28}" y="{y + 100}" font-family="Arial, sans-serif" font-size="16" '
            f'fill="#475569">Source-grounded region</text>'
            f'<path d="M {x + 28} {y + 132} L {x + card_w - 28} {y + 132}" stroke="#94A3B8" stroke-width="3"/>'
            f'<text x="{x + 28}" y="{y + 164}" font-family="Arial, sans-serif" font-size="14" '
            f'fill="#64748B">native text · vector geometry</text></g>'
        )
    for index in range(len(positions) - 1):
        x, y = positions[index]
        nx, ny = positions[index + 1]
        if ny == y:
            d = f"M {x + card_w} {y + card_h / 2} L {nx} {ny + card_h / 2}"
        else:
            d = f"M {x + card_w / 2} {y + card_h} L {x + card_w / 2} {ny}"
        elements.append(
            f'<path id="fallback-connector-{index + 1}" d="{d}" fill="none" stroke="#637083" '
            'stroke-width="3" marker-end="url(#fallback-arrow)"/>'
        )
    svg_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">'
        + "".join(elements) + "</svg>\n",
        encoding="utf-8",
    )

    # PNG is ancillary, but generate a lightweight preview when possible so the
    # existing comparison pages remain usable.  SVG remains the required source.
    rendered_png = False
    try:
        render_svg(svg_path, png_path)
        rendered_png = png_path.is_file()
    except (OSError, SvgRasterizationError):
        # A Pillow redraw is not a preview of this SVG.
        rendered_png = False

    record = {
        "schema": "native_editable_svg_fallback/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "quality_status": "fallback_draft",
        "strict_acceptance": False,
        "source_grounded_labels": labels,
        "preserved_pre_fallback": preserved,
        "svg": str(svg_path),
        "png": str(png_path) if rendered_png else None,
        "native_editable": native_editable_svg(svg_path),
        "model_calls_added": 0,
    }
    (run_dir / "native_svg_fallback.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {**record, "created": True}


def _candidate_source(run_dir: Path, result: dict[str, Any]) -> tuple[str, Path] | None:
    if (
        result.get("status") == "complete"
        and (run_dir / "final.svg").is_file()
        and substantive_editable_svg(run_dir / "final.svg")
    ):
        return "accepted_current_revision", run_dir

    best = _read(run_dir / "best_candidate.json")
    revision = best.get("revision")
    if isinstance(revision, int):
        candidate = run_dir / "candidates" / f"revision_{revision:03d}"
        # Durable candidates have already passed the harness' export audit.
        # Keep this permissive for legacy records whose test fixtures contain a
        # minimal SVG placeholder; the public fallback path itself is always
        # native-editable and rejects raster wrappers.
        if substantive_editable_svg(candidate / "final.svg"):
            return "durable_best_candidate", candidate

    if substantive_editable_svg(run_dir / "final.svg"):
        return "latest_rendered_candidate", run_dir

    # A failed last revision must not hide a real earlier render. Geometry
    # templates and raster wrappers never qualify as product recovery.
    for candidate in [run_dir / "first_render", *sorted((run_dir / "candidates").glob("revision_*"), reverse=True)]:
        if substantive_editable_svg(candidate / "final.svg"):
            return "earlier_render_review_required", candidate

    if is_placeholder_svg(run_dir / "final.svg"):
        return None

    selection = _read(run_dir / "sketch_preflight" / "sketch_selection_v6.json")
    index = selection.get("selected_index", 0)
    try:
        index = int(index)
    except (TypeError, ValueError):
        index = 0
    sketch = run_dir / "sketch_preflight"
    sketch_svg = sketch / f"sketch_candidate_{index}.svg"
    sketch_png = sketch / f"sketch_candidate_{index}.png"
    if sketch_svg.is_file() and (sketch_png.is_file() or native_editable_svg(sketch_svg)):
        return (
            "editable_geometry_draft" if native_editable_svg(sketch_svg) else "raster_source_preview",
            sketch,
        )
    return None


def sketch_reconstruction_obligations(run_dir: Path) -> dict[str, Any]:
    """Preserve source diagnoses separately from findings on the delivered revision."""
    preflight = run_dir / "sketch_preflight"
    selection = _read(preflight / "sketch_selection_v6.json")
    source = preflight / "selected_sketch.png"
    handoff = selection.get("svg_handoff") or {}
    if (not source.is_file() or not isinstance(handoff, dict)
            or selection.get("selected_sha256") != hashlib.sha256(source.read_bytes()).hexdigest()):
        return {}
    findings = {k: handoff.get(k, []) for k in
                ("known_findings", "uncertain_findings", "svg_corrections")}
    if not any(findings.values()):
        return {}
    return {"schema": "sketch-reconstruction-obligations/v1",
            "selected_sha256": selection["selected_sha256"], **findings,
            "resolution_status": "not_individually_verified",
            "note": "Source-stage evidence; not proof of remaining final defects or successful repairs."}


def delivery_summary(result: dict[str, Any], *, svg: Path | None,
                     accepted: bool, current_revision: bool) -> dict[str, Any]:
    """Public delivery and internal acceptance are independent dimensions."""
    available = bool(svg and substantive_editable_svg(svg))
    strict = result.get("strict_acceptance") or {}
    bound = bool(current_revision)
    if bound and strict.get("svg_sha256") and available:
        bound = hashlib.sha256(svg.read_bytes()).hexdigest() == strict["svg_sha256"]
    issues = (strict.get("remaining_issues") or []) if bound else []
    blocker = strict.get("repair_blocker") if bound else None
    stop = result.get("internal_stop_reason") or result.get("reason")
    if available:
        message = "已交付可编辑 SVG。"
        if issues:
            message += f"仍有 {len(issues)} 项检查问题，详见交付说明。"
        elif not accepted:
            message += "质量检查尚未全部完成或通过，详见交付说明。"
        status = "delivered"
    else:
        status = "not_generated"
        message = "尚未生成有效 SVG。"
    return {"delivery_status": status, "remaining_issues": issues,
            "issue_evidence_matches_delivery": bound,
            "repair_blocker": blocker, "repair_stop_reason": stop,
            "quality_check_status": "passed" if accepted else "needs_attention",
            "user_message": message}


def package_best_available(run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Publish a stable product artifact without weakening benchmark acceptance.

    A quality gate may reject the current run while a useful editable candidate
    already exists.  Product delivery exposes that candidate as a reviewable
    draft; benchmark status remains unchanged and auditable.
    """
    run_dir = run_dir.resolve()
    delivery_dir = run_dir / "delivery"
    delivery_dir.mkdir(parents=True, exist_ok=True)
    selected = _candidate_source(run_dir, result)
    strict = result.get("strict_acceptance")
    # A source-gate/provider fallback may deliberately carry status=complete
    # because it has a durable SVG, but it is not a strict acceptance.
    accepted = bool(result.get("status") == "complete"
                    and isinstance(strict, dict) and strict.get("accepted") is True
                    and selected and selected[0] == "accepted_current_revision"
                    and result.get("artifact_status") != "editable_draft")
    # New V10 attestations remain byte-bound at the final publication boundary,
    # including packaging after a process restart. Legacy records are preserved
    # for historical views; they do not gain a new hash attestation here.
    if accepted and "critic_artifact_hashes_match" in strict:
        directory = selected[1]
        try:
            accepted = bool(strict.get("critic_artifact_hashes_match") is True
                and rasterization_matches(directory / "final.svg", directory / "final.png")
                and strict.get("svg_sha256") == hashlib.sha256((directory / "final.svg").read_bytes()).hexdigest()
                and strict.get("png_sha256") == hashlib.sha256((directory / "final.png").read_bytes()).hexdigest())
        except OSError:
            accepted = False
    deliverable = bool(selected and selected[0] != "raster_source_preview")
    source_gate_rejected = result.get("status") == "needs_revision" and result.get("reason") == "source_gate_rejected"
    record: dict[str, Any] = {
        "schema": "scientific_figure_delivery/v1",
        "public_status": "ready" if deliverable else ("needs_revision" if source_gate_rejected else "processing"),
        "quality_status": (
            "accepted" if accepted else (
                "needs_review" if deliverable else (
                    "source_gate_rejected" if source_gate_rejected else "retry_queued"
                )
            )
        ),
        "internal_harness_status": result.get("status"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": selected[0] if selected else None,
        "artifacts": {},
    }
    if not selected:
        # Previously published placeholder files must not remain reachable at
        # canonical product links after their metadata is corrected.
        if is_placeholder_svg(delivery_dir / "final.svg"):
            rejected = delivery_dir / "debug_rejected" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            rejected.mkdir(parents=True, exist_ok=True)
            for name in ("final.svg", "final.png", "final.raster.json", "final.pptx"):
                old = delivery_dir / name
                if old.is_file():
                    shutil.move(str(old), str(rejected / name))
            record["quarantined_placeholder"] = str(rejected)
        record["user_message"] = "正在自动切换生成路径；任务会从持久化断点继续。"
    else:
        source_kind, source_dir = selected
        if source_kind == "raster_source_preview":
            selection = _read(run_dir / "sketch_preflight" / "sketch_selection_v6.json")
            try:
                index = int(selection.get("selected_index", 0))
            except (TypeError, ValueError):
                index = 0
            source_png = source_dir / f"sketch_candidate_{index}.png"
            preview_dir = delivery_dir / "preview"
            preview_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_png, preview_dir / "source.png")
            record["preview"] = {"png": str(preview_dir / "source.png")}
            record["user_message"] = (
                "候选草图已保留，但科学结构检查发现关键关系缺失；需要局部修订草图后再进入 SVG 装配。"
                if source_gate_rejected
                else "结构草图已保留，系统正在重建原生可编辑 SVG。"
            )
            (run_dir / "delivery.json").write_text(
                json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            return record
        if source_kind == "editable_geometry_draft":
            selection = _read(run_dir / "sketch_preflight" / "sketch_selection_v6.json")
            try:
                index = int(selection.get("selected_index", 0))
            except (TypeError, ValueError):
                index = 0
            source_svg = source_dir / f"sketch_candidate_{index}.svg"
            source_png = source_dir / f"sketch_candidate_{index}.png"
            source_scene = None
        else:
            source_svg = source_dir / "final.svg"
            source_png = source_dir / "final.png"
            source_scene = source_dir / "scene.json"

        shutil.copy2(source_svg, delivery_dir / "final.svg")
        preview_ready = False
        if rasterization_matches(source_svg, source_png):
            shutil.copy2(source_png, delivery_dir / "final.png")
            shutil.copy2(source_png.with_suffix(".raster.json"), delivery_dir / "final.raster.json")
            preview_ready = True
        else:
            try:
                render_svg(delivery_dir / "final.svg", delivery_dir / "final.png")
                preview_ready = True
            except (OSError, SvgRasterizationError) as exc:
                record["preview_error"] = str(exc)
        record["artifacts"].update({
            "svg": str(delivery_dir / "final.svg"),
            "png": str(delivery_dir / "final.png") if preview_ready else None,
        })
        if source_scene and source_scene.is_file():
            shutil.copy2(source_scene, delivery_dir / "scene.json")
        if source_kind != "editable_geometry_draft":
            record.update(delivery_summary(result, svg=delivery_dir / "final.svg",
                accepted=accepted, current_revision=source_dir == run_dir))
            notes = [record["user_message"], "", "文件：final.svg（可编辑）、final.png（预览）", ""]
            obligations = sketch_reconstruction_obligations(run_dir)
            if obligations:
                record["sketch_reconstruction_obligations"] = obligations
                (delivery_dir / "sketch_reconstruction_obligations.json").write_text(
                    json.dumps(obligations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                notes.append("草图阶段纠错清单（历史问题，未逐项确认解决；不等同于最终图仍有这些错误）：")
                for field in ("known_findings", "uncertain_findings", "svg_corrections"):
                    for finding in obligations[field]:
                        notes.append("- " + field + ": " + json.dumps(finding, ensure_ascii=False))
                notes.append("")
            for issue in record["remaining_issues"]:
                if isinstance(issue, dict):
                    notes.append(f"- {issue.get('region_id', '图中区域')}: {issue.get('evidence', '')}")
                    if issue.get('repair_scope'):
                        notes.append(f"  建议修补：{issue['repair_scope']}")
            if record["repair_blocker"]:
                notes.append("修补阻塞：" + json.dumps(record["repair_blocker"], ensure_ascii=False))
            if record["repair_stop_reason"]:
                notes.append("修补停止原因：" + str(record["repair_stop_reason"]))
            if not record["issue_evidence_matches_delivery"]:
                notes.append("交付的是保留版本；未将其他版本的问题记录作为本图的已确认问题。")
            (delivery_dir / "DELIVERY.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
            record["delivery_notes"] = str(delivery_dir / "DELIVERY.md")
        else:
            record["user_message"] = "已保留结构草稿，尚未生成最终 SVG。"

    (run_dir / "delivery.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return record


def recover_interrupted_editable_result(
    run_dir: Path,
    result: dict[str, Any] | None,
    *,
    stop_reason: str,
) -> dict[str, Any] | None:
    """Recover an already rendered editable figure after orchestration interruption.

    This performs no model calls and does not change visible SVG geometry.  It is
    intentionally limited to runs that already contain a meaningful native SVG
    and its optional PNG render.  If possible, it also compiles the auxiliary
    PPTX from the durable SceneSpec.  Strict quality acceptance remains
    separate from product artifact availability.
    """

    run_dir = run_dir.resolve()
    svg_path = run_dir / "final.svg"
    png_path = run_dir / "final.png"
    if not substantive_editable_svg(svg_path):
        return None

    # A renderer can be interrupted between writing SVG and its preview.  Try
    # to restore the ancillary PNG, but never reject an otherwise valid
    # editable SVG because the preview renderer is unavailable.
    if not rasterization_matches(svg_path, png_path):
        try:
            render_svg(svg_path, png_path)
        except (OSError, SvgRasterizationError) as exc:
            # Keep the valid SVG, but do not advertise a stale/mismatched PNG.
            (run_dir / "preview_error.json").write_text(json.dumps({"error": str(exc)}))

    existing = dict(result or {})
    strict = existing.get("strict_acceptance")
    if not isinstance(strict, dict):
        strict = _read(run_dir / "acceptance.json")
    if not strict:
        strict = {
            "accepted": False,
            "reasons": ["orchestration ended before strict acceptance was recorded"],
        }

    recovered_at = datetime.now(timezone.utc).isoformat()
    recovered = {
        **existing,
        "status": "complete",
        "reason": None,
        "phase": "interrupted_artifact_recovery",
        "artifact_status": "editable_ready",
        "quality_status": "accepted" if strict.get("accepted") else "review_recommended",
        "strict_acceptance": strict,
        "internal_stop_reason": stop_reason,
        "run_dir": str(run_dir),
        "svg": str(svg_path),
        "png": str(png_path) if rasterization_matches(svg_path, png_path) else None,
        "interrupted_artifact_recovery": {
            "schema": "interrupted_editable_artifact_recovery/v1",
            "recovered_at": recovered_at,
            "model_calls_added": 0,
            "visible_geometry_changed": False,
            "stop_reason": stop_reason,
        },
    }
    delivery = package_best_available(run_dir, recovered)
    if not strict.get("accepted"):
        delivery["quality_status"] = "review_recommended"
        delivery["user_message"] = (
            "已交付可编辑 SVG，已从运行中断中恢复；自动修补或质量检查未完成，详见交付说明。"
        )
        (run_dir / "delivery.json").write_text(
            json.dumps(delivery, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    recovered["delivery"] = delivery
    (run_dir / "interrupted_artifact_recovery.json").write_text(
        json.dumps(recovered["interrupted_artifact_recovery"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return recovered
