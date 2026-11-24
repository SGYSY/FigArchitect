from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image


def isolated_icon_pool_enabled() -> bool:
    """An explicit namespace opts in; ordinary V10 keeps its existing pool."""
    return bool(os.environ.get("SCIFIG_ICON_POOL_ROOT", "").strip())


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def normalize_icon_key(value: Any, *, fallback: str = "icon") -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value or "").strip().lower())
    return normalized.strip("_") or fallback


def audit_icon_file(path: Path) -> dict[str, Any]:
    """Run cheap, deterministic checks before an icon can enter the shared pool.

    Semantic correctness and family consistency still require the source-conditioned
    critic.  These checks prevent empty files, opaque tiles, clipped foregrounds and
    extremely sparse/noisy candidates from being promoted even when a critic response
    is malformed.
    """
    try:
        with Image.open(path).convert("RGBA") as image:
            width, height = image.size
            alpha = image.getchannel("A")
            bbox = alpha.getbbox()
            extrema = alpha.getextrema()
            opaque_pixels = sum(1 for value in alpha.getdata() if value >= 16)
    except (OSError, ValueError) as exc:
        return {"passed": False, "reason": f"unreadable icon: {exc}"}

    total = max(1, width * height)
    foreground_ratio = opaque_pixels / total
    edge_band = max(1, round(min(width, height) * 0.015))
    edge_pixels = 0
    edge_foreground = 0
    pixels = alpha.load()
    for y in range(height):
        for x in range(width):
            if x < edge_band or y < edge_band or x >= width - edge_band or y >= height - edge_band:
                edge_pixels += 1
                edge_foreground += int(pixels[x, y] >= 16)
    edge_foreground_ratio = edge_foreground / max(1, edge_pixels)
    reasons: list[str] = []
    if width < 64 or height < 64:
        reasons.append("icon is smaller than 64 px")
    if not bbox or extrema[1] == 0:
        reasons.append("icon has no visible foreground")
    if extrema[0] == 255:
        reasons.append("icon is a fully opaque rectangular tile")
    if foreground_ratio < 0.015:
        reasons.append("foreground is too sparse")
    if foreground_ratio > 0.88:
        reasons.append("foreground occupies almost the whole tile")
    if edge_foreground_ratio > 0.35:
        reasons.append("foreground is clipped or lacks safe edge margin")
    return {
        "passed": not reasons,
        "reason": "; ".join(reasons) if reasons else "deterministic asset checks passed",
        "width": width,
        "height": height,
        "foreground_bbox": list(bbox) if bbox else None,
        "foreground_ratio": round(foreground_ratio, 4),
        "edge_foreground_ratio": round(edge_foreground_ratio, 4),
        "has_alpha_background": extrema[0] < 255,
    }


class AcademicIconPool:
    """Exact family/variant storage for quality-gated reusable academic icons."""

    SCHEMA = "academic_icon_pool/v2"
    COLD_SCHEMA = "academic_icon_pool/cold-start-v1"

    def __init__(self, root: Path, manifest_path: Path | None = None) -> None:
        self.isolated = isolated_icon_pool_enabled()
        self.root = Path(os.environ["SCIFIG_ICON_POOL_ROOT"]).expanduser().resolve() if self.isolated else root
        # Never import the manually seeded v1/v2 manifest into a cold experiment.
        self.manifest_path = (
            self.root / "manifest_cold_v1.json" if self.isolated
            else manifest_path or root / "manifest_v2.json"
        )
        self.read_only = os.environ.get("SCIFIG_ICON_POOL_READ_ONLY", "").strip().lower() in {"1", "true", "yes"}

    def _empty_manifest(self) -> dict[str, Any]:
        return {
            "schema": self.COLD_SCHEMA if self.isolated else self.SCHEMA,
            "minimum_scores": {
                "semantic_match": 80,
                "small_size_legibility": 78,
                "family_consistency": 75,
            },
            "families": {},
        }

    def _read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            return self._empty_manifest()
        try:
            value = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            if self.isolated:
                raise ValueError("invalid isolated icon manifest; refusing to overwrite it") from exc
            return self._empty_manifest()
        if not isinstance(value, dict) or value.get("schema") != self._empty_manifest()["schema"]:
            if self.isolated:
                raise ValueError("isolated icon manifest has an incompatible schema")
            return self._empty_manifest()
        if not isinstance(value.get("families", {}), dict):
            if self.isolated:
                raise ValueError("isolated icon manifest families must be a mapping")
            return self._empty_manifest()
        value.setdefault("families", {})
        value.setdefault("minimum_scores", self._empty_manifest()["minimum_scores"])
        return value

    @staticmethod
    def generated_provenance_valid(provenance: Any, digest: str) -> bool:
        """Require code-owned generation evidence, not just an 'approved' flag.

        This is a provenance gate, not proof that a model's semantic review is
        correct. The latter remains the responsibility of source-conditioned QA.
        """
        if not isinstance(provenance, dict):
            return False
        generation = provenance.get("generation")
        if not isinstance(generation, dict):
            return False
        completed = generation.get("completed_attempt")
        history = generation.get("attempt_history")
        return bool(
            provenance.get("asset_kind") == "generated_local_icon"
            and provenance.get("source_run") and provenance.get("model")
            and provenance.get("candidate_sha256") == digest
            and isinstance(completed, int) and not isinstance(completed, bool) and completed > 0
            and isinstance(history, list)
            and any(isinstance(item, dict) and item.get("status") == "success"
                    and item.get("attempt") == completed for item in history)
        )

    def lookup(self, family_key: str, variant_key: str) -> dict[str, Any] | None:
        family = normalize_icon_key(family_key, fallback="")
        variant = normalize_icon_key(variant_key, fallback="")
        if not family or not variant:
            return None
        try:
            manifest = self._read_manifest()
        except ValueError:
            return None
        family_record = manifest.get("families", {}).get(family, {})
        variants = family_record.get("variants", {}) if isinstance(family_record, dict) else {}
        record = variants.get(variant) if isinstance(variants, dict) else None
        if not isinstance(record, dict) or record.get("status") != "approved":
            return None
        path = self.root / str(record.get("path") or "")
        if not path.is_file():
            return None
        if self.isolated:
            try:
                path.resolve().relative_to(self.root.resolve())
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except (ValueError, OSError):
                return None
            if digest != record.get("content_sha256") or not self.generated_provenance_valid(record.get("provenance"), digest):
                return None
            minimums = self._empty_manifest()["minimum_scores"]
            if not self._scores_pass(record.get("scores"), minimums):
                return None
        return {**record, "family_key": family, "variant_key": variant, "path": path}

    @staticmethod
    def _scores_pass(scores: Any, minimums: dict[str, Any]) -> bool:
        if not isinstance(scores, dict):
            return False
        try:
            return all(math.isfinite(float(scores[key])) and float(minimum) <= float(scores[key]) <= 100
                       for key, minimum in minimums.items())
        except (KeyError, TypeError, ValueError):
            return False

    def promote(
        self,
        candidate: Path,
        *,
        family_key: str,
        variant_key: str,
        concept: str,
        quality_review: dict[str, Any],
        provenance: dict[str, Any],
    ) -> dict[str, Any]:
        family = normalize_icon_key(family_key)
        variant = normalize_icon_key(variant_key)
        if self.read_only:
            return {"promoted": False, "family_key": family, "variant_key": variant, "reason": "icon pool is read-only"}
        deterministic = audit_icon_file(candidate)
        try:
            minimums = (self._empty_manifest() if self.isolated else self._read_manifest()).get("minimum_scores", {})
            scores = {key: float(quality_review.get(key) or 0) for key in self._empty_manifest()["minimum_scores"]}
        except (TypeError, ValueError):
            return {"promoted": False, "reason": "invalid review scores or manifest"}
        approved = bool(
            quality_review.get("approved_as_local_asset") is True
            and deterministic.get("passed") is True
            and self._scores_pass(scores, minimums)
        )
        if not approved:
            return {
                "promoted": False,
                "family_key": family,
                "variant_key": variant,
                "scores": scores,
                "deterministic_audit": deterministic,
                "reason": quality_review.get("reason") or deterministic.get("reason"),
            }

        content = candidate.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if self.isolated and not self.generated_provenance_valid(provenance, digest):
            return {"promoted": False, "family_key": family, "variant_key": variant,
                    "reason": "isolated pool accepts only audited generated-local-icon provenance"}
        relative = Path("families_cold" if self.isolated else "families") / family / f"{variant}__{digest[:12]}.png"
        destination = self.root / relative
        if self.isolated:
            try:
                destination.resolve().relative_to(self.root.resolve())
            except ValueError:
                return {"promoted": False, "reason": "isolated asset destination escapes its pool root"}

        lock_path = self.manifest_path.with_suffix(".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                manifest = self._read_manifest()
            except ValueError as exc:
                return {"promoted": False, "reason": str(exc)}
            family_record = manifest.setdefault("families", {}).setdefault(
                family,
                {"family_key": family, "variants": {}},
            )
            if not isinstance(family_record, dict) or not isinstance(family_record.get("variants", {}), dict):
                return {"promoted": False, "reason": "invalid family record; refusing to overwrite it"}
            variants = family_record.setdefault("variants", {})
            previous = variants.get(variant)
            if not isinstance(previous, dict) or not self._scores_pass(previous.get("scores"), minimums):
                previous = None
            if self.isolated and previous and self.lookup(family, variant) is None:
                previous = None
            previous_score = sum(float((previous or {}).get("scores", {}).get(key) or 0) for key in scores)
            new_score = sum(scores.values())
            selected = not previous or new_score >= previous_score
            if selected:
                # Commit the complete asset before atomically publishing its record.
                _atomic_bytes(destination, content)
                variants[variant] = {
                    "status": "approved",
                    "concept": concept,
                    "path": str(relative),
                    "content_sha256": digest,
                    "scores": scores,
                    "deterministic_audit": deterministic,
                    "quality_reason": quality_review.get("reason", ""),
                    "provenance": provenance,
                    "approved_at": datetime.now(timezone.utc).isoformat(),
                }
            _atomic_bytes(self.manifest_path, (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        return {
            "promoted": True,
            "selected": selected,
            "family_key": family,
            "variant_key": variant,
            "path": str(destination if selected else self.root / str(previous["path"])),
            "scores": scores,
            "deterministic_audit": deterministic,
        }
