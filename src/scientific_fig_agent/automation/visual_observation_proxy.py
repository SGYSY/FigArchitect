from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tempfile
from typing import Any

from PIL import Image, ImageOps


DEFAULT_MAX_SIDE = 1440
DEFAULT_MAX_BYTES = 240_000
DEFAULT_MESSAGE_IMAGE_BYTES = 320_000
DEFAULT_SINGLE_IMAGE_BYTES = 180_000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flatten_rgb(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return image.convert("RGB")


def _encode_jpeg(image: Image.Image, quality: int) -> tuple[bytes, bool]:
    """An optimized libjpeg buffer can be too small for valid noisy RGB data."""
    buffer = io.BytesIO()
    fallback = False
    try:
        image.save(buffer, "JPEG", quality=quality, optimize=True,
                   progressive=False, subsampling=0)
    except OSError as exc:
        if str(exc) != "broken data stream when writing image file":
            raise
        # Change Huffman optimization only, not pixels, quality or subsampling.
        # This is a local encode retry; no model/provider request is involved.
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality, optimize=False,
                   progressive=False, subsampling=0)
        fallback = True
    return buffer.getvalue(), fallback


def _publish_jpeg(proxy: Path, payload: bytes) -> None:
    # Decode before publishing and replace only after the whole bounded encode
    # has succeeded. Neither a partial encode nor a late failure poisons cache.
    with Image.open(io.BytesIO(payload)) as image:
        if image.format != "JPEG":
            raise ValueError("Observation proxy encoder did not produce JPEG")
        image.load()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=proxy.parent, prefix="." + proxy.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        temporary.replace(proxy)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _valid_cached_jpeg(proxy: Path, max_bytes: int) -> bool:
    if not proxy.is_file() or not 0 < proxy.stat().st_size <= max_bytes:
        return False
    try:
        with Image.open(proxy) as image:
            if image.format != "JPEG" or max(image.size) > DEFAULT_MAX_SIDE:
                return False
            image.load()
        return True
    except (OSError, ValueError):
        return False


def _write_bounded_jpeg(
    source: Path,
    proxy: Path,
    *,
    max_side: int,
    max_bytes: int,
) -> dict[str, Any]:
    proxy.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as opened:
        original_size = tuple(int(value) for value in opened.size)
        image = _flatten_rgb(opened)
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    encoder_fallbacks = []
    def encode(quality):
        payload, fallback = _encode_jpeg(image, quality)
        if fallback:
            encoder_fallbacks.append({"quality": quality, "dimensions": [image.width, image.height]})
        return payload

    selected_quality = 92
    for quality in (92, 90, 88, 85, 82, 78, 74):
        payload = encode(quality)
        selected_quality = quality
        if len(payload) <= max_bytes:
            break

    while len(payload) > max_bytes and max(image.size) > 640:
        scale = max(640 / max(image.size), 0.88)
        resized = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        )
        image = image.resize(resized, Image.Resampling.LANCZOS)
        payload = encode(selected_quality)

    for quality in (70, 64, 58, 52, 46, 40):
        if len(payload) <= max_bytes:
            break
        selected_quality = quality
        payload = encode(quality)
    _publish_jpeg(proxy, payload)
    return {
        "source_dimensions": list(original_size),
        "proxy_dimensions": [image.width, image.height],
        "quality": selected_quality,
        "encoder_fallbacks": encoder_fallbacks,
        "byte_budget_satisfied": len(payload) <= max_bytes,
    }


def prepare_provider_images(
    images: list[tuple[str, Path]],
    cache_dir: Path,
    *,
    total_max_bytes: int = DEFAULT_MESSAGE_IMAGE_BYTES,
    single_image_max_bytes: int = DEFAULT_SINGLE_IMAGE_BYTES,
) -> list[tuple[str, Path]]:
    """Bound the aggregate image payload of one provider request."""
    valid = [(label, path) for label, path in images if path.is_file()]
    if not valid:
        return []
    per_image_budget = min(
        single_image_max_bytes,
        max(48_000, total_max_bytes // len(valid)),
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[tuple[str, Path]] = []
    for label, path in valid:
        if path.stat().st_size <= per_image_budget:
            prepared.append((label, path))
            continue
        source_hash = _sha256(path)
        proxy = cache_dir / f"{source_hash[:20]}_{per_image_budget}.jpg"
        if not _valid_cached_jpeg(proxy, per_image_budget):
            _write_bounded_jpeg(
                path, proxy, max_side=DEFAULT_MAX_SIDE,
                max_bytes=per_image_budget,
            )
        prepared.append((label, proxy))
    return prepared


def materialize_visual_observation_proxy(
    source: Path | None,
    run_dir: Path,
    *,
    max_side: int = DEFAULT_MAX_SIDE,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[Path | None, dict[str, Any]]:
    """Create a bounded VLM transport image without replacing source authority.

    Some OpenAI-compatible gateways become unreliable when a moderately large
    PNG is embedded as a base64 data URL.  The original image remains the sole
    authoritative artifact and is still used for local crops, provenance and
    fingerprints.  This helper creates only a high-quality observation proxy
    for provider-bound multimodal messages.
    """
    if source is None or not source.is_file():
        return None, {
            "schema": "visual_observation_proxy/v1",
            "source_present": False,
            "proxy_present": False,
        }

    root = run_dir / "visual_sources"
    root.mkdir(parents=True, exist_ok=True)
    proxy = root / "source_model_observation.jpg"
    manifest_path = root / "source_model_observation.json"

    details = _write_bounded_jpeg(
        source, proxy, max_side=max_side, max_bytes=max_bytes
    )

    manifest = {
        "schema": "visual_observation_proxy/v1",
        "source_present": True,
        "proxy_present": True,
        "source_path": str(source.resolve()),
        "source_sha256": _sha256(source),
        "source_bytes": source.stat().st_size,
        "source_dimensions": details["source_dimensions"],
        "proxy_path": str(proxy.resolve()),
        "proxy_sha256": _sha256(proxy),
        "proxy_bytes": proxy.stat().st_size,
        "proxy_dimensions": details["proxy_dimensions"],
        "format": "jpeg",
        "quality": details["quality"],
        "max_side": max_side,
        "max_bytes": max_bytes,
        "authority_note": (
            "The proxy is provider transport evidence derived from the source. "
            "The original source and its fingerprint remain authoritative."
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return proxy, manifest
