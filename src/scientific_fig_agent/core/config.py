from __future__ import annotations

import os
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "run": {"output_dir": "runs", "canvas": {"width": 1600, "height": 900}, "seed": 17},
    "intent": {"api_enabled": True},
    "retrieval": {
        "reference_pool_path": "data/reference_pool.json",
        "skill_pool_path": "data/skill_pool.json",
        "top_k": 3,
    },
    "sketch": {
        "num_candidates": 2,
        "api_enabled": True,
        "image_enabled": True,
        "vlm_layout_enabled": True,
    },
    "preference": {"api_enabled": True},
    "coordinate_preserving": {
        "enabled": True,
        # The selected sketch supplies geometry only. Final pictorial icons
        # must come from the dedicated Image2 icon generator or generated pool.
        "use_sketch_assets": False,
        "allow_module_bbox_fallback": False,
        "min_crop_pixels": 12,
        "min_ink_coverage": 0.012,
        "require_vlm_crop_review": False,
        "allow_conditional_replacement": False,
        "max_aspect_log_delta": 0.35,
        "min_ink_ratio": 0.55,
        "max_ink_ratio": 1.8,
        "reanalyze_existing_sketch_on_rebuild": True,
    },
    "high_fidelity_reconstruction": {
        "enabled": True,
        "api_enabled": True,
        "icon_policy": "generated_image2_only",
        "min_score_gain": 0.01,
        "min_text_node_ratio": 1.2,
        "min_native_node_ratio": 1.08,
        "preserve_source_canvas": True,
    },
    "generation": {"image_api_enabled": True, "assets_dir": "data/assets", "asset_manifest_path": "data/asset_manifest.json"},
    "visual_critic": {
        "api_enabled": True,
        "max_revisions": 1,
        "min_score": 0.78,
        "preserve_best_candidate": True,
        "candidate_min_gain": 0.01,
    },
    "api": {"base_url": "http://127.0.0.1:9/v1", "chat_model": "gpt-5.5", "image_model": "gpt-image-2", "timeout_seconds": 90},
    "vlm": {"provider": "openai_compatible", "model": "gemini-3.6-flash"},
}


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config = DEFAULT_CONFIG
    if path is None:
        return config
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install PyYAML to load config files: pip install -r requirements.txt") from exc
    user_config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return _merge(config, user_config)


def load_local_env(project_root: str | Path) -> None:
    """Load simple KEY=VALUE entries without overriding shell-provided values."""
    env_path = Path(project_root) / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and value:
            os.environ.setdefault(key, value)
