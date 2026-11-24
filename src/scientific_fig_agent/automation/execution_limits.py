from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


COMPLEX_FIGURE_TOKENS = {
    "inpaint",
    "key_element",
    "key-elements",
    "poster",
    "dense",
    "complex",
}


@dataclass(frozen=True)
class ExecutionLimits:
    """Hard non-monetary limits for one figure build.

    Price is deliberately not used as a stop condition because image-heavy
    scientific figures have a legitimately wider cost range.  Calls, wall
    time and resume count are provider-independent and auditable.
    """

    standard_runtime_minutes: float = 30.0
    complex_runtime_minutes: float = 45.0
    max_model_calls: int = 120
    max_resumes: int = 1

    def runtime_minutes(self, payload: dict[str, Any]) -> float:
        return (
            self.complex_runtime_minutes
            if infer_runtime_tier(payload) == "complex"
            else self.standard_runtime_minutes
        )


def infer_runtime_tier(payload: dict[str, Any]) -> str:
    explicit = str(payload.get("runtime_tier") or "").strip().lower()
    if explicit in {"standard", "complex"}:
        return explicit

    figure_type = str(payload.get("figure_type") or "").lower()
    task = str(payload.get("task_type") or payload.get("task") or "").lower()
    if any(token in figure_type or token in task for token in COMPLEX_FIGURE_TOKENS):
        return "complex"

    required_regions = payload.get("required_regions")
    if isinstance(required_regions, list) and len(required_regions) >= 8:
        return "complex"

    expected_icons = payload.get("expected_icon_count")
    if isinstance(expected_icons, (int, float)) and expected_icons >= 12:
        return "complex"
    return "standard"


def select_v6_profile(payload: dict[str, Any]) -> str:
    """Choose a phase-routing profile from evidence, not a case ID.

    Prompt-only figures use Terra for reversible construction and Sol for the
    independent critic/acceptance gates. Reference-conditioned figures keep a
    strong global contract, delegate bounded assembly to Terra, then return to
    Sol for major repair and final acceptance.
    """

    explicit = str(payload.get("routing_profile") or "").strip().lower()
    if explicit in {"quality", "balanced", "economy", "reference_hybrid"}:
        return explicit
    if str(payload.get("input_mode") or "prompt").lower() == "reference_image":
        return "reference_hybrid"
    return "economy"


def model_call_count(run_dir: Path) -> int:
    from scientific_fig_agent.automation.physical_call_observation import physical_call_observation
    physical = physical_call_observation(run_dir)
    if physical is not None:
        # The proxy reserves each physical send before dispatch. Its rows
        # already cover SDK/image attempts, including unknown in-flight usage.
        return physical['count']
    total = 0
    for path in sorted(run_dir.glob("model_usage*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            continue
        calls = payload.get("calls")
        if isinstance(calls, list):
            total += len(calls)
    return total


def runner_launch_count(log_path: Path) -> int:
    if not log_path.is_file():
        return 0
    try:
        return sum(
            1 for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.startswith("RUNNER_ATTEMPT ")
        )
    except OSError:
        return 0


PROGRESS_FILES = (
    "task_plan.json",
    "figure_contract.json",
    "asset_candidates.json",
    "scene.json",
    "diagnostics.json",
    "best_candidate.json",
    "acceptance.json",
    "final.svg",
    "final.pptx",
)


def durable_progress_signature(run_dir: Path) -> str:
    """Hash durable construction progress, excluding transient chat traffic."""

    rows: list[tuple[str, int, int]] = []
    for name in PROGRESS_FILES:
        path = run_dir / name
        if path.is_file():
            stat = path.stat()
            rows.append((name, stat.st_size, stat.st_mtime_ns))
    for pattern in ("visual_critic_r*.json", "region_montage_r*.png", "assets/*"):
        paths = [path for path in run_dir.glob(pattern) if path.is_file()]
        if paths:
            newest = max(path.stat().st_mtime_ns for path in paths)
            rows.append((pattern, len(paths), newest))
    encoded = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


TRANSIENT_PROVIDER_TOKENS = (
    "502",
    "503",
    "504",
    "connection reset",
    "connection error",
    "stream disconnected",
    "timed out",
    "timeout",
    "rate limit",
)


def resume_is_justified(*, before: str, after: str, log_tail: str = "") -> tuple[bool, str]:
    """Allow the single resume only after progress or a known transient fault."""

    if before != after:
        return True, "durable_progress_advanced"
    normalized = log_tail.lower()
    if any(token in normalized for token in TRANSIENT_PROVIDER_TOKENS):
        return True, "transient_provider_failure"
    return False, "no_durable_progress_for_resume"


def claim_resume(run_dir: Path, *, resume: bool, max_resumes: int = 1) -> dict[str, Any]:
    """Persistently allow at most ``max_resumes`` resume launches.

    Legacy checkpoints without a state file are treated as having had an
    initial launch and may therefore claim exactly one resume.
    """

    path = run_dir / "execution_resume_guard_v6.json"
    state: dict[str, Any] = {}
    if path.is_file():
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            state = {}

    initial_launches = int(state.get("initial_launches") or 0)
    resumes = int(state.get("resumes") or 0)
    allowed = True
    reason = None
    if resume:
        if resumes >= max(0, max_resumes):
            allowed = False
            reason = "resume_limit_reached"
        else:
            resumes += 1
    else:
        initial_launches += 1

    updated = {
        "schema": "scientific_figure_execution_resume_guard/v1",
        "allowed": allowed,
        "reason": reason,
        "initial_launches": initial_launches,
        "resumes": resumes,
        "max_resumes": max(0, max_resumes),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return updated
