"""Select and run one source-bound generation or ablation workflow."""
from __future__ import annotations

import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

from scientific_fig_agent.automation.evolution_runtime import policy_env, policy_hash

from . import mixed_runtime, revised_runtime


VARIANTS = (*mixed_runtime.VARIANTS, *revised_runtime.VARIANTS)
PROFILES = ("qwen", "deepseek")
_POLICIES = Path(__file__).resolve().parent / "policies"
_WORKER_DEFAULTS = {
    "SCIFIG_REQUEST_RETRY": "strict_v1",
    "SCIFIG_RETRY_OWNER": "gateway",
    "SCIFIG_STREAM_RECOVERY": "off",
    "SCIFIG_WAIT_POLICY": "completion_wait_v1",
    "SCIFIG_WAIT_FIRST_PROGRESS_SECONDS": "600",
    "SCIFIG_WAIT_IDLE_SECONDS": "300",
    "SCIFIG_WAIT_IMAGE_RESPONSE_SECONDS": "1200",
    "SCIFIG_WAIT_GATEWAY_GRACE_SECONDS": "30",
    "SCIFIG_AUTO_PREPARE_VISUAL_ASSETS": "1",
    "SCIFIG_ADAPTIVE_TURN_BUDGET": "progress_v1",
    "SCIFIG_INTERNAL_JSON_TRANSPORT": "stream",
    "SCIFIG_ASSEMBLY_OUTPUT_TOKENS": "64000",
    "SCIFIG_IMAGE_TIMEOUT_SECONDS": "1200",
    "SCIFIG_CONTROLLER_TIMEOUT_SECONDS": "1200",
    "SCIFIG_CALL_BUDGET_POLICY": "completion_progress_v1",
    "SCIFIG_CALL_BUDGET_PRIOR_CALLS": "0",
    "SCIFIG_EXPERIMENT_GENERATION": "1",
}


def _workflow(variant: str, profile: str):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown workflow variant: {variant}")
    if profile not in PROFILES:
        raise ValueError(f"Unknown controller profile: {profile}")
    if variant in revised_runtime.VARIANTS:
        if profile != "qwen":
            raise ValueError("Controlled construction and critic ablations require the Qwen Full policy")
        policy = json.loads((_POLICIES / "qwen_full.json").read_text(encoding="utf-8"))
        return revised_runtime, revised_runtime.validate_policy(policy)
    policy = json.loads((_POLICIES / f"{profile}_{variant}.json").read_text(encoding="utf-8"))
    return mixed_runtime, mixed_runtime.selected_policy(policy, variant)


def workflow_info(variant: str, profile: str) -> dict:
    """Resolve the class, policy, and selected tools without an API call."""
    runtime, policy = _workflow(variant, profile)
    settings = (runtime.effective_settings(variant) if runtime is revised_runtime
                else runtime.effective_settings(variant, policy))
    model = policy["routing"]["default_model"]
    return {
        "variant": variant,
        "profile": profile,
        "model": model,
        "controller": model,
        "image_model": mixed_runtime.IMAGE_MODEL,
        "harness": runtime.harness_class(variant).__name__,
        "policy_id": policy["id"],
        "policy_sha256": policy_hash(policy),
        "effective_settings": settings,
    }


def _worker_env(policy, payload, input_path, output_dir, max_runtime_minutes):
    from scientific_fig_agent.api.internal_json_transport import CASE_CLOCK_ENV, case_request_clock

    env = {
        **_WORKER_DEFAULTS,
        **os.environ,
        "SCIFIG_HARNESS_RUN_DIR": str(output_dir),
        "SCIFIG_ICON_POOL_ROOT": str(output_dir / "icons"),
        "SCIFIG_ICON_POOL_READ_ONLY": "1",
        "SCIFIG_EXPERIMENT_TASK_ID": os.environ.get("SCIFIG_EXPERIMENT_TASK_ID")
        or str(payload.get("task_id") or payload.get("id") or input_path.stem),
        "SCIFIG_EXPERIMENT_DATASET": os.environ.get("SCIFIG_EXPERIMENT_DATASET")
        or str(payload.get("dataset") or "local"),
        "SCIFIG_EXPERIMENT_TASK_CATEGORY": os.environ.get("SCIFIG_EXPERIMENT_TASK_CATEGORY")
        or str(payload.get("category") or "custom"),
    }
    env = policy_env(policy, base=env)
    env["SCIFIG_REFERENCE_POOL_EMPTY"] = "1"
    # Completion wait uses phase progress limits. The supervisor owns any
    # physical request limits and the worker still writes the declared clock.
    total_seconds = float(policy["budget"]["minutes"]) * 60
    remaining_seconds = min(total_seconds, max_runtime_minutes * 60)
    with patch.dict(os.environ, env, clear=True):
        clock = case_request_clock(
            total_seconds=total_seconds,
            remaining_seconds=remaining_seconds,
            policy_sha256=policy_hash(policy),
        )
    env[CASE_CLOCK_ENV] = json.dumps(clock)
    return env


def run_workflow(variant: str, profile: str, input_path: str | Path,
                 output_dir: str | Path, *, resume: bool = False, max_turns: int = 24,
                 max_runtime_minutes: float = 60, max_model_calls: int = 48,
                 max_resumes: int = 1) -> dict:
    """Run inside an isolated worker; return the recorded result or raise."""
    if max_turns < 1 or max_model_calls < 1 or max_resumes < 0:
        raise ValueError("Turn and call budgets must be positive and the resume cap nonnegative")
    if not math.isfinite(max_runtime_minutes) or max_runtime_minutes <= 0:
        raise ValueError("Runtime minutes must be positive and finite")
    runtime, policy = _workflow(variant, profile)
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object containing a non-empty prompt")
    cls = runtime.harness_class(variant)
    inherited = mixed_runtime.load_mixed().base.mixed._make_main()

    def strict_parser(*args, **kwargs):
        return argparse.ArgumentParser(*args, **{**kwargs, "allow_abbrev": False})

    namespace = {
        **inherited.__globals__,
        "argparse": SimpleNamespace(**{**vars(argparse), "ArgumentParser": strict_parser}),
        "SourceFirstBoundedFigureHarness": cls,
        "prepare_run": partial(runtime.prepare_run, variant=variant, policy=policy),
    }
    entry = FunctionType(
        inherited.__code__, namespace, inherited.__name__, inherited.__defaults__, inherited.__closure__
    )
    model = policy["routing"]["default_model"]
    argv = [
        "figarchitect-worker", "--input", str(input_path), "--output", str(output_dir),
        "--controller-model", model, "--strong-model", model, "--image-model", mixed_runtime.IMAGE_MODEL,
        "--max-turns", str(max_turns), "--max-runtime-minutes", str(max_runtime_minutes),
        "--max-model-calls", str(max_model_calls), "--max-resumes", str(max_resumes),
    ]
    if resume:
        argv.append("--resume")
    with patch.dict(os.environ, _worker_env(policy, payload, input_path, output_dir, max_runtime_minutes), clear=True):
        with patch.object(sys, "argv", argv):
            entry()
    return json.loads((output_dir / "v10_result.json").read_text(encoding="utf-8"))
