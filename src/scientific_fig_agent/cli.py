"""Command-line interface for FigArchitect's prompt-first workflows."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


PACKAGE = Path(__file__).resolve().parent
VARIANTS = ("full", "native_build_only", "no_detailed_guidance", "no_hierarchy", "no_local_model_repair")
PROFILES = ("qwen", "deepseek")


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _new_output(path: Path) -> Path:
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def _run(arguments: argparse.Namespace, input_path: Path, output: Path) -> dict:
    from ._runtime.entrypoint import workflow_info
    from .local_gateway import local_gateway

    input_path = input_path.resolve(strict=True)
    payload = _json(input_path)
    prompt = payload.get("prompt") or payload.get("figure_description")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{input_path.name} must contain a nonempty prompt")
    info = workflow_info(arguments.variant, arguments.profile)
    policy_model = info.get("model") or info["controller"]
    controller_model = os.environ.get("FIGARCHITECT_CONTROLLER_MODEL") or policy_model
    controller_url = os.environ.get("FIGARCHITECT_CONTROLLER_URL")
    controller_key = os.environ.get("FIGARCHITECT_CONTROLLER_KEY", "")
    image_url = os.environ.get("FIGARCHITECT_IMAGE_URL") or None
    image_key = os.environ.get("FIGARCHITECT_IMAGE_KEY") or None
    image_model = os.environ.get("FIGARCHITECT_IMAGE_MODEL") or "Qwen/Qwen-Image-2.1"
    if not controller_url:
        raise ValueError("Set FIGARCHITECT_CONTROLLER_URL to your OpenAI-compatible /v1 endpoint")
    if arguments.variant != "native_build_only" and not image_url:
        raise ValueError("Set FIGARCHITECT_IMAGE_URL for this workflow, or select --variant native_build_only")
    if arguments.variant == "native_build_only":
        image_url = image_key = None

    output = _new_output(output)
    inherited = {name: os.environ[name] for name in (
        "PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR",
        "SCIFIG_NODE_BINARY", "NODE_PATH",
    ) if name in os.environ}
    with local_gateway(run_dir=output, controller_base_url=controller_url,
                       controller_api_key=controller_key, controller_model=controller_model,
                       controller_requested_model=policy_model,
                       image_base_url=image_url, image_api_key=image_key, image_model=image_model) as gateway:
        env = {**inherited, **gateway.env}
        env.update({
            "SCIFIG_API_BASE_URL": gateway.base_url,
            "SCIFIG_API_KEY": gateway.api_key,
            "SCIFIG_HARNESS_RUN_DIR": str(output),
            "SCIFIG_ICON_POOL_ROOT": str(output / "icons"),
            "SCIFIG_ICON_POOL_READ_ONLY": "1",
            "SCIFIG_EXPERIMENT_TASK_ID": output.name,
            "SCIFIG_EXPERIMENT_DATASET": str(arguments.dataset or payload.get("dataset") or "custom"),
            "SCIFIG_EXPERIMENT_TASK_CATEGORY": str(arguments.category or payload.get("category") or "paper"),
            "PYTHONUNBUFFERED": "1",
        })
        cmd = [sys.executable, "-m", "scientific_fig_agent.cli", "_worker",
               "--variant", arguments.variant, "--profile", arguments.profile,
               "--input", str(input_path), "--output", str(output)]
        subprocess.run(cmd, env=env, check=True, timeout=90 * 60)
    result_path = output / "v10_result.json"
    result = _json(result_path) if result_path.is_file() else {}
    outcome_path = output / "run_outcome_v10.json"
    outcome = _json(outcome_path) if outcome_path.is_file() else {}
    return {
        "output": str(output),
        "status": result.get("status", "no_result"),
        "quality_status": result.get("quality_status"),
        "public_generation_success": outcome.get("public_generation_success", False),
        "strict_quality_accepted": outcome.get("strict_quality_accepted", False),
        "svg": str(output / "final.svg") if (output / "final.svg").is_file() else None,
        "png": str(output / "final.png") if (output / "final.png").is_file() else None,
    }


def _worker(arguments: argparse.Namespace) -> None:
    from ._runtime.child_wiring import install_worker_gateway
    install_worker_gateway(os.environ["SCIFIG_API_BASE_URL"], os.environ["SCIFIG_API_KEY"])
    from ._runtime.entrypoint import run_workflow

    run_workflow(arguments.variant, arguments.profile, arguments.input, arguments.output)


def _smoke(output: Path) -> dict:
    from ._runtime.entrypoint import workflow_info
    from .assembly.svg_rasterizer import rasterization_matches, render_svg

    info = workflow_info("full", "qwen")
    output = _new_output(output)
    scene = {
        "canvas": {"width": 640, "height": 180, "background": "#ffffff"},
        "elements": [
            {"id": "input", "type": "rect", "x": 40, "y": 54, "w": 208, "h": 72, "rx": 8, "fill": "#e2edf7"},
            {"id": "output", "type": "rect", "x": 392, "y": 54, "w": 208, "h": 72, "rx": 8, "fill": "#def1e9"},
            {"id": "flow", "type": "connector", "points": [[248, 90], [390, 90]], "stroke": "#244261", "arrow": True},
            {"id": "label-input", "type": "text", "text": "Input sequence", "x": 66, "y": 78, "w": 170, "h": 38, "fontSize": 21},
            {"id": "label-output", "type": "text", "text": "Prediction", "x": 435, "y": 78, "w": 150, "h": 38, "fontSize": 21},
        ],
    }
    scene_path, svg, png = output / "scene.json", output / "final.svg", output / "final.png"
    scene_path.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    subprocess.run([os.environ.get("SCIFIG_NODE_BINARY", "node"), str(PACKAGE / "assembly/procedural_scene_renderer.mjs"),
                    str(scene_path), str(svg)], check=True, timeout=30)
    render_svg(svg, png)
    if not rasterization_matches(svg, png):
        raise RuntimeError("Rendered PNG does not match the current SVG")
    return {"status": "verified", "model_calls": 0, "profile": info, "svg": str(svg), "png": str(png)}


def _batch(arguments: argparse.Namespace) -> int:
    inputs = sorted(arguments.inputs.glob("*.json"))
    if not inputs:
        raise ValueError(f"No JSON inputs in {arguments.inputs}")
    output = _new_output(arguments.output)

    def run_one(path: Path) -> dict:
        try:
            return {"input": path.name, **_run(arguments, path, output / path.stem)}
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            return {"input": path.name, "status": "failed", "error": str(exc)}

    with ThreadPoolExecutor(max_workers=arguments.jobs) as executor:
        results = list(executor.map(run_one, inputs))
    path = output / "batch_summary.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)
    return int(any(not row.get("public_generation_success") for row in results))


def _workflow_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", choices=PROFILES, default="qwen")
    parser.add_argument("--variant", choices=VARIANTS, default="full")


def main(argv: list[str] | None = None) -> int:
    if (argv if argv is not None else sys.argv[1:])[:1] == ["_worker"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("command")
        _workflow_flags(parser)
        parser.add_argument("--input", required=True, type=Path)
        parser.add_argument("--output", required=True, type=Path)
        _worker(parser.parse_args(argv))
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Validate a workflow without API calls")
    _workflow_flags(check)
    smoke = commands.add_parser("smoke", help="Render a small editable scene without API calls")
    smoke.add_argument("--output", type=Path, default=Path("runs/smoke"))
    run = commands.add_parser("run", help="Generate one figure from an input JSON file")
    run.add_argument("--input", type=Path, required=True)
    batch = commands.add_parser("batch", help="Generate figures from a directory of JSON files")
    batch.add_argument("--inputs", type=Path, required=True)
    batch.add_argument("--jobs", type=int, default=1)
    for cmd in (run, batch):
        _workflow_flags(cmd)
        cmd.add_argument("--output", type=Path, required=True, help="New output directory")
        cmd.add_argument("--dataset", help="Optional dataset label")
        cmd.add_argument("--category", help="Optional task category, e.g. paper or academic")
    args = parser.parse_args(argv)
    if args.command == "batch" and args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        if args.command == "check":
            from ._runtime.entrypoint import workflow_info

            result = workflow_info(args.variant, args.profile)
        elif args.command == "smoke":
            result = _smoke(args.output)
        elif args.command == "run":
            result = _run(args, args.input, args.output)
        else:
            return _batch(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"figarchitect: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(args.command == "run" and not result.get("public_generation_success"))


if __name__ == "__main__":
    raise SystemExit(main())
