"""New capability ablations over the exact existing Full mixed harness.

Historical modules, conditions, policy and existing outputs are read-only.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = ('native_build_only', 'no_detailed_guidance')
MODEL = 'qwen3.8-flash'
IMAGE_MODEL = 'Qwen/Qwen-Image-2.1'
BASE_POLICY = HERE / 'policies/qwen_full.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


@lru_cache(maxsize=1)
def original_runtime():
    from . import mixed_runtime
    mixed_runtime.verify_sources()
    return mixed_runtime


def effective_settings(variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown revised ablation')
    return {
        'hierarchical_contract': True, 'persistent_state': 'unchanged',
        'text_shapes_paths_connectors': True,
        'python_data_chart_tool': variant != 'native_build_only',
        'high_level_data_chart_operators': variant != 'native_build_only',
        'local_T2I_icon_tool': variant != 'native_build_only',
        'maximum_logical_local_icons': 0 if variant == 'native_build_only' else 2,
        'initial_whole_figure_sketch': False,
        'current_candidate_image_visible': True, 'deterministic_diagnostics_visible': True,
        'independent_critic_executed': True,
        'detailed_independent_critic_guidance_visible': variant != 'no_detailed_guidance',
        'critic_target_IDs_for_unchanged_repair_permissions': True,
        'internal_critic_candidate_selection': 'unchanged bounded candidate-bound best_verified',
        'model_authored_local_revision_enabled': True, 'max_model_repairs': 2,
        'max_internal_critic_passes': 3, 'external_score_selection': False,
    }


@lru_cache(maxsize=2)
def harness_class(variant):
    rt = original_runtime()
    base = rt.harness_class('full')
    if variant == 'native_build_only':
        from .native_build_only import build_harness
    elif variant == 'no_detailed_guidance':
        from .no_detailed_guidance import build_harness
    else:
        raise ValueError('Unknown revised condition')
    cls = build_harness(base, rt)
    assert cls.MAX_MODEL_REPAIRS == base.MAX_MODEL_REPAIRS == 2
    assert cls.MAX_CRITIC_PASSES == base.MAX_CRITIC_PASSES == 3
    return cls


def runtime_sources():
    return original_runtime().runtime_sources()


def validate_policy(policy):
    rt = original_runtime()
    validated = rt.selected_policy(policy, 'full')
    # The two scientific interventions are runtime capabilities, not a new
    # routing/repair budget/prompt-profile policy.
    if canonical(validated) != canonical(json.loads(BASE_POLICY.read_text())):
        raise ValueError('Every new arm must use the identical historical Qwen Full policy')
    return validated


def prepare_run(payload, args, output, *, variant, policy):
    rt = original_runtime()
    validate_policy(policy)
    if args.controller_model != MODEL or args.strong_model != MODEL or args.image_model != IMAGE_MODEL:
        raise ValueError('One unchanged Qwen controller/critic and declared image model required')
    if args.sketch or args.reference or args.prompt_semantic_authority:
        raise ValueError('No source/GT/style reference or whole-figure sketch enters generation')
    rt.load_mixed().base.mixed.prompt_first_payload(payload)
    output = Path(output)
    if any((output / name).exists() for name in ('source_sketch.png', 'sketch_preflight', 'source_crops_v6.json')):
        raise ValueError('Forbidden source state')
    receipt = {
        'schema': 'capability-ablation-runtime/v1', 'variant': variant,
        'input_sha256': hashlib.sha256(canonical(payload)).hexdigest(),
        'policy': policy, 'policy_sha256': hashlib.sha256(canonical(policy)).hexdigest(),
        'source_sha256': runtime_sources(),
        'models': {'controller': MODEL, 'critic': MODEL, 'declared_local_icon': IMAGE_MODEL},
        'effective': effective_settings(variant),
        'declared_limits': {name: getattr(args, name) for name in (
            'max_turns', 'max_runtime_minutes', 'max_model_calls', 'max_resumes')},
        'candidate_selection': 'same bounded internal critic; no external-score or quality rerolls',
    }
    marker = output / 'mixed_ablation_mode.json'
    if args.resume:
        if not marker.is_file() or json.loads(marker.read_text()) != receipt:
            raise ValueError('Resume requires the same condition, input, source and policy')
        if not (output / 'agent_state.json').is_file():
            raise ValueError('No genuine checkpoint')
        result_path = output / 'v10_result.json'
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        if result.get('status') == 'complete' or result.get('operation_complete') is True:
            raise ValueError('A completed workflow cannot be rerolled')
    else:
        if any(output.iterdir()):
            raise ValueError('Cold workflow requires an empty output directory')
        with marker.open('x') as stream:
            stream.write(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    return receipt
