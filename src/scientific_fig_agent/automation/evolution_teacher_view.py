"""Deterministic, all-case teacher view over an unchanged verified corpus.

No score sorting, sample selection, model call, or spending-limit change.
Exact source/trace identity and full-item hashes are always retained. Detailed
payload compression is explicit and reversible by reading the frozen corpus.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import PurePosixPath

VIEW_SCHEMA = 'scifig-bounded-teacher-view/v1'
VIEW_LEVELS = ((320, 12, 4), (160, 8, 3), (96, 4, 3), (64, 2, 2), (32, 1, 1), (0, 0, 0))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def encoded_size(value):
    return len(canonical(value))


def full_teacher_summaries(corpus):
    """Truthful units/unknowns also when a small corpus needs no compression."""
    rows = []
    for item in corpus['evidence']:
        row = {key: copy.deepcopy(item[key]) for key in
               ('id', 'task_id', 'source_family', 'models', 'outcome', 'observations', 'source', 'trace')}
        row['full_evidence_sha256'] = sha(item)
        if item['observations'].get('external_execution'):
            row['outcome']['strict_quality_accepted'] = None
            row['outcome']['strict_measurement'] = 'not_measured_by_this_harness'
            row['observations']['critic_count'] = None
            row['models'] = [{'model': r['model'], 'stage': r['stage'], 'recorded_units': r['calls'],
                              'unit': 'terminal turn aggregate, not API requests'} for r in item['models']]
        rows.append(row)
    return rows


def bounded(value, text_limit, list_limit, depth):
    if isinstance(value, str):
        if len(value) <= text_limit:
            return value
        return {'excerpt': value[:text_limit], 'original_chars': len(value),
                'truncated': True, 'full_value_sha256': sha(value)}
    if isinstance(value, (dict, list)) and depth <= 0:
        return {'omitted_nested_contents': True, 'kind': type(value).__name__,
                'original_items': len(value), 'full_value_sha256': sha(value)}
    if isinstance(value, dict):
        return {key: bounded(value[key], text_limit, list_limit, depth - 1) for key in sorted(value)}
    if isinstance(value, list):
        if len(value) <= list_limit:
            return [bounded(item, text_limit, list_limit, depth - 1) for item in value]
        # Temporal head+tail; never ranked by score, status, outcome or source.
        head = (list_limit + 1) // 2
        tail = list_limit // 2
        indices = list(range(head)) + list(range(len(value) - tail, len(value)))
        return {'items': [bounded(value[i], text_limit, list_limit, depth - 1) for i in indices],
                'kept_indices': indices, 'original_items': len(value), 'omitted_items': len(value) - len(indices),
                'selection': 'source order head and tail', 'full_value_sha256': sha(value)}
    return value


def detail_excerpts(value):
    """Small deterministic cues even when nested detail does not fit."""
    leaves = []
    def collect(node):
        if isinstance(node, dict):
            for key in sorted(node):
                collect(node[key])
        elif isinstance(node, list):
            for child in node:
                collect(child)
        elif isinstance(node, str) and len(node) >= 60 and not node.startswith('/'):
            leaves.append(node)
    collect(value)
    if not leaves:
        return None
    indices = [0] if len(leaves) == 1 else [0, len(leaves) - 1]
    return {'text_leaf_indices': indices, 'total_text_leaves': len(leaves),
            'excerpts_first_72_chars': [leaves[i][:72] for i in indices]}


def case_view(item, level):
    observed = item['observations']
    core = {key: item[key] for key in ('id', 'task_id', 'source_family', 'outcome', 'source', 'trace')}
    core['models_table'] = {'columns': ['model', 'stage', 'recorded_units'],
        'rows': [[r.get('model'), r.get('stage'), r.get('calls')] for r in item['models']]}
    core.update(full_evidence_sha256=sha(item),
                attachment_counts={'ledgers': len(item['ledgers']), 'critics': len(item['critics']),
                                   'phase_records': len(item.get('phase_records', []))})
    # These small facts survive even the strongest payload compression.
    core['observed_summary'] = {key: observed.get(key) for key in ('initial_failure_types', 'final_failure_types',
        'observed_tools', 'critic_count', 'score_before', 'score_after', 'causal_repair_success_established')}
    failures = observed.get('tool_failure_evidence') or {}
    core['observed_summary']['tool_failure_code_counts'] = failures.get('code_call_counts', {})
    phases = observed.get('phase_observations', [])
    counts = Counter((str(row.get('phase')), str(row.get('model')), str(row.get('status')),
                      row.get('usage_known') is True) for row in phases)
    core['observed_summary']['phase_record_counts'] = {
        'columns': ['phase', 'model', 'status', 'usage_known', 'records'],
        'rows': [[*key, count] for key, count in sorted(counts.items())]}
    detail = {key: observed[key] for key in ('critic_repair_suggestions', 'phase_observations',
              'tool_failure_evidence', 'tool_sequence', 'phase_requests') if key in observed}
    if external := observed.get('external_execution'):
        core['outcome'] = {'status': item['outcome']['status'], 'strict_quality_accepted': None,
                           'strict_measurement': 'not_measured_by_this_harness'}
        core['observed_summary']['critic_count'] = None
        core['models_table']['recorded_unit'] = 'terminal turn aggregate, not API requests'
        core['external_execution_summary'] = {key: external[key] for key in ('harness', 'model', 'status',
            'strict_acceptance_not_measured', 'qwen_tool_aliases_assigned', 'internal_critic_count',
            'generation_tokens', 'native_action_count', 'max_single_request_input_tokens')}
        cost = external['cost']
        core['external_execution_summary']['cost'] = {key: cost[key] for key in ('ordinary_input_equivalent_usd',
            'cached_input_equivalent_usd', 'complete_billed_generation_usd', 'unresolved_transport_cost',
            'transport_structured_error_events', 'raw_403_endpoint_error_lines', 'external_judge_cost_included')}
        core['external_execution_summary']['cost']['interpretation'] = 'public API Standard equivalent, not subscription charge'
        actions = external['native_actions']
        core['external_execution_summary']['lexical_checks_or_renderers'] = sorted({name for r in actions
            for name in r.get('lexical_checks_or_renderers', [])})
        core['external_execution_summary']['requested_tool_references_lexical'] = external['rollout_call_summary']['requested_tool_references_lexical']
        core['external_execution_summary']['native_action_sequence'] = [
            [r['line'], r['native_type'], r['status'], r['exit_code'], r.get('command_prefix_60', ''),
             r.get('command_suffix_60', ''), r.get('output_tail', ''), r.get('command_original_chars'),
             r.get('output_original_chars')] for r in actions]
        judge = external['external_judge']
        core['external_execution_summary']['independent_judge'] = {key: judge[key] for key in
            ('kind', 'status', 'score', 'judge_model', 'candidate_sha256', 'source')}
        detail['native_actions'] = actions
        detail['external_judge_reasoning'] = judge['reasoning']
    core['observations_view'] = bounded(detail, *level)
    if level == (0, 0, 0) and (excerpts := detail_excerpts(detail)):
        core['observations_view']['deterministic_text_cues'] = excerpts
    return core


def compact_paths(view):
    """Lossless path-prefix encoding, preserving each marker's exact hash."""
    view = copy.deepcopy(view)
    paths = []
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == 'path' and isinstance(child, str) and child.startswith('/'):
                    paths.append((value, child))
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(view)
    prefixes = sorted({str(PurePosixPath(path).parent.parent if PurePosixPath(path).name in
                           {'execution_trace.json', 'evaluation.json', 'input.json'} else PurePosixPath(path).parent)
                       for _, path in paths})
    keys = {prefix: 'p' + str(index) for index, prefix in enumerate(prefixes)}
    view['path_prefixes'] = {key: prefix for prefix, key in keys.items()}
    view['path_encoding'] = 'path.prefix / path.relative restores the exact original absolute path'
    for marker, path in paths:
        prefix = max((p for p in prefixes if path.startswith(p + '/')), key=len)
        marker['path'] = {'prefix': keys[prefix], 'relative': path[len(prefix) + 1:]}
    records = view.get('development_evidence', [])
    models = sorted({row[0] for record in records for row in record['models_table']['rows']} |
                    {row[1] for record in records for row in record['observed_summary']['phase_record_counts']['rows']})
    model_keys = {name: 'm' + str(index) for index, name in enumerate(models)}
    view['model_names'] = {key: name for name, key in model_keys.items()}
    view['model_record_columns'] = ['model_ref', 'stage', 'recorded_units']
    view['phase_record_columns'] = ['phase', 'model_ref', 'status', 'usage_known', 'records']
    for record in records:
        record['models_table'].pop('columns')
        for row in record['models_table']['rows']:
            row[0] = model_keys[row[0]]
        phase = record['observed_summary']['phase_record_counts']
        phase.pop('columns')
        for row in phase['rows']:
            row[1] = model_keys[row[1]]
    return view


def build_view(corpus, max_chars):
    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError('Teacher view requires a positive existing prompt budget')
    # Stable evidence-id order; adding a score never changes sampling/order.
    records = sorted(corpus['evidence'], key=lambda item: item['id'])
    for level in VIEW_LEVELS:
        view = {'schema': VIEW_SCHEMA, 'full_corpus_sha256': sha(corpus),
                'evidence_count': len(records), 'all_evidence_ids': [item['id'] for item in records],
                'case_selection': 'all records; sorted by evidence id; no quality selection',
                'full_evidence_retained': True, 'details_may_be_truncated': True,
                'detail_projection': 'selected detailed fields; all original fields remain bound by each full_evidence_sha256',
                'view_parameters': {'text_chars': level[0], 'list_items': level[1], 'detail_depth': level[2]},
                'native_action_sequence_columns': ['source_line', 'native_type', 'status', 'exit_code',
                    'command_prefix_60', 'command_suffix_60', 'output_tail_80_or_failed120',
                    'original_command_chars', 'original_output_chars'],
                'native_action_excerpt_note': 'literal source snippets, explicitly truncated; no inferred repair summary; SVG payload omitted',
                'development_evidence': [case_view(item, level) for item in records]}
        view = compact_paths(view)
        if encoded_size(view) <= max_chars:
            return view
    raise ValueError('All-case source/trace/failure/cost core exceeds existing teacher input budget; no cases were dropped')
