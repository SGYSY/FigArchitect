"""Explicit call warning policy; completion and scientific gates stay authoritative.

Default strict mode retains the historical numerical stop. The opt-in policy
does not manufacture a larger cap: its remaining-call capacity is ``None``.
Every observation still counts durable physical sends, including unknown usage.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import tempfile
import time
from collections.abc import Mapping

POLICY_ENV = 'SCIFIG_CALL_BUDGET_POLICY'
PRIOR_ENV = 'SCIFIG_CALL_BUDGET_PRIOR_CALLS'
COMPLETION_POLICY = 'completion_progress_v1'


def completion_call_budget_enabled(environ: Mapping | None = None) -> bool:
    env = os.environ if environ is None else environ
    value = env.get(POLICY_ENV, 'strict')
    if value not in {'strict', COMPLETION_POLICY}:
        raise ValueError('Unknown explicit call budget policy')
    return value == COMPLETION_POLICY


def prior_call_count(environ: Mapping | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(PRIOR_ENV, '0')
    if not isinstance(raw, str) or re.fullmatch(r'0|[1-9][0-9]*', raw) is None:
        raise ValueError('Prior physical call count must be a nonnegative integer string')
    return int(raw)


def _limit(value) -> int:
    if type(value) is not int or value < 1:
        raise ValueError('The declared call warning/strict limit must be a positive integer')
    return value


def _write(path: Path, value: dict) -> None:
    fd, temporary = tempfile.mkstemp(prefix='.call-budget-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _persist_observation(run_dir: Path, record: dict) -> None:
    root = Path(run_dir)
    if not root.is_dir():
        raise ValueError('Call budget audit requires the existing durable run directory')
    path = root/'call_budget_policy.json'
    with (root/'.call_budget_policy.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        # Another internal phase may have reserved a physical send while this
        # observer waited for the audit lock. Re-read the authoritative ledger
        # under the lock so observer scheduling cannot look like a reset.
        from scientific_fig_agent.automation.execution_limits import model_call_count
        current = model_call_count(root)
        if type(current) is not int or current < 0:
            raise ValueError('Durable model call observation is invalid')
        record.update(observed_local_calls=current,
                      observed_total_calls=record['prior_physical_calls']+current,
                      at_or_above_warning=record['prior_physical_calls']+current >= record['warning_threshold'])
        state = json.loads(path.read_text()) if path.exists() else {
            'schema': 'scifig-completion-call-budget/v1',
            'policy': record['policy'], 'hard_call_limit_enforced': False,
            'warning_threshold': record['warning_threshold'], 'prior_physical_calls': record['prior_physical_calls'],
            'warned_local_call_counts': [], 'last_observed_local_calls': 0,
            'scientific_acceptance_changed': False, 'hard_controller_turn_limit_changed': False,
            'repair_budget_changed': False,
        }
        if (state.get('schema') != 'scifig-completion-call-budget/v1' or
                any(state.get(key) != record[key] for key in ('policy', 'warning_threshold', 'prior_physical_calls')) or
                type(state.get('last_observed_local_calls')) is not int or
                record['observed_local_calls'] < state['last_observed_local_calls'] or
                not isinstance(state.get('warned_local_call_counts'), list)):
            raise ValueError('Call budget policy or durable physical observation changed/reset')
        if (record['at_or_above_warning'] and
                record['observed_local_calls'] not in state['warned_local_call_counts']):
            event = {'schema': 'scifig-completion-call-warning/v1', 'event': 'call_warning_threshold_reached',
                     **record, 'at_epoch': time.time(), 'dispatch_authorized_by_this_warning': False,
                     'next_action': 'Continue only the existing bounded workflow; preserve progress/error, repair and quality gates.'}
            with (root/'call_budget_warnings.jsonl').open('a') as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False)+'\n')
                stream.flush(); os.fsync(stream.fileno())
            state['warned_local_call_counts'].append(record['observed_local_calls'])
        state.update(last_observed_local_calls=record['observed_local_calls'],
                     last_observed_total_calls=record['observed_total_calls'], last_observation=record)
        _write(path, state)


def call_budget_observation(run_dir: Path, call_limit: int, *, phase=None, source=None) -> dict:
    from scientific_fig_agent.automation.execution_limits import model_call_count
    soft = completion_call_budget_enabled()
    threshold = _limit(call_limit)
    count = model_call_count(Path(run_dir))
    if type(count) is not int or count < 0:
        raise ValueError('Durable model call observation is unavailable or invalid')
    declared_prior = prior_call_count() if soft or PRIOR_ENV in os.environ else 0
    prior = declared_prior if soft else 0
    record = {'policy': COMPLETION_POLICY if soft else 'strict', 'hard_call_limit_enforced': not soft,
              'warning_threshold': threshold, 'prior_physical_calls': prior,
              'observed_local_calls': count, 'observed_total_calls': prior+count,
              'at_or_above_warning': prior+count >= threshold,
              'phase': phase, 'source': source, 'unknown_usage_is_not_zero': True}
    if soft:
        _persist_observation(Path(run_dir), record)
    return record


def call_budget_limit_reached(run_dir: Path, call_limit: int, *, phase=None, source=None) -> bool:
    observation = call_budget_observation(run_dir, call_limit, phase=phase, source=source)
    return observation['hard_call_limit_enforced'] and observation['at_or_above_warning']


def remaining_model_calls(run_dir: Path, call_limit: int, *, phase=None, source=None) -> int | None:
    observation = call_budget_observation(run_dir, call_limit, phase=phase, source=source)
    if not observation['hard_call_limit_enforced']:
        return None
    return call_limit-observation['observed_local_calls']
