"""Durable, bounded delivery of repair evidence; no change to quality gates."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def authorize_repair_id_replan(run_dir, authorization):
    """Retire an old ID-rejection stop once, only in an authorized new copy.

    This is an explicit new recovery experiment, never an ordinary run/export
    recovery or an acceptance override. The original run remains immutable;
    its failures move to history and the new controller must read/replan and
    earn any remaining successful repair/review under the existing budget.
    """
    from scientific_fig_agent.automation.sol_figure_agent_v10 import local_repair_resume_evidence

    target = Path(run_dir).resolve()
    if (not isinstance(authorization, dict) or
            authorization.get('schema') != 'scifig-authorized-repair-id-replan/v1' or
            authorization.get('authorization') != 'user_requested_harness_recovery' or
            Path(str(authorization.get('target_run_dir', ''))).resolve() != target):
        raise ValueError('Explicit new-run repair recovery authorization required')
    source = Path(str(authorization.get('source_run_dir', ''))).resolve()
    if source == target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError('Repair recovery must use a separate copied run')
    receipt_path = target / 'authorized_repair_id_replan.json'
    if receipt_path.exists():
        raise ValueError('Authorized repair-ID replan has already been consumed')
    required = {'repair_progress.json', 'repair_execution_stop.json', 'agent_state.json',
                'scene.json', 'figure_contract.json'}
    hashes = authorization.get('source_evidence_sha256')
    if not isinstance(hashes, dict) or not required <= set(hashes):
        raise ValueError('Original repair evidence hashes required')
    for name in required:
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError('Original repair evidence changed: ' + name)
    if any((target / name).read_bytes() != (source / name).read_bytes()
           for name in ('repair_progress.json', 'repair_execution_stop.json', 'scene.json', 'figure_contract.json')):
        raise ValueError('Copied repair scene, contract and rejection evidence must match the original')
    evidence = local_repair_resume_evidence(target)
    if evidence is None or evidence['critic_binding'] != 'current_reviewed_candidate':
        raise ValueError('Current scene and scientific critic/dependencies must bind before replanning')
    state_raw = json.loads((target / 'agent_state.json').read_text())
    source_state = json.loads((source / 'agent_state.json').read_text())
    for name in ('scene', 'contract', 'revision', 'diagnostics_revision', 'critic_reports'):
        if state_raw.get(name) != source_state.get(name):
            raise ValueError('Copied scientific state changed before replan: ' + name)
    state = SimpleNamespace(**{**state_raw, 'scene': json.loads((target / 'scene.json').read_text())})
    progress = RepairProgress(target, state)
    blocked = progress.data.get('blocked') or {}
    failures = progress.data.get('failures') or []
    stop = json.loads((target / 'repair_execution_stop.json').read_text())
    if (blocked.get('reason') != 'repeated_repair_rejection' or len(failures) != 3 or
            any(row.get('error_code') != 'unknown_element_id' for row in failures) or
            stop.get('blocker') != blocked):
        raise ValueError('Only the original bounded unknown-ID rejection stop is replannable')
    record = {'schema': 'scifig-authorized-repair-id-replan-receipt/v1',
              'status': 'started', 'authorization': authorization,
              'review_binding': evidence, 'retired_blocker': blocked,
              'strict_quality_accepted': False, 'operation_complete': False}
    # Exclusive publication consumes the one permitted recovery even if a
    # later local disk operation fails; a crash never permits a silent reset.
    with receipt_path.open('x') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    history = target / 'recovery_history' / 'repair_id_replan'
    history.mkdir(parents=True, exist_ok=False)
    for name in ('repair_progress.json', 'repair_execution_stop.json'):
        (target / name).replace(history / name)
    progress.data.update(prior_failures=progress.data.get('prior_failures', []) + failures,
                         failures=[], blocked=None, offset=0, read_complete=False,
                         authorized_replan_receipt=receipt_path.name)
    progress.require_state_refresh(state, [row.get('region_id') for row in progress.packet['issues']
                                          if isinstance(row, dict) and row.get('region_id')])
    record.update(status='ready_for_replan', next_action='read_repair_state',
                  historical_rejection_count=len(failures))
    staged = receipt_path.with_suffix('.tmp')
    staged.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    staged.replace(receipt_path)
    return record


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _content(value):
    if isinstance(value, dict):
        return {key: _content(item) for key, item in value.items()
                if key not in {'timestamp', 'created_at', 'updated_at',
                               'generated_at', 'modified_at', 'mtime'}}
    if isinstance(value, list):
        return [_content(item) for item in value]
    return value


class RepairProgress:
    def __init__(self, run_dir, state):
        self.path = Path(run_dir) / 'repair_progress.json'
        report = state.critic_reports[-1] if state.critic_reports else {}
        issues = report.get('failing_regions', [])
        regions = {i.get('region_id') for i in issues}
        # Include whole implicated regions: a contract repair may replace the
        # region's assembly and needs all sibling IDs, not just the faulty atom.
        def relevant(doc):
            if not regions:
                return doc or {}
            return {k: ([v for v in values if v.get('region_id') in regions or
                        (k == 'regions' and v.get('id') in regions)]
                        if k in {'regions', 'components', 'elements', 'visual_slots'} and isinstance(values, list)
                        else values) for k, values in (doc or {}).items()}
        self.packet = {'issues': issues, 'diagnostics': state.diagnostics,
                       'scene': relevant(state.scene), 'contract': relevant(state.contract)}
        self.raw = canonical(self.packet)
        self.revision = getattr(state, 'revision', None)
        identity = canonical(_content({'scene': state.scene, 'contract': state.contract, 'report': report,
                              'diagnostics': state.diagnostics, 'revision': self.revision}))
        self.key = hashlib.sha256(identity.encode()).hexdigest()
        old = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.data = old if old.get('identity') == self.key else {
            'schema': 'repair-progress/v1', 'identity': self.key, 'offset': 0,
            'read_complete': False, 'failures': [], 'blocked': None,
            'previous_identity': old.get('identity'),
            'prior_failures': old.get('prior_failures', []) + old.get('failures', [])}

    def require_state_refresh(self, state, target_region_ids):
        """Make an ID rejection a read/replan transition, never another guess.

        This has its own cursor: refreshing exact IDs cannot reset the initial
        context cursor, rejection history, or the unchanged-state three-reject
        limit. The complete target region is provided, including sibling atoms.
        """
        if self.data['blocked']:
            return None
        requested = {str(value) for value in (target_region_ids or [])}
        implicated = {str(row.get('region_id')) for row in self.packet['issues']
                      if isinstance(row, dict) and row.get('region_id')}
        targets = requested | implicated
        def relevant(document):
            if not targets:
                return document or {}
            return {key: ([row for row in value if isinstance(row, dict) and
                          (str(row.get('region_id')) in targets or
                           (key == 'regions' and str(row.get('id')) in targets))]
                          if key in {'regions', 'components', 'elements', 'visual_slots'}
                          and isinstance(value, list) else value)
                    for key, value in (document or {}).items()}
        scene, contract = relevant(state.scene), relevant(state.contract)
        packet = {'schema': 'scifig-repair-state-refresh/v1',
                  'state_identity': self.key, 'revision': self.revision,
                  'target_region_ids': sorted(targets),
                  'valid_element_ids': [row['id'] for row in scene.get('elements', [])
                                        if isinstance(row, dict) and isinstance(row.get('id'), str)],
                  'scene': scene, 'contract': contract,
                  'issues': self.packet['issues'], 'diagnostics': state.diagnostics,
                  'operation_rules': {
                      'replace_remove': 'Use an exact existing ID from this current state; never guess or alias IDs.',
                      'add': 'Use add only for a genuinely new element required by the reviewed scientific task.',
                      'next_action': 'Replan a concrete targeted patch from the exact current atoms; do not probe IDs.'}}
        generation = int((self.data.get('state_refresh') or {}).get('generation', 0)) + 1
        self.data['state_refresh'] = {'required': True, 'offset': 0, 'read_complete': False,
                                      'generation': generation, 'packet': packet}
        self.save()
        return {'required': True, 'revision': self.revision, 'state_identity': self.key,
                'generation': generation, 'next_action': 'read_repair_state'}

    def state_refresh_required(self):
        refresh = self.data.get('state_refresh') or {}
        return bool(refresh.get('required') and not refresh.get('read_complete'))

    def read_state(self):
        refresh = self.data.get('state_refresh') or {}
        if not self.state_refresh_required():
            return {'ok': False, 'error_code': 'repair_state_already_delivered',
                    'error': 'No rejected-ID state refresh is pending; replan the targeted mutation.'}
        if (refresh['packet'].get('state_identity') != self.key or
                refresh['packet'].get('revision') != self.revision):
            raise ValueError('Repair state refresh does not bind the current scene and revision')
        raw = canonical(refresh['packet'])
        start = refresh['offset']
        end = min(len(raw), start + 11000)
        result = {'ok': True, 'identity': self.key, 'revision': self.revision,
                  'generation': refresh['generation'], 'encoding': 'json_fragment',
                  'offset': start, 'total_characters': len(raw)}
        while True:
            result.update(text=raw[start:end], end=end, complete=end == len(raw),
                          next_action='replan_targeted_patch' if end == len(raw) else 'read_repair_state')
            if len(json.dumps(result, ensure_ascii=False)) <= 13000:
                break
            end = start + max(1, int((end-start)*0.9))
        refresh.update(offset=end, read_complete=end == len(raw))
        if refresh['read_complete']:
            # The refresh is a superset of this exact identity's initial
            # issue/diagnostic/region packet. Do not ask the model to repay
            # another context-read turn after already receiving all of it.
            # Preserve the initial cursor and every rejection unchanged.
            self.data.update(read_complete=True,
                             initial_context_delivered_via='read_repair_state')
        self.save()
        return result

    def save(self):
        p = self.path.with_suffix('.tmp')
        p.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + '\n')
        p.replace(self.path)

    def read(self):
        start = self.data['offset']
        if self.data['read_complete']:
            return {'ok': False, 'error': 'Repair context already delivered; mutate or report_repair_blocked.'}
        end = min(len(self.raw), start + 11000)
        result = {'ok': True, 'identity': self.key, 'encoding': 'json_fragment',
                  'offset': start, 'total_characters': len(self.raw)}
        # Account for JSON escaping, not just raw text length. Keep the entire
        # tool response below the existing 14000-character compactor threshold.
        while True:
            result.update(text=self.raw[start:end], end=end, complete=end == len(self.raw),
                          next_action='repair_or_report_blocked' if end == len(self.raw) else 'read_repair_context')
            if len(json.dumps(result, ensure_ascii=False)) <= 13000:
                break
            end = start + max(1, int((end-start)*0.9))
        self.data.update(offset=end, read_complete=end == len(self.raw))
        self.save()
        return result

    def fail(self, tool, result):
        code = result.get('error_code') or result.get('error') or 'repair_rejected'
        element_ids = sorted({str(value) for value in
                              ([result['element_id']] if 'element_id' in result else result.get('element_ids', []))})
        reason = {'tool': tool, 'reason': code, 'state_identity': self.key, 'revision': self.revision}
        signature = hashlib.sha256(canonical({**reason, 'element_ids': element_ids}).encode()).hexdigest()
        reason_signature = hashlib.sha256(canonical(reason).encode()).hexdigest()
        evidence = {'tool': tool, 'error': result.get('error'), 'errors': result.get('errors'),
                    'visual_slot_binding_errors': result.get('visual_slot_binding_errors'),
                    'error_code': code, 'element_ids': element_ids, 'revision': self.revision,
                    'state_identity': self.key, 'signature': signature, 'reason_signature': reason_signature}
        self.data['failures'].append(evidence)
        repeated = sum(item.get('signature') == signature for item in self.data['failures'])
        # Different nonexistent IDs must not turn an unchanged scene into an
        # unlimited guessing loop either. Successful state changes reset this
        # packet, while minor payload changes do not reset either bound.
        same_reason = sum(item.get('reason_signature') == reason_signature for item in self.data['failures'])
        if repeated >= 3 or same_reason >= 3:
            self.data['blocked'] = {'reason': 'repeated_repair_rejection', 'evidence': evidence}
        self.save()
        return {'signature': signature, 'repeated_failures': repeated,
                'same_reason_failures': same_reason, 'blocked': self.data['blocked']}

    def block(self, reason, detail):
        self.data['blocked'] = {'reason': reason, 'detail': detail, 'source': 'controller_report',
                                'unresolved_issues': self.packet['issues']}
        self.save()
        return {'ok': True, 'repair_blocked': self.data['blocked'], 'quality_accepted': False}
