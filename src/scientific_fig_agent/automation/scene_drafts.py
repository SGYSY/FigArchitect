"""Durable pre-render SceneSpec repair. Drafts never imply delivery/acceptance.

No model or image calls. Every commit goes through the caller's full original
slot and scene validators; small edits preserve unmentioned elements.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from scientific_fig_agent.automation.contract_drafts import canonical, digest, _write, _sensitive


class SceneDraftStore:
    def __init__(self, run_dir, contract):
        self.root = Path(run_dir) / 'scene_drafts'
        self.contract = deepcopy(contract)
        self.context_hash = digest(contract)

    def _head(self):
        path = self.root / 'head.json'
        if not path.exists():
            return {}
        record = json.loads(path.read_text())
        if record.get('context_hash') != self.context_hash:
            raise ValueError('Scene draft belongs to a different accepted contract')
        if record.get('status') == 'retired':
            if (record.get('scene') is not None or record.get('draft_sha256') is not None
                    or record.get('retirement_sha256') != digest({key: value for key, value in record.items()
                                                               if key != 'retirement_sha256'})):
                raise ValueError('Scene draft retirement record hash mismatch')
            return record
        if digest(record.get('scene')) != record.get('draft_sha256'):
            raise ValueError('Scene draft hash mismatch')
        return record

    def retire(self, contract, *, scene, revision, reason):
        """End pre-render authoring after a validated live-scene transaction.

        This store still names the *previous* accepted contract. Validate and
        preserve that head before publishing a tombstone for the new context.
        No old draft is rebound or marked valid/reviewed under the new contract;
        the caller's live scene/render/review lifecycle remains authoritative.
        Call only after all mutation validators and rollback decisions succeed.
        """
        head = self._head()
        if not head:
            return {'retired': False, 'reason': 'no_scene_draft'}
        if not isinstance(scene, dict) or type(revision) is not int or revision < 1:
            raise ValueError('Scene draft retirement requires a committed scene revision')
        if reason not in {'successful_scene_repair', 'candidate_restore'}:
            raise ValueError('Unsupported scene draft retirement reason')
        archive = self.root / 'history' / f'{digest(head)}.json'
        _write(archive, head, immutable=True)
        record = {'context_hash': digest(contract), 'draft_sha256': None, 'scene': None,
                  'status': 'retired', 'validation': {},
                  'retirement': {'schema': 'scifig-scene-draft-retirement/v1',
                      'reason': reason, 'previous_context_hash': self.context_hash,
                      'previous_draft_sha256': head.get('draft_sha256'),
                      'archived_head': str(archive), 'scene_revision': revision,
                      'committed_scene_sha256': digest(scene),
                      'delivery_eligible': False, 'quality_review_granted': False}}
        record['retirement_sha256'] = digest(record)
        # Atomic publication makes a subsequent memory-write interruption safe:
        # readers see a complete old-context head or a complete new tombstone.
        _write(self.root / 'head.json', record)
        checkpoint = SceneDraftStore(self.root.parent, contract).native_checkpoint()
        _write(self.root / 'native_checkpoint.json', checkpoint)
        return {'retired': True, **record['retirement']}

    def summary(self):
        head = self._head()
        if not head:
            return {'draft_sha256': None}
        if head.get('status') == 'retired':
            return {'draft_sha256': None, 'status': 'retired',
                    'retirement': deepcopy(head['retirement']),
                    'native_checkpoint': self.native_checkpoint(),
                    'next_step': 'Use the current committed scene and its revision-bound render/critic. '
                        'The archived pre-render draft is no longer editable or delivery evidence.'}
        return {**{key: head[key] for key in ('draft_sha256', 'status', 'validation')},
                'native_checkpoint': self.native_checkpoint(),
                'repair_capabilities': {'element_fields': True, 'metadata_updates': ['regions', 'components'],
                    'discover_ids': 'inspect_scene_draft section=elements|components|regions, cursor=0'},
                'next_step': 'Inspect the named validation failure and discover IDs/metadata by section; '
                    'patch element fields and explicit regions/components metadata together. All validators still apply.'}

    def native_checkpoint(self):
        """Saved independent authoring work, never a committed/final scene."""
        head = self._head()
        native_types = {'text', 'rect', 'circle', 'ellipse', 'line', 'path', 'polygon', 'polyline',
                        'arrow', 'tokenRow', 'table', 'graph', 'chart'}
        scene = head.get('scene') or {}
        def records(document, key):
            value = document.get(key)
            return value if isinstance(value, list) else []
        elements = records(scene, 'elements')
        def content(row):
            if row.get('type') == 'text':
                return isinstance(row.get('text'), str) and bool(row['text'].strip())
            if row.get('type') == 'path':
                return bool(row.get('d'))
            if row.get('type') in {'polygon', 'polyline'}:
                return isinstance(row.get('points'), list) and len(row['points']) >= 2
            if row.get('type') in {'table', 'graph', 'chart'}:
                return any(row.get(key) for key in ('rows', 'cells', 'nodes', 'data', 'series'))
            return (any(type(row.get(key)) in (int, float) and row[key] > 0 for key in ('w', 'width', 'r', 'count'))
                    or all(type(row.get(key)) in (int, float) for key in ('x1', 'y1', 'x2', 'y2')))
        ids = [row['id'] for row in elements if isinstance(row, dict) and isinstance(row.get('id'), str)
               and row['id'] and row.get('type') in native_types and content(row)]
        slots = [row for row in records(self.contract, 'visual_slots') if isinstance(row, dict)]
        native_required = (any(row.get('strategy') in {'native_vector', 'chart_code'} for row in slots)
            or bool(self.contract.get('semantic_relations'))
            or any(row.get('render_strategy') in {'native', 'native_vector', 'chart_code'}
                   or row.get('type') in {'text', 'title', 'label', 'formula', 'connector', 'chart', 'table'}
                   for row in records(self.contract, 'components') if isinstance(row, dict)))
        placements = []
        if not native_required:
            regions = {row['id'] for row in records(scene, 'regions')
                       if isinstance(row, dict) and isinstance(row.get('id'), str) and row['id']}
            components = {row['id']: row for row in records(scene, 'components')
                          if isinstance(row, dict) and isinstance(row.get('id'), str) and row['id']}
            required = {row['id']: row for row in slots
                        if isinstance(row.get('id'), str) and row['id'] and row.get('strategy') in {'image2_icon', 'source_crop'}}
            canvas = scene.get('canvas') or {}
            if not isinstance(canvas, dict):
                canvas = {}
            for row in elements:
                if not isinstance(row, dict) or row.get('type') != 'image' or not isinstance(row.get('id'), str) or not row['id']:
                    continue
                slot = required.get(row['visual_slot_id']) if isinstance(row.get('visual_slot_id'), str) else None
                component = components.get(row['component_id']) if isinstance(row.get('component_id'), str) else None
                if (not slot or not component or row.get('region_id') not in regions
                        or row.get('region_id') != slot.get('region_id')
                        or row.get('component_id') != slot.get('component_id')
                        or component.get('region_id') != slot.get('region_id')
                        or not row.get('asset_id') or not row.get('src')):
                    continue
                try:
                    values = (row.get('x'), row.get('y'), row.get('w'), row.get('h'), canvas.get('width'), canvas.get('height'))
                    if any(type(value) not in (int, float) for value in values):
                        continue
                    x, y, w, h, cw, ch = [float(value) for value in values]
                except (TypeError, ValueError):
                    continue
                if (all(math.isfinite(value) for value in (x, y, w, h, cw, ch)) and w > 0 and h > 0
                        and x >= 0 and y >= 0 and x + w <= cw and y + h <= ch):
                    placements.append(row['visual_slot_id'])
        ready = bool(ids) or (not native_required and bool(placements))
        return {'ready': ready, 'draft_only': True, 'delivery_eligible': False,
                'validation_state': head.get('status'),
                'native_work_required': native_required,
                'checkpoint_kind': 'native_work' if ids else 'placement_only' if ready else 'unavailable',
                'context_hash': self.context_hash, 'draft_sha256': head.get('draft_sha256'),
                'native_element_count': len(ids), 'native_element_ids': ids[:128],
                'placement_slot_ids': placements,
                'unresolved_required_asset_slots': ([] if head.get('status') in {'committed', 'retired'} else
                    [row['id'] for row in slots if row.get('id') and row.get('strategy') in {'image2_icon', 'source_crop'}]),
                'scene_draft_path': str(self.root / 'head.json')}

    def inspect(self, base_draft_sha256=None, element_ids=None, *, section="elements", cursor=0):
        head = self._head()
        if not head or head.get('status') == 'retired':
            return {'ok': False, 'error': 'No scene draft exists'}
        if base_draft_sha256 and base_draft_sha256 != head['draft_sha256']:
            return {'ok': False, 'error': 'stale_scene_draft', **self.summary()}
        scene = head['scene']
        if not isinstance(section, str) or section not in {'elements', 'components', 'regions'} or type(cursor) is not int or cursor < 0:
            return {'ok': False, 'error': 'Use section elements/components/regions and a nonnegative integer cursor'}
        records = scene.get(section, [])
        if not isinstance(records, list) or any(not isinstance(x, dict) for x in records):
            return {'ok': False, 'error': 'Draft section must be an array of objects', **self.summary()}
        if cursor > len(records):
            return {'ok': False, 'error': 'Inspection cursor is beyond this section', **self.summary()}
        page = records[cursor:cursor + 32]
        if section == 'elements':
            page = [{k: x[k] for k in ('id', 'type', 'component_id', 'region_id') if k in x} for x in page]
        # The index remains bounded even with unusually large authored metadata.
        while len(page) > 1 and len(canonical(page)) > 12000:
            page.pop()
        if page and len(canonical(page)) > 12000:
            return {'ok': False, 'error': 'One metadata record exceeds inspection budget; write_scene replacement is required', **self.summary()}
        next_cursor = cursor + len(page) if cursor + len(page) < len(records) else None
        ids = element_ids or []
        if not isinstance(ids, list) or len(ids) > 12 or any(not isinstance(x, str) for x in ids):
            return {'ok': False, 'error': 'Use at most 12 element IDs'}
        selected = [x for x in scene.get('elements', []) if isinstance(x, dict) and x.get('id') in ids]
        if len(canonical(selected)) > 12000:
            return {'ok': False, 'error': 'Selected elements exceed inspection budget; request fewer IDs', **self.summary()}
        return {'ok': True, **self.summary(), 'selected_elements': selected,
                'element_count': len(scene.get('elements', [])),
                'index': {'section': section, 'cursor': cursor, 'entries': deepcopy(page),
                          'next_cursor': next_cursor, 'total': len(records)},
                'next_step': 'Use exact indexed IDs. Patch element fields and, when validation names region/component '
                    'metadata, explicit metadata_updates in the same transaction; unmentioned elements are preserved.'}

    def submit(self, scene, validate):
        if not isinstance(scene, dict) or _sensitive(scene) or len(canonical(scene)) > 1000000:
            return {'ok': False, 'error': 'Scene draft must be a bounded object without credentials'}
        candidate = deepcopy(scene)
        sha = digest(candidate)
        # Persist before validation so a renderer/controller interruption does
        # not erase the model's completed authoring work.
        record = {'context_hash': self.context_hash, 'draft_sha256': sha, 'scene': candidate,
                  'status': 'pending_validation', 'validation': {}}
        _write(self.root / 'objects' / f'{sha}.json', record, immutable=True)
        _write(self.root / 'head.json', record)
        checkpoint = self.native_checkpoint()
        _write(self.root / 'native_checkpoint.json', checkpoint)
        result = validate(candidate)
        record.update(status=('committed' if result.get('ok') is True else
                              'incomplete' if result.get('error_code') == 'scene_assets_incomplete' else 'rejected'),
                      validation=deepcopy(result))
        _write(self.root / 'head.json', record)
        _write(self.root / 'native_checkpoint.json', self.native_checkpoint())
        return {**result, 'draft_sha256': sha, 'draft_status': record['status'],
                'next_step': 'Continue to render.' if result.get('ok') is True else
                'Use inspect_scene_draft to discover IDs and metadata. patch_scene_draft supports element fields '
                'and explicit regions/components metadata_updates, with all validators. Errors requiring other '
                'top-level changes need a complete write_scene replacement.'}

    def revalidate(self, validate):
        """Retry only mechanical full validation of an unchanged saved draft."""
        head = self._head()
        if not head or head.get('status') == 'retired':
            return {'ok': False, 'error': 'No scene draft exists'}
        return self.submit(head['scene'], validate)

    def patch(self, base_draft_sha256, edits, validate, *, metadata_updates=None):
        head = self._head()
        if not head or head.get('status') == 'retired' or head['draft_sha256'] != base_draft_sha256:
            return {'ok': False, 'error': 'stale_scene_draft', **self.summary()}
        metadata_updates = {} if metadata_updates is None else metadata_updates
        if not isinstance(metadata_updates, dict) or not set(metadata_updates) <= {'regions', 'components'}:
            return {'ok': False, 'error': 'metadata_updates permits only explicit regions/components arrays'}
        try:
            metadata_size = len(canonical(metadata_updates))
        except (TypeError, ValueError):
            return {'ok': False, 'error': 'Metadata updates must be finite JSON data'}
        if _sensitive(metadata_updates) or metadata_size > 64000:
            return {'ok': False, 'error': 'Metadata update exceeds budget or contains credentials'}
        allowed = {
            'regions': {'id', 'label', 'role', 'bbox', 'level'},
            'components': {'id', 'region_id', 'parent_component_id', 'type', 'bbox', 'importance', 'render_strategy'},
        }
        for section, records in metadata_updates.items():
            if not isinstance(records, list) or not 1 <= len(records) <= 256:
                return {'ok': False, 'error': 'Each metadata update requires 1-256 explicit records'}
            ids = []
            for record in records:
                if not isinstance(record, dict) or not set(record) <= allowed[section] or not isinstance(record.get('id'), str) or not record['id']:
                    return {'ok': False, 'error': 'Metadata record contains unsupported fields or lacks an ID'}
                if 'bbox' in record:
                    box = record['bbox']
                    if (not isinstance(box, list) or len(box) != 4 or
                            not all(type(x) in (int, float) and math.isfinite(x) for x in box) or
                            box[2] <= 0 or box[3] <= 0):
                        return {'ok': False, 'error': 'Metadata bbox requires finite [x,y,positive width,positive height]'}
                ids.append(record['id'])
            if len(set(ids)) != len(ids):
                return {'ok': False, 'error': 'Metadata IDs must remain unique'}
        edits = [] if edits is None else edits
        if (not isinstance(edits, list) or not 0 <= len(edits) <= 32 or not (edits or metadata_updates)
                or _sensitive(edits) or len(canonical(edits)) > 64000):
            return {'ok': False, 'error': 'Use up to 32 element edits and/or explicit bounded regions/components metadata_updates without credentials'}
        scene = deepcopy(head['scene'])
        elements = scene.get('elements')
        if not isinstance(elements, list) or any(not isinstance(x, dict) for x in elements):
            return {'ok': False, 'error': 'Draft needs an elements array; replace the draft with write_scene'}
        for edit in edits:
            if not isinstance(edit, dict) or set(edit) != {'id', 'fields'} or not isinstance(edit['fields'], dict):
                return {'ok': False, 'error': 'Each edit requires id and fields object'}
            matches = [x for x in elements if x.get('id') == edit['id']]
            if len(matches) != 1 or 'id' in edit['fields']:
                return {'ok': False, 'error': 'Edit requires one existing unique element ID; renaming is not allowed'}
            matches[0].update(deepcopy(edit['fields']))
        for section, records in metadata_updates.items():
            scene[section] = deepcopy(records)
        return self.submit(scene, validate)
