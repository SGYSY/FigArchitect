"""Exact candidate image dependencies and recoverable local restore transactions.

No model calls or scientific content repair. Embedded legacy bytes are copied,
never re-encoded; current mutable assets cannot attest an older candidate.
"""
from __future__ import annotations
import base64
import hashlib
import json
import os
from pathlib import Path
import uuid
import xml.etree.ElementTree as ET
from urllib.parse import unquote_to_bytes
from scientific_fig_agent.assembly.svg_rasterizer import rasterization_matches

SCHEMA = 'scifig-candidate-artifacts/v1'
FILES = ('scene.json', 'figure_contract.json', 'final.svg', 'final.png', 'final.raster.json')


class CandidateArtifactError(ValueError):
    pass


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def _local(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value:
        raise CandidateArtifactError('Empty candidate dependency path')
    root = root.resolve()
    raw = Path(value)
    unresolved = root / raw if not raw.is_absolute() else raw
    for part in (unresolved, *unresolved.parents):
        if part == root: break
        if part.is_symlink():
            raise CandidateArtifactError('Symlink candidate dependency is not permitted: ' + value)
    path = unresolved.resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise CandidateArtifactError('Candidate dependency escapes its run/directory: ' + value)
    return path


def _put(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with staged.open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _svg_images(svg: bytes) -> dict[str, bytes]:
    try:
        tree = ET.fromstring(svg)
    except ET.ParseError as exc:
        raise CandidateArtifactError('Candidate SVG cannot be parsed') from exc
    images = {}
    for element in tree.iter():
        if element.tag.rsplit('}', 1)[-1] != 'image':
            continue
        key = element.get('id')
        if not key or key in images:
            raise CandidateArtifactError('Candidate SVG image IDs must be unique')
        href = element.get('href') or element.get('{http://www.w3.org/1999/xlink}href') or ''
        if not href.startswith('data:image/') or ',' not in href:
            raise CandidateArtifactError('Candidate SVG image must contain exact embedded image bytes')
        header, body = href.split(',', 1)
        try:
            raw = base64.b64decode(body, validate=True) if header.endswith(';base64') else unquote_to_bytes(body)
        except (ValueError, TypeError) as exc:
            raise CandidateArtifactError('Invalid embedded image payload') from exc
        if not raw:
            raise CandidateArtifactError('Empty embedded image payload')
        images[key] = raw
    return images


def _asset_rows(run: Path, scene: dict, svg: bytes, *, require_current: bool) -> tuple[list[dict], dict[str, bytes]]:
    embedded = _svg_images(svg)
    rows, blobs, ids = {}, {}, set()
    for element in scene.get('elements', []):
        if not isinstance(element, dict) or element.get('type') != 'image':
            continue
        key, src = element.get('id'), element.get('src')
        if not key or key in ids or key not in embedded:
            raise CandidateArtifactError('Scene and SVG image IDs are not a unique exact mapping')
        ids.add(key)
        if isinstance(src, str) and src.startswith('data:'):
            raise CandidateArtifactError('Inline scene image is not a supported file dependency for native PPT export')
        physical = _local(run, src)
        relative = physical.relative_to(run.resolve()).as_posix()
        if relative in FILES or relative.startswith(('candidates/', '.candidate_restore_transactions/')):
            raise CandidateArtifactError('Image dependency overlaps candidate/runtime records')
        raw = embedded[key]
        if require_current and (not physical.is_file() or physical.read_bytes() != raw):
            raise CandidateArtifactError('Rendered asset differs from current file: ' + relative)
        value = {'scene_src': src, 'run_relative_path': relative, 'sha256': digest(raw), 'bytes': len(raw),
                 'snapshot_path': 'asset_dependencies/' + digest(raw) + '.bin', 'element_ids': [key]}
        if relative in rows:
            if rows[relative]['sha256'] != value['sha256'] or rows[relative]['scene_src'] != src:
                raise CandidateArtifactError('Conflicting asset aliases/payloads: ' + relative)
            rows[relative]['element_ids'].append(key)
        else:
            rows[relative] = value
        blobs[value['snapshot_path']] = raw
    if ids != set(embedded):
        raise CandidateArtifactError('SVG contains an unbound image dependency')
    return [rows[key] for key in sorted(rows)], blobs


def snapshot_candidate_assets(run: Path, candidate: Path, *, legacy_critic: dict | None = None) -> dict:
    """Snapshot actual embedded bytes; legacy reconstruction requires original critic hashes."""
    run, candidate = run.resolve(), _local(run, str(candidate))
    raw_files = {name: _local(candidate, name).read_bytes() for name in FILES}
    if not rasterization_matches(candidate/'final.svg', candidate/'final.png'):
        raise CandidateArtifactError('Candidate raster sidecar does not bind its SVG/PNG')
    if legacy_critic is not None and (legacy_critic.get('svg_sha256') != digest(raw_files['final.svg'])
            or legacy_critic.get('png_sha256') != digest(raw_files['final.png'])):
        raise CandidateArtifactError('Legacy candidate lacks original critic binding to both SVG and PNG')
    scene = json.loads(raw_files['scene.json'])
    assets, blobs = _asset_rows(run, scene, raw_files['final.svg'], require_current=legacy_critic is None)
    manifest = {'schema': SCHEMA, 'revision': int(candidate.name.rsplit('_', 1)[-1]),
        'origin': 'exact_legacy_embedded_svg_reconstruction' if legacy_critic is not None else 'render_time_snapshot',
        'files': {name: {'sha256': digest(raw), 'bytes': len(raw)} for name, raw in raw_files.items()}, 'assets': assets}
    path = _local(candidate, 'candidate_artifacts.json')
    if path.is_file():
        existing = json.loads(path.read_bytes())
        if existing == manifest:
            return validate_candidate_assets(run, candidate)
        if (candidate/'source_critic.json').is_file() or (candidate/'visual_critic.json').is_file():
            raise CandidateArtifactError('Reviewed candidate dependency manifest is immutable')
    for name, raw in blobs.items():
        target = _local(candidate, name)
        if target.exists() and target.read_bytes() != raw:
            raise CandidateArtifactError('Immutable asset blob changed')
        if not target.exists():
            _put(target, raw)
    _put(path, json_bytes(manifest))
    return manifest


def validate_candidate_assets(run: Path, candidate: Path, *, critic: dict | None = None, allow_legacy: bool = False) -> dict:
    run, candidate = run.resolve(), _local(run, str(candidate))
    path = _local(candidate, 'candidate_artifacts.json')
    if not path.is_file():
        if not allow_legacy or not isinstance(critic, dict):
            raise CandidateArtifactError('Candidate dependency manifest missing')
        snapshot_candidate_assets(run, candidate, legacy_critic=critic)
    manifest = json.loads(path.read_bytes())
    if not isinstance(manifest, dict) or not isinstance(manifest.get('files'), dict):
        raise CandidateArtifactError('Candidate manifest must contain an object file inventory')
    if manifest.get('schema') != SCHEMA or manifest.get('revision') != int(candidate.name.rsplit('_', 1)[-1]):
        raise CandidateArtifactError('Candidate manifest identity mismatch')
    if set(manifest.get('files', {})) != set(FILES):
        raise CandidateArtifactError('Candidate native-file inventory incomplete')
    for name, expected in manifest['files'].items():
        if not isinstance(expected, dict):
            raise CandidateArtifactError('Candidate native file binding must be an object')
        raw = _local(candidate, name).read_bytes()
        if digest(raw) != expected.get('sha256') or len(raw) != expected.get('bytes'):
            raise CandidateArtifactError('Candidate native file changed: ' + name)
    if not rasterization_matches(candidate/'final.svg', candidate/'final.png'):
        raise CandidateArtifactError('Candidate raster sidecar does not bind its SVG/PNG')
    rows, _ = _asset_rows(run, json.loads((candidate / 'scene.json').read_bytes()),
                          (candidate / 'final.svg').read_bytes(), require_current=False)
    if rows != manifest.get('assets'):
        raise CandidateArtifactError('Candidate dependency inventory differs from actual scene/SVG')
    for row in rows:
        raw = _local(candidate, row['snapshot_path']).read_bytes()
        if digest(raw) != row['sha256'] or len(raw) != row['bytes']:
            raise CandidateArtifactError('Candidate immutable asset changed: ' + row['scene_src'])
    if critic is not None:
        if (critic.get('svg_sha256') != manifest['files']['final.svg']['sha256']
                or critic.get('png_sha256') != manifest['files']['final.png']['sha256']):
            raise CandidateArtifactError('Candidate critic pixels differ from saved render')
        bound = critic.get('restored_candidate_artifacts_sha256') if critic.get('restored_from_revision') is not None else critic.get('candidate_artifacts_sha256')
        if bound is not None and bound != digest(path.read_bytes()):
            raise CandidateArtifactError('Candidate critic dependency manifest mismatch')
        if critic.get('diagnostics_sha256') is not None and critic['diagnostics_sha256'] != digest(_local(candidate,'diagnostics.json').read_bytes()):
            raise CandidateArtifactError('Candidate critic diagnostics mismatch')
    return manifest


def candidate_restore_payload(run: Path, candidate: Path, *, critic: dict) -> tuple[dict[Path, bytes], dict]:
    manifest = validate_candidate_assets(run, candidate, critic=critic, allow_legacy=True)
    payload = {_local(run, row['run_relative_path']): _local(candidate, row['snapshot_path']).read_bytes() for row in manifest['assets']}
    for name in (*FILES, 'diagnostics.json'):
        target = _local(run, name)
        if target in payload:
            raise CandidateArtifactError('Restore destinations overlap')
        payload[target] = _local(candidate, name).read_bytes()
    return payload, manifest


def _read_journal_blobs(run: Path, directory: Path, journal: dict, field: str) -> dict[Path, bytes | None]:
    result = {}
    for row in journal['files']:
        target = _local(run, row['path']); binding = row[field]
        if target in result:
            raise CandidateArtifactError('Duplicate transaction destination')
        raw = None
        if binding is not None:
            raw = _local(directory, binding['blob']).read_bytes()
            if digest(raw) != binding['sha256'] or len(raw) != binding['bytes']:
                raise CandidateArtifactError('Restore transaction backup hash mismatch')
        result[target] = raw
    return result


def recover_candidate_transactions(run: Path) -> list[dict]:
    """Before reading agent state, roll back interrupted, uncommitted transactions."""
    run = run.resolve(); recovered = []
    for path in sorted((run/'.candidate_restore_transactions').glob('*/journal.json')):
        path = _local(run, str(path))
        journal = json.loads(path.read_bytes())
        if not isinstance(journal, dict) or journal.get('schema') != 'scifig-candidate-restore-transaction/v1':
            raise CandidateArtifactError('Unknown restore transaction schema')
        if journal.get('status') in {'committed', 'rolled_back'}:
            continue
        if journal.get('status') != 'prepared':
            raise CandidateArtifactError('Unknown restore transaction status')
        before = _read_journal_blobs(run, path.parent, journal, 'before')
        for target, raw in before.items():
            if raw is None: target.unlink(missing_ok=True)
            else: _put(target, raw)
        journal['status'] = 'rolled_back'; journal['recovered_after_interruption'] = True
        _put(path, json_bytes(journal)); recovered.append({'path':str(path),'sha256':digest(path.read_bytes())})
    return recovered


def restore_candidate_assets(run: Path, replacements: dict[Path, bytes]) -> dict:
    """Commit all artifact/asset/state bytes with durable before-images and journal."""
    run = run.resolve(); directory = run/'.candidate_restore_transactions'/uuid.uuid4().hex
    directory.mkdir(parents=True)
    journal = {'schema':'scifig-candidate-restore-transaction/v1','status':'prepared','files':[]}
    seen = set()
    for target, after in replacements.items():
        target = _local(run, str(target))
        if target in seen: raise CandidateArtifactError('Duplicate restore destination')
        seen.add(target)
        row = {'path':target.relative_to(run).as_posix()}
        for field, raw in [('before',target.read_bytes() if target.exists() else None),('after',after)]:
            if raw is None: row[field] = None; continue
            blob = digest(raw)+'.bin'; dest=directory/blob
            if not dest.exists(): _put(dest,raw)
            row[field] = {'blob':blob,'sha256':digest(raw),'bytes':len(raw)}
        journal['files'].append(row)
    path=directory/'journal.json'; _put(path,json_bytes(journal))
    # Validate *all* journal paths and blobs before publishing even one file.
    after = _read_journal_blobs(run,directory,journal,'after')
    try:
        for target,raw in after.items(): _put(target,raw)
        journal['status']='committed'; _put(path,json_bytes(journal))
    except BaseException as exc:
        try:
            recover_candidate_transactions(run)
        except BaseException as rollback:
            raise CandidateArtifactError('Candidate restore failed and rollback requires recovery: '+str(rollback)) from exc
        raise CandidateArtifactError('Candidate restore failed; original bytes restored: '+str(exc)) from exc
    return {'schema':journal['schema'],'status':'committed','journal_path':str(path),'journal_sha256':digest(path.read_bytes()),'files':len(journal['files'])}
