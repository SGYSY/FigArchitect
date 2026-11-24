"""Opt-in controller budget; durable counters never reset on a resume."""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path


class AdaptiveTurnBudget:
    SOFT = 24
    STEP = 4
    HARD = 32
    RESERVE = 6

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {
            'schema': 'adaptive-turn-budget/v1', 'used': 0, 'limit': self.SOFT,
            'observations': [], 'decisions': [], 'seen_milestones': [],
        }

    def save(self):
        temp = self.path.with_suffix('.tmp')
        temp.write_text(json.dumps(self.data, indent=2) + '\n')
        temp.replace(self.path)

    def observe(self, state):
        # Only accepted backend state counts. Reading, rewriting a draft, or
        # changing a file timestamp is not progress. Milestones count once.
        milestones = set()
        if state.contract:
            milestones.add('accepted_contract')
        if state.scene:
            milestones.add('authored_scene')
        for key, path in state.selected_assets.items():
            if Path(path).is_file():
                milestones.add('asset:' + key)
        diagnostics = state.diagnostics or {}
        passed = diagnostics.get('passed', diagnostics.get('ok')) is True
        revision = getattr(state, 'revision', None)
        diagnostics_current = (revision is None or
                               getattr(state, 'diagnostics_revision', None) == revision)
        if passed and diagnostics_current:
            milestones.add('diagnostics_passed')
        new = milestones - set(self.data['seen_milestones'])
        self.data['seen_milestones'] = sorted(set(self.data['seen_milestones']) | milestones)
        verified = []
        # A committed new scene is progress; incrementing a revision counter,
        # touching metadata, or restoring an already-seen drawing is not.
        def content(value):
            if isinstance(value, dict):
                return {key: content(item) for key, item in value.items()
                        if key not in {'timestamp', 'created_at', 'updated_at',
                                       'generated_at', 'modified_at', 'mtime'}}
            if isinstance(value, list):
                return [content(item) for item in value]
            return value

        scene = getattr(state, 'scene', None)
        if scene and isinstance(revision, int) and not isinstance(revision, bool):
            fingerprint = hashlib.sha256(json.dumps(content(scene), sort_keys=True,
                separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
            seen = self.data.setdefault('seen_scene_fingerprints', [])
            previous_revision = self.data.get('highest_scene_revision', 0)
            if fingerprint not in seen:
                seen.append(fingerprint)
                if revision > max(1, previous_revision):
                    verified.append('committed_scene_revision:' + str(revision))
            self.data['highest_scene_revision'] = max(previous_revision, revision)

        # Completed, artifact-bound critics can earn one extension even if a
        # later invalid mutation used the last few turns. Consume this credit
        # once; repeated observations and resumes cannot keep it alive.
        for report in getattr(state, 'critic_reports', []) or []:
            if not isinstance(report, dict):
                continue
            score, reviewed_revision = report.get('score'), report.get('_revision')
            if (not isinstance(score, (int, float)) or isinstance(score, bool)
                    or not math.isfinite(score) or not 0 <= score <= 100
                    or not isinstance(reviewed_revision, int) or isinstance(reviewed_revision, bool)
                    or reviewed_revision < 1
                    or not report.get('svg_sha256') or not report.get('png_sha256')):
                continue
            best = self.data.get('best_completed_critic_score')
            if best is not None and score > best:
                verified.append('completed_critic_improved:' + str(score))
            if best is None or score > best:
                self.data['best_completed_critic_score'] = score
        if verified:
            self.data['verified_progress_generation'] = self.data.get('verified_progress_generation', 0) + 1
        self.data['observations'].append({'turn': self.data['used'], 'new': sorted(new),
                                          'verified': verified})
        self.save()

    def permit(self, remaining_calls: int | None, remaining_seconds: float | None) -> bool:
        used, limit = self.data['used'], self.data['limit']
        if used < min(limit, self.HARD):
            return True
        recent = [x for x in self.data['observations'] if used - self.STEP < x['turn'] <= used]
        verified_pending = self.data.get('verified_progress_generation', 0) > self.data.get('extension_progress_generation', 0)
        recent_progress = any(x['new'] for x in recent)
        progress = recent_progress or verified_pending
        approved = (used < self.HARD and progress and
                    (remaining_calls is None or remaining_calls >= self.STEP + self.RESERVE)
                    and (remaining_seconds is None or remaining_seconds >= 120))
        self.data['decisions'].append({
            'turn': used, 'approved': approved, 'recent_progress': recent_progress,
            'unconsumed_verified_progress': verified_pending,
            'remaining_calls': remaining_calls, 'remaining_seconds': remaining_seconds,
        })
        if approved:
            self.data['limit'] = min(self.HARD, limit + self.STEP)
            self.data['extension_progress_generation'] = self.data.get('verified_progress_generation', 0)
        self.save()
        return approved

    def reserve_turn(self):
        self.data['used'] += 1
        self.save()


def finishing_tools(allowed: dict, phase: str, remaining_calls: int | None) -> dict:
    if remaining_calls is None or remaining_calls > AdaptiveTurnBudget.RESERVE:
        return allowed
    # Local repair may still need a critic-directed replacement asset. During
    # first assembly, stop optional search/generation and spend on authoring.
    blocked = {'search_assets', 'request_capability'}
    if phase == 'assets_and_build':
        blocked |= {'generate_icon', 'resolve_capability'}
    return {key: value for key, value in allowed.items() if key not in blocked}
