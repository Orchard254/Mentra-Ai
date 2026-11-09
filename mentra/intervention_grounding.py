"""Ground abstract Boolean properties in repeated, unlabeled sensor transitions.

CPU-only research interface. This module sees only action IDs, before/after
sensor arrays and unlabeled object readings. It never imports the teacher,
latent attributes, outcome formulas or task-specific source/target names.

Identifiability assumption: each stable action ID reliably sets exactly one
latent binary factor from OFF to ON; there are three independently noisy,
unknown-polarity channels per factor. This is NOT unsupervised discovery of
arbitrary semantics; actions provide causal alignment across new sensors.
"""
from __future__ import annotations
from hashlib import sha256
import json


class InterventionGrounder:
    FORMAT = 'MENTRA_ACTION_GROUNDED_LATENTS_V1'

    def __init__(self, *, actions=8, sensors=26, channels_per_action=3,
                 minimum_pairs=28, threshold=0.55):
        if (type(actions) is not int or actions != 8 or type(sensors) is not int or
                sensors != 26 or channels_per_action != 3 or minimum_pairs != 28 or
                threshold != 0.55):
            raise ValueError('EXPLORATORY_INTERVENTION_CONTRACT_LOCKED')
        self.actions = actions
        self.sensors = sensors
        self.channels_per_action = channels_per_action
        self.minimum_pairs = minimum_pairs
        self.threshold = threshold
        self.counts = [0] * actions
        self.deltas = [[0] * sensors for _ in range(actions)]
        self._anchors = None

    def _reading(self, bits):
        if not isinstance(bits, tuple) or len(bits) != self.sensors or any(type(b) is not bool for b in bits):
            raise ValueError('INVALID_SENSOR_FRAME')

    def observe_transition(self, action: int, before: tuple[bool, ...], after: tuple[bool, ...]):
        if self._anchors is not None:
            raise RuntimeError('CALIBRATION_ALREADY_FROZEN')
        if type(action) is not int or not 0 <= action < self.actions:
            raise ValueError('UNKNOWN_ACTION_ID')
        self._reading(before)
        self._reading(after)
        self.counts[action] += 1
        for j, (b, a) in enumerate(zip(before, after)):
            self.deltas[action][j] += int(a) - int(b)

    def finish(self):
        if min(self.counts) < self.minimum_pairs:
            raise ValueError('INSUFFICIENT_ACTION_EVIDENCE')
        groups = []
        for action in range(self.actions):
            ranked = sorted(range(self.sensors), key=lambda j: (-abs(self.deltas[action][j]), j))
            indices = tuple(ranked[:self.channels_per_action])
            if any(abs(self.deltas[action][j]) / self.counts[action] < self.threshold for j in indices):
                raise ValueError('ACTION_EFFECT_NOT_IDENTIFIABLE')
            if any(abs(self.deltas[action][j]) / self.counts[action] >= self.threshold for j in ranked[3:]):
                raise ValueError('INTERVENTION_MOVED_MULTIPLE_PROPERTIES')
            groups.append(tuple((j, self.deltas[action][j] > 0) for j in indices))
        if len(set(j for group in groups for j, _ in group)) != self.actions * self.channels_per_action:
            raise ValueError('INTERVENTIONS_OVERLAP')
        self._anchors = tuple(groups)
        return self._anchors

    def decode(self, frames: tuple[tuple[bool, ...], ...], *, single_channel=False):
        if self._anchors is None:
            raise RuntimeError('ACTION_GROUNDING_REQUIRED')
        if not isinstance(frames, tuple) or len(frames) not in (3, 5):
            raise ValueError('THREE_OR_FIVE_SENSOR_READS_REQUIRED')
        for frame in frames:
            self._reading(frame)
        result = []
        for group in self._anchors:
            if single_channel:
                j, positive = group[0]
                result.append(frames[0][j] if positive else not frames[0][j])
            else:
                votes = [int(frame[j] if positive else not frame[j])
                         for frame in frames for j, positive in group]
                result.append(sum(votes) > len(votes) // 2)
        return tuple(result)

    def snapshot(self):
        # Constant-size counter state; no pair histories or object sensor frames.
        state = {'format': self.FORMAT, 'counts': list(self.counts),
                 'deltas': [list(row) for row in self.deltas],
                 'anchors': [[[j, positive] for j, positive in group]
                             for group in self._anchors] if self._anchors is not None else None}
        state['sha256'] = sha256(json.dumps(state, sort_keys=True,
                         separators=(',', ':')).encode()).hexdigest()
        return state

    @classmethod
    def from_snapshot(cls, state):
        if not isinstance(state, dict) or set(state) != {'format', 'counts', 'deltas', 'anchors', 'sha256'}:
            raise ValueError('INVALID_GROUNDER_SNAPSHOT')
        body = {k: v for k, v in state.items() if k != 'sha256'}
        if state['sha256'] != sha256(json.dumps(body, sort_keys=True,
                  separators=(',', ':')).encode()).hexdigest():
            raise ValueError('GROUNDER_SNAPSHOT_TAMPERED')
        if state['format'] != cls.FORMAT:
            raise ValueError('UNSUPPORTED_GROUNDING_FORMAT')
        model = cls()
        counts, deltas = state['counts'], state['deltas']
        if (not isinstance(counts, list) or len(counts) != model.actions or
            any(type(v) is not int or v < 0 for v in counts) or
            not isinstance(deltas, list) or len(deltas) != model.actions or
            any(not isinstance(row, list) or len(row) != model.sensors or
                any(type(v) is not int or abs(v) > n for v in row)
                for row, n in zip(deltas, counts))):
            raise ValueError('INVALID_COUNTER_SCHEMA')
        model.counts = list(counts)
        model.deltas = [list(row) for row in deltas]
        if state['anchors'] is not None:
            computed = model.finish()
            if [[list(e) for e in group] for group in computed] != state['anchors']:
                raise ValueError('ALTERED_SENSOR_ALIGNMENT')
        return model

    def audit(self):
        return {'status': 'GROUNDED' if self._anchors else 'UNKNOWN',
                'interventions_per_action': list(self.counts),
                'selected_sensors': (self.actions * self.channels_per_action
                                     if self._anchors else 0),
                'stored_raw_transition_rows': 0,
                'scalar_change_counters': self.actions * self.sensors,
                'assumption': 'STABLE_ACTION_ID_SETS_ONE_FACTOR_HIGH'}
