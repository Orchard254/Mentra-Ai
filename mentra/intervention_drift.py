"""Read-only physical action fingerprints for repairing intervention-ID drift.

No hidden factor identities, teacher outcomes, or training examples are imported.
Action meaning is inferred by matching observed intervention onset trajectories to
previously learned, persistent response signatures. This needs *stable, distinct*
physical response dynamics; where they are indistinguishable we abstain.

The mapping is based on causal timing, not on the user-supplied action names.
All state is fixed-size sufficient statistics; no observation rows are kept.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json


def _digest(obj: dict) -> str:
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class TemporalSignatures:
    FORMAT = 'MENTRA_TEMPORAL_ACTION_SIGNATURES_V1'
    ACTIONS = 8
    PHASES = 9
    MIN_TRIALS = 12

    def __init__(self):
        self.counts = [0] * self.ACTIONS
        self.positive = [[0] * self.PHASES for _ in range(self.ACTIONS)]
        self._sealed = False

    def observe(self, action: int, activity: tuple[bool, ...]) -> None:
        if self._sealed:
            raise RuntimeError('TEMPORAL_PROFILE_IS_FROZEN')
        if type(action) is not int or not 0 <= action < self.ACTIONS:
            raise ValueError('UNKNOWN_OBSERVED_ACTION')
        if not isinstance(activity, tuple) or len(activity) != self.PHASES or any(type(x) is not bool for x in activity):
            raise ValueError('INVALID_PHASE_SERIES')
        self.counts[action] += 1
        for i, bit in enumerate(activity):
            self.positive[action][i] += int(bit)

    def seal(self):
        if min(self.counts) < self.MIN_TRIALS:
            raise ValueError('INSUFFICIENT_TEMPORAL_EVIDENCE')
        self._sealed = True
        return self

    def signature(self, action: int) -> tuple[float, ...]:
        if not self._sealed:
            raise RuntimeError('TEMPORAL_PROFILE_NOT_FROZEN')
        if type(action) is not int or not 0 <= action < self.ACTIONS:
            raise ValueError('UNKNOWN_OBSERVED_ACTION')
        return tuple(x / self.counts[action] for x in self.positive[action])

    def snapshot(self) -> dict:
        body = {'format': self.FORMAT, 'counts': list(self.counts),
                'positive': [list(x) for x in self.positive], 'sealed': self._sealed}
        return {**body, 'sha256': _digest(body)}

    @classmethod
    def from_snapshot(cls, payload: dict):
        if not isinstance(payload, dict) or set(payload) != {'format', 'counts', 'positive', 'sealed', 'sha256'}:
            raise ValueError('BAD_TEMPORAL_SNAPSHOT')
        data = {k: v for k, v in payload.items() if k != 'sha256'}
        if payload['sha256'] != _digest(data):
            raise ValueError('TAMPERED_TEMPORAL_SNAPSHOT')
        if data['format'] != cls.FORMAT or type(data['sealed']) is not bool:
            raise ValueError('BAD_TEMPORAL_FORMAT')
        obj = cls()
        if (not isinstance(data['counts'], list) or len(data['counts']) != cls.ACTIONS or
            any(type(n) is not int or n < 0 for n in data['counts']) or
            not isinstance(data['positive'], list) or len(data['positive']) != cls.ACTIONS or
            any(not isinstance(row, list) or len(row) != cls.PHASES or
                any(type(n) is not int or not 0 <= n <= data['counts'][i] for n in row)
                for i, row in enumerate(data['positive']))):
            raise ValueError('INVALID_TEMPORAL_COUNTERS')
        obj.counts = list(data['counts'])
        obj.positive = [list(x) for x in data['positive']]
        obj._sealed = data['sealed']
        if obj._sealed and min(obj.counts) < obj.MIN_TRIALS:
            raise ValueError('INSUFFICIENT_TEMPORAL_EVIDENCE')
        return obj


def _distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return sum(abs(a-b) for a, b in zip(left, right)) / len(left)


@dataclass(frozen=True)
class DriftVerdict:
    status: str
    observed_to_reference: tuple[int, ...] | None
    reference_to_observed: tuple[int, ...] | None
    max_distance: float | None
    reason: str

    @property
    def supported(self) -> bool:
        return self.observed_to_reference is not None


class SemanticDriftRepair:
    """Conservative semantic ID remapping based on physical onset signatures.

    No concept teacher labels in the new environment. The source profile is
    frozen, signed and never updated by site-specific repairs.
    """
    MAX_COST = 0.16
    MIN_MARGIN = 0.065

    def __init__(self, reference: TemporalSignatures):
        if not isinstance(reference, TemporalSignatures) or not reference._sealed:
            raise ValueError('FROZEN_REFERENCE_PROFILE_REQUIRED')
        self.reference_snapshot = reference.snapshot()
        self.reference_sha256 = self.reference_snapshot['sha256']
        self._mapping: tuple[int, ...] | None = None
        self._grounder = None
        self._verdict = DriftVerdict('UNVERIFIED', None, None, None, 'NO_NEW_SITE_EVIDENCE')

    def inspect(self, new: TemporalSignatures) -> DriftVerdict:
        if not isinstance(new, TemporalSignatures) or not new._sealed:
            return DriftVerdict('UNVERIFIED', None, None, None, 'NEW_SITE_PROFILE_INCOMPLETE')
        ref = TemporalSignatures.from_snapshot(self.reference_snapshot)
        if ref.snapshot()['sha256'] != self.reference_sha256:
            raise AssertionError('SOURCE_TEMPORAL_MEMORY_CHANGED')
        src = [ref.signature(i) for i in range(8)]
        new_s = [new.signature(i) for i in range(8)]
        for i in range(8):
            for j in range(i+1, 8):
                if _distance(src[i], src[j]) < self.MIN_MARGIN:
                    return DriftVerdict('AMBIGUOUS', None, None, None, 'SOURCE_ACTION_SIGNATURES_NOT_DISTINCT')
        chosen = []
        costs = []
        for sig in new_s:
            ranked = sorted((_distance(sig, src[k]), k) for k in range(8))
            best, idx = ranked[0]
            second = ranked[1][0]
            if best > self.MAX_COST:
                return DriftVerdict('AMBIGUOUS', None, None, best, 'NEW_ACTION_DOES_NOT_MATCH_REFERENCE')
            if second - best < self.MIN_MARGIN:
                return DriftVerdict('AMBIGUOUS', None, None, best, 'ACTION_SIGNATURE_NOT_UNIQUE')
            chosen.append(idx)
            costs.append(best)
        if set(chosen) != set(range(8)):
            return DriftVerdict('AMBIGUOUS', None, None, max(costs), 'NON_BIJECTIVE_ACTION_MAPPING')
        inv = tuple(chosen.index(k) for k in range(8))
        mapping = tuple(chosen)
        status = 'SEMANTIC_DRIFT_DETECTED' if mapping != tuple(range(8)) else 'ACTION_IDENTITIES_STABLE'
        return DriftVerdict(status, mapping, inv, max(costs), 'DISTINCT_STABLE_CAUSAL_TIMING')

    def repair(self, new_grounder, new_profile: TemporalSignatures) -> DriftVerdict:
        from mentra.intervention_grounding import InterventionGrounder
        if not isinstance(new_grounder, InterventionGrounder) or new_grounder.audit()['status'] != 'GROUNDED':
            raise ValueError('GROUNDING_REQUIRED_BEFORE_REPAIR')
        verdict = self.inspect(new_profile)
        # Fail-closed: never continue decoding with a *previous* mapping if the
        # new site's signatures have become ambiguous.
        self._mapping = verdict.reference_to_observed
        self._grounder = new_grounder if verdict.supported else None
        self._verdict = verdict
        return verdict

    def decode(self, frames: tuple[tuple[bool, ...], ...]):
        if self._mapping is None or self._grounder is None:
            return None
        observed = self._grounder.decode(frames)
        return tuple(observed[j] for j in self._mapping)

    def audit(self) -> dict:
        return {'status': self._verdict.status, 'reason': self._verdict.reason,
                'mapping': list(self._verdict.observed_to_reference) if self._verdict.supported else None,
                'max_distance': self._verdict.max_distance,
                'source_signature_sha256': self.reference_sha256,
                'stored_raw_observation_rows': 0,
                'reference_temporal_scalar_counters': 8*9 + 8,
                'new_room_task_labels_used_to_repair': 0}
