"""Bounded research-only active identification of action effects and sensor remapping.

Source action laws have an engineered finite grammar (22 candidate rules each).
The learner acquires paired physical observations, not truth labels. A new room
may permute and invert sensor channels but must preserve action identities and
transition laws. More than one mapping can survive: predict only if they agree.
No examples or complete histories are saved; candidate IDs and a small probe
bitset are sufficient. No claim of trustworthiness of actuators or causal roots.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import permutations, product
import json

BITS = 3
STATES = tuple(range(1 << BITS))
ACTIONS = ('action_A', 'action_B', 'action_C')
# (target, controller, controller value) — -1 means unconditional.
LAWS = ((-1, -1, -1),) + tuple(
    (target, controller, value)
    for target in range(BITS)
    for controller, value in ((-1, -1),) + tuple(product(range(BITS), (0, 1)))
)
assert len(LAWS) == 22


def apply_law(law: tuple[int, int, int], state: int) -> int:
    target, controller, value = law
    if target == -1 or (controller != -1 and ((state >> controller) & 1) != value):
        return state
    return state ^ (1 << target)


LAW_TABLES = tuple(tuple(apply_law(law, state) for state in STATES) for law in LAWS)


def _valid_state(value):
    if type(value) is not int or value not in STATES:
        raise ValueError('INVALID_THREE_BIT_STATE')


def _select(candidates, predictions, seen, costs):
    """Choose cost-adjusted expected split, fixed deterministic tie breaking."""
    best = None
    for ai, action in enumerate(ACTIONS):
        for state in STATES:
            key = (action, state)
            if key in seen:
                continue
            histogram = {}
            for candidate in candidates[ai]:
                outcome = predictions(candidate, ai, state)
                histogram[outcome] = histogram.get(outcome, 0) + 1
            n = len(candidates[ai])
            gain_numerator = n * n - sum(size * size for size in histogram.values())
            if gain_numerator == 0:
                continue
            # Expected disagreement / action cost. No float precision ties.
            rank = (gain_numerator / (n * n * costs[ai]), -ai, -state)
            if best is None or rank > best[0]:
                best = (rank, key)
    return best[1] if best else None


class ActiveActionLearner:
    def __init__(self, costs=(1, 1, 1)):
        if (type(costs) is not tuple or len(costs) != 3 or
                any(type(v) is not int or v < 1 for v in costs)):
            raise ValueError('POSITIVE_ACTION_COSTS_REQUIRED')
        self._costs = costs
        self._candidates = [set(range(len(LAWS))) for _ in ACTIONS]
        self._seen = set()
        self._trace = sha256(b'MENTRA_ACTIVE_SYSTEM_ID_SOURCE_V6')
        self._fault = None
        self.interventions = 0
        self.action_cost = 0
        self._frozen = False

    def next_probe(self):
        if self._fault or self._frozen:
            return None
        return _select(self._candidates,
                       lambda i, ai, st: LAW_TABLES[i][st], self._seen, self._costs)

    def observe(self, action: str, state: int, result: int):
        if self._frozen or self._fault:
            raise ValueError('SOURCE_NOT_ACTIVE')
        if action not in ACTIONS:
            raise ValueError('UNKNOWN_ACTION')
        _valid_state(state)
        _valid_state(result)
        if (action, state) in self._seen:
            raise ValueError('DUPLICATE_PROBE')
        ai = ACTIONS.index(action)
        self._seen.add((action, state))
        self.interventions += 1
        self.action_cost += self._costs[ai]
        self._trace.update(f'{action}:{state}>{result};'.encode())
        self._candidates[ai] = {i for i in self._candidates[ai]
                                if LAW_TABLES[i][state] == result}
        if not self._candidates[ai]:
            self._fault = 'OUTSIDE_SOURCE_LAW_GRAMMAR'

    def predict(self, action: str, state: int):
        if action not in ACTIONS:
            raise ValueError('UNKNOWN_ACTION')
        _valid_state(state)
        if self._fault:
            return None
        outputs = {LAW_TABLES[i][state] for i in self._candidates[ACTIONS.index(action)]}
        return next(iter(outputs)) if len(outputs) == 1 else None

    def freeze(self):
        if self._fault:
            return None
        if self.next_probe() is not None:
            return None
        signature = tuple(tuple(self.predict(a, state) for state in STATES)
                          for a in ACTIONS)
        if any(v is None for row in signature for v in row):
            return None
        self._frozen = True
        return FrozenActionModel(signature)

    def report(self):
        return {'status': self._fault or ('FROZEN' if self._frozen else 'ACTIVE'),
                'candidate_counts': [len(c) for c in self._candidates],
                'probes': self.interventions, 'action_cost': self.action_cost,
                'raw_example_histories_saved': 0,
                'trace_sha256': self._trace.hexdigest()}


class FrozenActionModel:
    def __init__(self, signature: tuple[tuple[int, ...], ...]):
        if (type(signature) is not tuple or len(signature) != 3 or
                any(type(row) is not tuple or len(row) != 8 or
                    any(type(v) is not int or v not in STATES for v in row)
                    for row in signature)):
            raise ValueError('INVALID_FROZEN_TRANSITIONS')
        self.signature = signature
        self.fingerprint = sha256(json.dumps(signature).encode()).hexdigest()

    def predict(self, action: str, state: int):
        if action not in ACTIONS:
            raise ValueError('UNKNOWN_ACTION')
        _valid_state(state)
        return self.signature[ACTIONS.index(action)][state]


def to_source(state: int, mapping: tuple[tuple[int, ...], tuple[int, ...]]) -> int:
    """Map target-room anonymous sensed state into source-room coordinates."""
    perm, flips = mapping
    return sum((((state >> j) & 1) ^ flips[j]) << perm[j] for j in range(BITS))


def to_target(state: int, mapping: tuple[tuple[int, ...], tuple[int, ...]]) -> int:
    perm, flips = mapping
    return sum(((((state >> perm[j]) & 1) ^ flips[j]) << j) for j in range(BITS))


MAPPINGS = tuple((perm, flip) for perm in permutations(range(BITS))
                 for flip in product((0, 1), repeat=BITS))
assert len(MAPPINGS) == 48


class ActiveRoomTransfer:
    def __init__(self, source: FrozenActionModel, costs=(1, 1, 1)):
        if type(source) is not FrozenActionModel:
            raise ValueError('FROZEN_SOURCE_REQUIRED')
        if (type(costs) is not tuple or len(costs) != 3 or
                any(type(v) is not int or v < 1 for v in costs)):
            raise ValueError('POSITIVE_ACTION_COSTS_REQUIRED')
        self.source = source
        self._original_fingerprint = source.fingerprint
        self._costs = costs
        self._candidate_ids = set(range(len(MAPPINGS)))
        self._seen = set()
        self._fault = None
        self._trace = sha256(b'MENTRA_ACTIVE_SYSTEM_ID_TRANSFER_V6')
        self.interventions = 0
        self.action_cost = 0
        self._sealed = False
        self.audit_interventions = 0
        self._audit_seen = set()

    def _predict_with(self, candidate: int, ai: int, state: int) -> int:
        mapping = MAPPINGS[candidate]
        source_state = to_source(state, mapping)
        source_result = self.source.signature[ai][source_state]
        return to_target(source_result, mapping)

    def next_probe(self):
        if self._fault or self._sealed:
            return None
        # All actions share the same candidate remapping; pick the most
        # discriminating (action, state) over the shared surviving candidates.
        best = None
        for ai, action in enumerate(ACTIONS):
            for state in STATES:
                if (action, state) in self._seen:
                    continue
                histogram = {}
                for candidate in self._candidate_ids:
                    out = self._predict_with(candidate, ai, state)
                    histogram[out] = histogram.get(out, 0) + 1
                n = len(self._candidate_ids)
                gain = n * n - sum(v * v for v in histogram.values())
                if gain == 0:
                    continue
                rank = (gain / (n * n * self._costs[ai]), -ai, -state)
                if best is None or rank > best[0]:
                    best = (rank, (action, state))
        return None if best is None else best[1]

    def observe(self, action: str, state: int, result: int):
        if self._sealed or self._fault:
            raise ValueError('TRANSFER_NOT_ACTIVE')
        if action not in ACTIONS:
            raise ValueError('UNKNOWN_ACTION')
        _valid_state(state)
        _valid_state(result)
        if (action, state) in self._seen:
            raise ValueError('DUPLICATE_PROBE')
        self._seen.add((action, state))
        ai = ACTIONS.index(action)
        self.interventions += 1
        self.action_cost += self._costs[ai]
        self._trace.update(f'{action}:{state}>{result};'.encode())
        self._candidate_ids = {i for i in self._candidate_ids
                               if self._predict_with(i, ai, state) == result}
        if not self._candidate_ids:
            self._fault = 'NO_COMPATIBLE_SENSOR_REMAP'

    def predict(self, action: str, state: int):
        if action not in ACTIONS:
            raise ValueError('UNKNOWN_ACTION')
        _valid_state(state)
        if self._fault or not self._candidate_ids:
            return None
        outputs = {self._predict_with(i, ACTIONS.index(action), state)
                   for i in self._candidate_ids}
        return next(iter(outputs)) if len(outputs) == 1 else None

    def predict_sequence(self, actions: tuple[str, ...], state: int):
        _valid_state(state)
        if (type(actions) is not tuple or len(actions) > 6 or
                any(a not in ACTIONS for a in actions)):
            raise ValueError('INVALID_ACTION_SEQUENCE')
        if self._fault or not self._candidate_ids:
            return None
        outputs = set()
        for i in self._candidate_ids:
            value = state
            for action in actions:
                value = self._predict_with(i, ACTIONS.index(action), value)
            outputs.add(value)
        return next(iter(outputs)) if len(outputs) == 1 else None

    def freeze(self):
        if self._fault or self.next_probe() is not None:
            return False
        self._sealed = True
        return True

    def verify_audit(self, action: str, state: int, result: int):
        """Independent held-aside physical check, never used to refit mapping.

        A mismatch permanently invalidates all predictions. The caller must
        select audit queries without looking at their outcomes."""
        if not self._sealed or self._fault:
            raise ValueError('AUDIT_REQUIRES_SEALED_TRANSFER')
        if action not in ACTIONS:
            raise ValueError('UNKNOWN_ACTION')
        _valid_state(state)
        _valid_state(result)
        if (action, state) in self._seen or (action, state) in self._audit_seen:
            raise ValueError('AUDIT_MUST_BE_HELD_ASIDE')
        self._audit_seen.add((action, state))
        self.audit_interventions += 1
        self.action_cost += self._costs[ACTIONS.index(action)]
        self._trace.update(f'audit:{action}:{state}>{result};'.encode())
        if self.predict(action, state) != result:
            self._fault = 'INDEPENDENT_AUDIT_CONTRADICTION'
            return False
        return True

    def report(self):
        return {'status': self._fault or ('FUNCTION_IDENTIFIED' if self._sealed
                                          else 'AMBIGUOUS'),
                'remaining_sensor_mappings': len(self._candidate_ids),
                'sensor_mapping_unique': len(self._candidate_ids) == 1,
                'source_fingerprint_preserved': self.source.fingerprint == self._original_fingerprint,
                'interventions': self.interventions, 'audit_interventions': self.audit_interventions,
                'action_cost': self.action_cost,
                'raw_example_histories_saved': 0,
                'trace_sha256': self._trace.hexdigest()}
