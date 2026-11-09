"""V8: budgeted online verification and bounded concept repair.

A small, research-only action model. Observed action effects are externally
measured (not labelled abstract concepts). A monitoring-policy disagreement
triggers immediate quarantine; replacement uses only new post-change probes.
Assumes truthful transition measurement, stable sensor coordinates and actions.
"""
from __future__ import annotations
from hashlib import sha256
import json
import random
from mentra.active_system_id import ACTIONS, STATES, LAW_TABLES, FrozenActionModel, _valid_state


class ContinuousVerifier:
    """One bounded action-model portfolio, no full observation-history store."""

    def __init__(self, source: FrozenActionModel, *, policy: str, seed: int,
                 horizon: int = 48, check_budget: int = 20):
        if type(source) is not FrozenActionModel:
            raise ValueError('FROZEN_SOURCE_REQUIRED')
        if policy not in ('risk', 'uniform'):
            raise ValueError('INVALID_POLICY')
        if type(seed) is not int or type(horizon) is not int or type(check_budget) is not int:
            raise ValueError('INVALID_SCHEDULE')
        if not 0 < check_budget < horizon:
            raise ValueError('INVALID_CHECK_BUDGET')
        self.source = source
        self.source_hash = source.fingerprint
        self.policy = policy
        self.seed = seed
        self.horizon = horizon
        self.budget = check_budget
        self.signatures = [tuple(row) for row in source.signature]
        self.version_digests = [self._digest()]
        self.quarantined = set()
        self.last_check = [-1, -1, -1]
        self._last_tick = -1
        self.checks = 0
        self.recovery_actions = 0
        self.revision_count = 0
        self.transient_count = 0
        self.failed_revisions = 0
        self.incorrect_observation_count = 0
        self._trace = sha256(b'MENTRA_V8_CONTINUOUS_VERIFICATION')
        self._uniform_times = frozenset(random.Random(seed * 11 + 17).sample(range(horizon), check_budget))
        self._rng = random.Random(seed * 23 + 7)
        self._last_any_check = -1

    def _digest(self):
        return sha256(json.dumps(self.signatures, separators=(',', ':')).encode()).hexdigest()

    def _probe_state(self, ai: int):
        # Disagreement-weighted: find states where alternative action laws
        # disagree with the currently learned relation. Ties deterministic.
        current = self.signatures[ai]
        return max(STATES, key=lambda state: (
            sum(candidate[state] != current[state]
                for candidate in LAW_TABLES if candidate != current), -state))

    def _should_check(self, tick: int, actions: tuple[str, ...], severity: int):
        if self.checks >= self.budget:
            return False
        if self.policy == 'uniform':
            return tick in self._uniform_times
        # Severity comes from the externally visible *request's consequence*;
        # it never includes the hidden teacher law or drift event.
        remaining = self.budget - self.checks
        if remaining >= self.horizon - tick:
            return True
        largest_age = max(tick - self.last_check[ACTIONS.index(a)] for a in actions)
        urgency = severity * largest_age
        return urgency >= 18 and tick - self._last_any_check >= 1

    def _action_to_check(self, tick, actions, severity):
        candidates = sorted(set(actions))
        if self.policy == 'uniform':
            return self._rng.choice(candidates)
        return max(candidates, key=lambda a: (
            severity * (tick - self.last_check[ACTIONS.index(a)]), -ACTIONS.index(a)))

    def _check(self, tick, action, observe):
        ai = ACTIONS.index(action)
        state = self._probe_state(ai) if self.policy == 'risk' else self._rng.choice(STATES)
        observation = observe(action, state, tick, 'monitor')
        _valid_state(observation)
        self.checks += 1
        self._last_any_check = tick
        self.last_check[ai] = tick
        self._trace.update(f'm:{tick}:{action}:{state}:{observation};'.encode())
        if observation != self.signatures[ai][state]:
            self.quarantined.add(ai)  # Never report a stale prediction during repair.
            self.incorrect_observation_count += 1
            self._repair(tick, ai, state, observation, observe)

    def _repair(self, tick: int, ai: int, trigger_state: int, observed: int, observe):
        name = ACTIONS[ai]
        repeat = []
        for j in range(2):
            actual = observe(name, trigger_state, tick, 'confirm')
            _valid_state(actual)
            self.recovery_actions += 1
            repeat.append(actual)
            self._trace.update(f'c:{tick}:{name}:{trigger_state}:{j}:{actual};'.encode())
        old_value = self.signatures[ai][trigger_state]
        if repeat == [old_value, old_value]:
            # This probes a single transient error, not proof of global stability.
            self.transient_count += 1
            self.quarantined.discard(ai)
            return
        if repeat != [observed, observed]:
            self.failed_revisions += 1
            return
        # Exclude two audit states from every fitting observation, selected
        # before looking at their responses. The first mismatch is fresh data.
        available = [st for st in STATES if st != trigger_state]
        random.Random(self.seed * 7 + tick * 53 + ai).shuffle(available)
        audits = tuple(available[:2])
        candidates = set(range(len(LAW_TABLES)))
        candidates = {i for i in candidates if LAW_TABLES[i][trigger_state] == observed}
        acquired = {trigger_state}
        while candidates and len({LAW_TABLES[i] for i in candidates}) > 1:
            choices = [s for s in STATES if s not in acquired and s not in audits]
            if not choices:
                break
            def disagreement(state):
                frequencies = {}
                for i in candidates:
                    val = LAW_TABLES[i][state]
                    frequencies[val] = frequencies.get(val, 0) + 1
                return len(candidates) ** 2 - sum(v * v for v in frequencies.values())
            state = max(choices, key=lambda st: (disagreement(st), -st))
            if disagreement(state) == 0:
                break
            value = observe(name, state, tick, 'fit')
            _valid_state(value)
            self.recovery_actions += 1
            self._trace.update(f'f:{tick}:{name}:{state}:{value};'.encode())
            acquired.add(state)
            candidates = {i for i in candidates if LAW_TABLES[i][state] == value}
        alternatives = {LAW_TABLES[i] for i in candidates}
        if len(alternatives) != 1:
            self.failed_revisions += 1
            return
        candidate = next(iter(alternatives))
        for state in audits:
            value = observe(name, state, tick, 'audit')
            _valid_state(value)
            self.recovery_actions += 1
            self._trace.update(f'a:{tick}:{name}:{state}:{value};'.encode())
            if value != candidate[state]:
                self.failed_revisions += 1
                return
        if self._digest() != self.version_digests[-1]:
            raise AssertionError('VERSION_CHAIN_INVALID')
        self.signatures[ai] = candidate
        self.version_digests.append(self._digest())
        self.revision_count += 1
        self.quarantined.discard(ai)

    def tick(self, tick: int, actions: tuple[str, ...], initial_state: int,
             severity: int, observe):
        if tick != self._last_tick + 1 or not 0 <= tick < self.horizon:
            raise ValueError('NON_SEQUENTIAL_TICK')
        if type(actions) is not tuple or len(actions) != 2 or any(a not in ACTIONS for a in actions):
            raise ValueError('INVALID_ACTIONS')
        _valid_state(initial_state)
        if type(severity) is not int or not 1 <= severity <= 3:
            raise ValueError('INVALID_SEVERITY')
        self._last_tick = tick
        if self._should_check(tick, actions, severity):
            self._check(tick, self._action_to_check(tick, actions, severity), observe)
        if any(ACTIONS.index(a) in self.quarantined for a in actions):
            return None
        output = initial_state
        for action in actions:
            output = self.signatures[ACTIONS.index(action)][output]
        return output

    def report(self):
        return {'policy': self.policy, 'ticks': self._last_tick + 1,
                'scheduled_checks': self.checks,
                'scheduled_check_cost': self.checks,
                'extra_repair_actions': self.recovery_actions,
                'total_actions': self.checks + self.recovery_actions,
                'revisions': self.revision_count,
                'transient_rechecks': self.transient_count,
                'failed_revisions': self.failed_revisions,
                'detected_mismatches': self.incorrect_observation_count,
                'quarantined': [ACTIONS[i] for i in sorted(self.quarantined)],
                'source_unchanged': self.source.fingerprint == self.source_hash,
                'version_count': len(self.version_digests),
                'raw_training_example_rows_saved': 0,
                'trace_sha256': self._trace.hexdigest()}
