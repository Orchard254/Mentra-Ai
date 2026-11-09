"""V7 experimental online detection/revision of small action-effect concepts.

A mismatch immediately quarantines the affected action and all action sequences
that depend on it. Independent repetition distinguishes one noisy observation
from persistent mismatch; new post-change feedback fits a fresh version space.
Two non-training audits precede publication. Immutable original source retained.

Assumptions: stable interpretable 3-bit coordinates, honest intervention results,
correctly named actions, single action change per revision, fixed 22-law grammar,
and no observationally adversarial delayed change. This is *not* general semantics.
"""
from __future__ import annotations
from hashlib import sha256
import json
import random
from mentra.active_system_id import ACTIONS, STATES, LAWS, LAW_TABLES, FrozenActionModel, _valid_state


class OnlineConceptRevision:
    """No raw-example archive; a small version space, query bit masks and digests."""
    def __init__(self, source: FrozenActionModel, *, costs=(1, 2, 3),
                 strategy='active', seed=0, max_versions=5):
        if type(source) is not FrozenActionModel:
            raise ValueError('FROZEN_SOURCE_REQUIRED')
        if (type(costs) is not tuple or len(costs) != 3 or
                any(type(c) is not int or c < 1 for c in costs)):
            raise ValueError('POSITIVE_COSTS_REQUIRED')
        if strategy not in ('active', 'random'):
            raise ValueError('INVALID_MONITOR_STRATEGY')
        if type(seed) is not int or type(max_versions) is not int or max_versions < 1:
            raise ValueError('INVALID_MONITOR_CONFIG')
        self.source = source
        self.source_fingerprint = source.fingerprint
        self.current = [list(row) for row in source.signature]
        self.costs = costs
        self.strategy = strategy
        self.seed = seed
        self.max_versions = max_versions
        self.versions = [self._current_hash()]
        self.phase = 'MONITORING'
        self.changed_action = None
        self._detected = None
        self._confirmation = []
        self._revision_candidates = set()
        self._revised_seen = set()
        self._audit_states = ()
        self._audit_index = 0
        self._revalidation_states = ()
        self._revalidation_index = 0
        self._round = 0
        self._trace = sha256(b'MENTRA_ONLINE_REVISION_V7')
        self.monitor_queries = 0
        self.confirmation_queries = 0
        self.revision_queries = 0
        self.audit_queries = 0
        self.revalidation_queries = 0
        self.cost = 0
        self.false_alarms = 0
        self._monitor_initialize()

    def _current_hash(self):
        return sha256(json.dumps(self.current, separators=(',', ':')).encode()).hexdigest()

    def _monitor_initialize(self):
        self._monitor_seen = set()
        # Hypotheses are alternative, *whole-action* replacement law IDs,
        # not stored examples. Exclude behavior identical to the current law.
        self._alternatives = {(ai, j) for ai in range(3)
                              for j, signature in enumerate(LAW_TABLES)
                              if tuple(signature) != tuple(self.current[ai])}
        order = [(ai, st) for ai in range(3) for st in STATES]
        random.Random(self.seed + self._round * 10007).shuffle(order)
        self._random_order = order

    def monitoring_query(self):
        if self.phase != 'MONITORING':
            return None
        remaining = [(ai, st) for ai in range(3) for st in STATES
                     if (ai, st) not in self._monitor_seen]
        if not remaining:
            return None
        if self.strategy == 'random':
            return next((ACTIONS[ai], st) for ai, st in self._random_order
                        if (ai, st) not in self._monitor_seen)
        best = None
        for ai, st in remaining:
            splits = sum(LAW_TABLES[j][st] != self.current[ai][st]
                         for a, j in self._alternatives if a == ai)
            # Greedy cost-adjusted discovery probability under uniform
            # surviving alternative hypotheses; deterministic tie break.
            rank = (splits / self.costs[ai], -ai, -st)
            if best is None or rank > best[0]:
                best = (rank, (ACTIONS[ai], st))
        return best[1]

    def observe_monitor(self, action: str, state: int, output: int):
        if (action, state) != self.monitoring_query():
            raise ValueError('UNSCHEDULED_MONITOR_QUERY')
        _valid_state(output)
        ai = ACTIONS.index(action)
        self._monitor_seen.add((ai, state))
        self.monitor_queries += 1
        self.cost += self.costs[ai]
        self._trace.update(f'm:{action}:{state}>{output};'.encode())
        old = self.current[ai][state]
        if old != output:
            self.phase = 'CONFIRMING'
            self.changed_action = ai
            self._detected = (state, output)
            self._confirmation = []
            return False
        self._alternatives = {(a, j) for a, j in self._alternatives
                              if a != ai or LAW_TABLES[j][state] == output}
        return True

    def confirmation_query(self):
        if self.phase == 'CONFIRMING' and len(self._confirmation) < 2:
            return ACTIONS[self.changed_action], self._detected[0]
        return None

    def observe_confirmation(self, action: str, state: int, output: int):
        if (action, state) != self.confirmation_query():
            raise ValueError('UNSCHEDULED_CONFIRMATION')
        _valid_state(output)
        self._trace.update(f'c:{action}:{state}>{output};'.encode())
        self.confirmation_queries += 1
        self.cost += self.costs[self.changed_action]
        self._confirmation.append(output)
        if len(self._confirmation) < 2:
            return None
        old = self.current[self.changed_action][state]
        new = self._detected[1]
        if all(o == old for o in self._confirmation):
            self.phase = 'REVALIDATING'
            self._revalidation_states = tuple(st for st in STATES if st != state)[:2]
            self._revalidation_index = 0
            return 'TRANSIENT_RECHECK_REQUIRED'
        if not all(o == new for o in self._confirmation):
            self.phase = 'INCONCLUSIVE_ABSTAIN'
            return self.phase
        self.phase = 'REVISING'
        # Freeze two fresh audit states, disjoint from detection/fit, *before*
        # seeing their responses. Some genuine revisions may not be learnable
        # without these cells; fail closed rather than consume the audit.
        options = [st for st in STATES if st != state]
        random.Random(self.seed * 1009 + self._round * 41 + self.changed_action).shuffle(options)
        self._audit_states = tuple(options[:2])
        self._audit_index = 0
        self._revision_candidates = {j for j, sig in enumerate(LAW_TABLES)
                                     if sig[state] == new}
        self._revised_seen = {state}
        if not self._revision_candidates:
            self.phase = 'OUTSIDE_GRAMMAR_ABSTAIN'
        return self.phase

    def revalidation_query(self):
        if self.phase == 'REVALIDATING' and self._revalidation_index < 2:
            return ACTIONS[self.changed_action], self._revalidation_states[self._revalidation_index]
        return None

    def observe_revalidation(self, action: str, state: int, output: int):
        if (action, state) != self.revalidation_query():
            raise ValueError('UNSCHEDULED_REVALIDATION')
        _valid_state(output)
        ai = self.changed_action
        self.cost += self.costs[ai]
        self.revalidation_queries += 1
        self._trace.update(f'v:{action}:{state}>{output};'.encode())
        if output != self.current[ai][state]:
            self.phase = 'REVALIDATION_CONFLICT_ABSTAIN'
            return False
        self._revalidation_index += 1
        if self._revalidation_index == 2:
            self.false_alarms += 1
            self._round += 1
            self.phase = 'MONITORING'
            self.changed_action = None
            self._monitor_initialize()
        return True

    def _identifiable(self):
        return (bool(self._revision_candidates) and
                len({LAW_TABLES[j] for j in self._revision_candidates}) == 1)

    def revision_query(self):
        if self.phase != 'REVISING':
            return None
        if self._identifiable():
            return None
        free = [st for st in STATES if st not in self._revised_seen
                and st not in self._audit_states]
        if not free:
            return None
        best = max(free, key=lambda st: (
            len(self._revision_candidates)**2 - sum(
                sum(LAW_TABLES[j][st] == output for j in self._revision_candidates)**2
                for output in STATES), -st))
        return ACTIONS[self.changed_action], best

    def observe_revision(self, action: str, state: int, output: int):
        if (action, state) != self.revision_query():
            raise ValueError('UNSCHEDULED_REVISION')
        _valid_state(output)
        self._trace.update(f'r:{action}:{state}>{output};'.encode())
        self.cost += self.costs[self.changed_action]
        self.revision_queries += 1
        self._revised_seen.add(state)
        self._revision_candidates = {j for j in self._revision_candidates
                                     if LAW_TABLES[j][state] == output}
        if not self._revision_candidates:
            self.phase = 'OUTSIDE_GRAMMAR_ABSTAIN'
            return False
        return True

    def ready_to_audit(self):
        if self.phase != 'REVISING':
            return False
        if self._identifiable():
            self.phase = 'AUDITING'
            return True
        if self.revision_query() is None:
            self.phase = 'UNIDENTIFIABLE_ABSTAIN'
        return False

    def audit_query(self):
        if self.phase == 'AUDITING' and self._audit_index < 2:
            return ACTIONS[self.changed_action], self._audit_states[self._audit_index]
        return None

    def observe_audit(self, action: str, state: int, output: int):
        if (action, state) != self.audit_query():
            raise ValueError('UNSCHEDULED_AUDIT')
        _valid_state(output)
        self._trace.update(f'a:{action}:{state}>{output};'.encode())
        self.cost += self.costs[self.changed_action]
        self.audit_queries += 1
        signature = LAW_TABLES[next(iter(self._revision_candidates))]
        if output != signature[state]:
            self.phase = 'AUDIT_CONTRADICTION_ABSTAIN'
            return False
        self._audit_index += 1
        if self._audit_index == 2:
            if len(self.versions) >= self.max_versions:
                self.phase = 'VERSION_LIMIT_ABSTAIN'
                return False
            self.current[self.changed_action] = list(signature)
            self.versions.append(self._current_hash())
            self.phase = 'MONITORING'
            self.changed_action = None
            self._round += 1
            self._monitor_initialize()
        return True

    def predict(self, action: str, state: int):
        if action not in ACTIONS:
            raise ValueError('UNKNOWN_ACTION')
        _valid_state(state)
        ai = ACTIONS.index(action)
        if self.changed_action == ai or self.phase not in ('MONITORING',):
            if self.changed_action is None and self.phase != 'MONITORING':
                return None
            if self.changed_action == ai:
                return None
        return self.current[ai][state]

    def predict_sequence(self, actions: tuple[str, ...], state: int):
        _valid_state(state)
        if (type(actions) is not tuple or len(actions) > 6 or
                any(action not in ACTIONS for action in actions)):
            raise ValueError('INVALID_ACTION_SEQUENCE')
        if self.changed_action is not None and ACTIONS[self.changed_action] in actions:
            return None
        if self.phase not in ('MONITORING',) and self.changed_action is None:
            return None
        for action in actions:
            state = self.current[ACTIONS.index(action)][state]
        return state

    def report(self):
        return {'status': self.phase, 'version_count': len(self.versions),
                'original_fingerprint_unchanged': self.source.fingerprint == self.source_fingerprint,
                'changed_action': None if self.changed_action is None else ACTIONS[self.changed_action],
                'monitor_queries': self.monitor_queries,
                'confirmation_queries': self.confirmation_queries,
                'revision_queries': self.revision_queries,
                'audit_queries': self.audit_queries,
                'revalidation_queries': self.revalidation_queries,
                'false_alarms': self.false_alarms, 'action_cost': self.cost,
                'remaining_revision_hypotheses': len(self._revision_candidates),
                'original_source_retrained': False, 'raw_example_histories_saved': 0,
                'state_signatures': list(self.versions), 'trace_sha256': self._trace.hexdigest()}
