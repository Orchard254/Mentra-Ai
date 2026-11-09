"""V13 exploratory research: anonymous action effects and bounded grammar growth.

An action name is an opaque port. The learner sees only controlled before/after
three-bit sensor states, NOT privileged physical action IDs. It can recognize
functions previously learned by a frozen source, or infer effects outside V6's
one-bit grammar via an explicitly bounded enriched hypothesis library.

Important limitations: 8-state finite universe, state-preparation access,
perfect before/after observations unless corrupted, and predesigned rule grammar.
The learner does NOT authenticate actuator identity or discover absolute physics.
It retains a bounded probe mask, finite hypothesis candidates and a trace hash;
no time-ordered original example history. Candidate state may encode the same
information as past observations; no information-free learning claim is made.
"""
from __future__ import annotations
from hashlib import sha256
from itertools import combinations, product
from mentra.active_system_id import STATES, ACTIONS, LAW_TABLES, FrozenActionModel, _valid_state

PORTS = ('port_0', 'port_1', 'port_2')


def _table_for(mask: int, guard: int, target: int) -> tuple[int, ...]:
    return tuple((state ^ mask) if state & guard == target else state for state in STATES)


def build_library(source: FrozenActionModel) -> tuple[tuple[tuple[int, ...], ...], dict[tuple[int, ...], tuple[str, ...]]]:
    """Deduplicate functional hypotheses while retaining their provenance tags."""
    labels: dict[tuple[int, ...], set[str]] = {}

    def add(table, label):
        labels.setdefault(tuple(table), set()).add(label)

    for i, table in enumerate(source.signature):
        add(table, f'PRIOR:{ACTIONS[i]}')
    for i, table in enumerate(LAW_TABLES):
        add(table, f'V6_SIMPLE:{i}')
    # New compositional effects were NOT in V6's one-bit-toggle grammar.
    for mask in range(1, 8):
        add(_table_for(mask, 0, 0), f'COMPOSED_XOR:{mask}')
    # Two-feature conjunctive guard, third feature toggled.
    for guard_bits in combinations(range(3), 2):
        guard = sum(1 << b for b in guard_bits)
        remaining = next(i for i in range(3) if i not in guard_bits)
        for selector in range(8):
            if selector & ~guard:
                continue
            add(_table_for(1 << remaining, guard, selector),
                f'TWO_FACTOR_CONJUNCTION:{guard}:{selector}:{remaining}')
    return tuple(sorted(labels)), {k: tuple(sorted(v)) for k, v in labels.items()}


class AnonymousActionLearner:
    """Safe version-space inference for three unnamed action ports.

    Policy 'active' chooses states that divide the candidate models; 'random'
    uses a fixed seed-specific permutation, under identical max query counts.
    Verification uses two distinct *held-aside* states per port, not for fit.
    Only fully audited ports can make predictions, and only on version-space
    consensus. This is not safety against future changes or coordinated lies.
    """
    def __init__(self, source: FrozenActionModel, *, policy: str, seed: int,
                 budget_per_port: int = 5):
        if type(source) is not FrozenActionModel:
            raise ValueError('FROZEN_SOURCE_REQUIRED')
        if type(policy) is not str or policy not in ('active', 'random'):
            raise ValueError('INVALID_PROBE_POLICY')
        if type(seed) is not int or seed < 0:
            raise ValueError('INVALID_SEED')
        if type(budget_per_port) is not int or not 1 <= budget_per_port <= 6:
            raise ValueError('INVALID_PROBE_BUDGET')
        self.source = source
        self.source_fingerprint = source.fingerprint
        self.policy = policy
        self.seed = seed
        self.budget_per_port = budget_per_port
        self.library, self.provenance = build_library(source)
        self._candidates = {p: set(range(len(self.library))) for p in PORTS}
        self._seen = {p: set() for p in PORTS}
        self._audited = {p: set() for p in PORTS}
        self._status = {p: 'COLLECTING' for p in PORTS}
        self._trace = sha256(b'MENTRA_V13_ANONYMOUS_ACTION_IDENTIFICATION')
        self._seal = False
        self._scheduled_audits = None
        self.calibration_interventions = 0
        self.audit_interventions = 0
        self._random_orders = {}
        for i, p in enumerate(PORTS):
            # This does not use teacher outcomes.
            import random
            order = list(STATES)
            random.Random(seed * 31 + i).shuffle(order)
            self._random_orders[p] = order

    def _unseen(self, port):
        return [s for s in STATES if s not in self._seen[port]]

    def next_query(self):
        if self._seal:
            return None
        for port in PORTS:
            if self._status[port] != 'COLLECTING':
                continue
            if len(self._seen[port]) >= self.budget_per_port:
                continue
            unseen = self._unseen(port)
            if not unseen:
                continue
            if self.policy == 'random':
                return port, next(s for s in self._random_orders[port] if s in unseen)
            n = len(self._candidates[port])
            choices = []
            for state in unseen:
                hist = {}
                for j in self._candidates[port]:
                    value = self.library[j][state]
                    hist[value] = hist.get(value, 0) + 1
                split = n * n - sum(v * v for v in hist.values())
                choices.append((split, -state, state))
            if choices:
                best = max(choices)
                if best[0] > 0:
                    return port, best[2]
                # Keep matched calibration budgets across policies.
                return port, min(unseen)
        return None

    def observe(self, port: str, before: int, after: int):
        if self._seal:
            raise ValueError('CALIBRATION_SEALED')
        if port not in PORTS:
            raise ValueError('UNKNOWN_ACTION_PORT')
        _valid_state(before)
        _valid_state(after)
        if before in self._seen[port] or len(self._seen[port]) >= self.budget_per_port:
            raise ValueError('DUPLICATE_OR_OVER_BUDGET_PROBE')
        self._seen[port].add(before)
        self._trace.update(f'{port}:{before}>{after};'.encode())
        self.calibration_interventions += 1
        self._candidates[port] = {i for i in self._candidates[port]
                                  if self.library[i][before] == after}
        if not self._candidates[port]:
            self._status[port] = 'OUTSIDE_BOUNDED_GRAMMAR'

    def _consensus(self, port, state):
        if not self._candidates[port]:
            return None
        outputs = {self.library[i][state] for i in self._candidates[port]}
        return next(iter(outputs)) if len(outputs) == 1 else None

    def audit_queries(self):
        """Choose two fresh controlled checks without looking at responses.

        If a source can't predict an audit state, the method refuses to certify
        rather than looking at the answer and then pretending it was held out.
        """
        if not self._seal:
            raise ValueError('SEAL_BEFORE_AUDIT')
        if self._scheduled_audits is not None:
            return self._scheduled_audits
        queries = []
        for port in PORTS:
            if self._status[port] == 'OUTSIDE_BOUNDED_GRAMMAR':
                continue
            unseen = self._unseen(port)
            if len(unseen) < 2:
                self._status[port] = 'INSUFFICIENT_HELDOUT_AUDITS'
                continue
            # Distinct contexts and states; reserve now, before teacher results.
            # First favor a state where candidates agree. Ambiguous audit
            # states cannot independently validate a unique prediction.
            available = [s for s in unseen if self._consensus(port, s) is not None]
            if len(available) < 2:
                self._status[port] = 'AMBIGUOUS_FUNCTION_ABSTAIN'
                continue
            for ctx, state in enumerate(available[:2]):
                queries.append((port, state, ctx))
        self._scheduled_audits = tuple(queries)
        return self._scheduled_audits

    def seal(self):
        if self._seal:
            raise ValueError('ALREADY_SEALED')
        self._seal = True
        for port in PORTS:
            if self._status[port] == 'COLLECTING':
                self._status[port] = 'AWAITING_TWO_AUDITS'

    def audit(self, port: str, state: int, context: int, observed: int):
        if not self._seal:
            raise ValueError('AUDIT_REQUIRES_SEAL')
        if port not in PORTS:
            raise ValueError('UNKNOWN_ACTION_PORT')
        _valid_state(state)
        _valid_state(observed)
        if type(context) is not int or context not in (0, 1):
            raise ValueError('INVALID_AUDIT_CONTEXT')
        if self._scheduled_audits is None or (port, state, context) not in self._scheduled_audits:
            raise ValueError('UNSCHEDULED_AUDIT')
        if self._status[port] != 'AWAITING_TWO_AUDITS':
            raise ValueError('PORT_NOT_AUDITABLE')
        if state in self._seen[port] or any(s == state or ctx == context
                                          for s, ctx in self._audited[port]):
            raise ValueError('AUDIT_NOT_HELD_ASIDE')
        expected = self._consensus(port, state)
        self._trace.update(f'AUDIT:{port}:{state}:{context}>{observed};'.encode())
        self.audit_interventions += 1
        self._audited[port].add((state, context))
        if expected is None or expected != observed:
            self._status[port] = 'INDEPENDENT_AUDIT_CONFLICT'
            return False
        if len(self._audited[port]) == 2:
            self._status[port] = 'AUDITED_FUNCTIONAL_CONSENSUS'
        return True

    def predict(self, port: str, state: int):
        if port not in PORTS:
            raise ValueError('UNKNOWN_ACTION_PORT')
        _valid_state(state)
        if self._status[port] != 'AUDITED_FUNCTIONAL_CONSENSUS':
            return None
        return self._consensus(port, state)

    def predict_sequence(self, ports: tuple[str, ...], state: int):
        if type(ports) is not tuple or len(ports) > 5 or any(p not in PORTS for p in ports):
            raise ValueError('INVALID_ACTION_SEQUENCE')
        _valid_state(state)
        # For each action, use only transitions with unanimous hypotheses.
        for port in ports:
            next_state = self.predict(port, state)
            if next_state is None:
                return None
            state = next_state
        return state

    def report(self):
        meanings = {}
        for p in PORTS:
            ids = self._candidates[p]
            tags = sorted({tag for i in ids for tag in self.provenance[self.library[i]]})
            unique = self.library[next(iter(ids))] if len(ids) == 1 else None
            meaning_tags = self.provenance[unique] if unique is not None else ()
            preferred_tag = next((t for prefix in ('PRIOR:', 'COMPOSED_XOR:',
                           'TWO_FACTOR_CONJUNCTION:', 'V6_SIMPLE:')
                           for t in meaning_tags if t.startswith(prefix)), None)
            meanings[p] = {'status': self._status[p], 'compatible_models': len(ids),
                           'inferred_effect_description': preferred_tag,
                           'requires_expanded_grammar': bool(ids and all(
                               self.library[i] not in LAW_TABLES for i in ids)),
                           'source_action_matches': [a for a in ACTIONS
                               if f'PRIOR:{a}' in tags],
                           'composed_new_family_possible': any(
                               t.startswith(('COMPOSED_XOR:', 'TWO_FACTOR_CONJUNCTION:'))
                               for t in tags),
                           'observed_input_count': len(self._seen[p]),
                           'heldaside_audits': len(self._audited[p])}
        eq = [(a, b) for a, b in combinations(PORTS, 2)
              if self._status[a] == self._status[b] == 'AUDITED_FUNCTIONAL_CONSENSUS'
              and len(self._candidates[a]) == len(self._candidates[b]) == 1
              and self.library[next(iter(self._candidates[a]))] ==
              self.library[next(iter(self._candidates[b]))]]
        return {'policy': self.policy, 'ports': meanings,
                'functionally_equivalent_port_pairs': eq,
                'calibration_actions': self.calibration_interventions,
                'audit_actions': self.audit_interventions,
                'total_action_activations': self.calibration_interventions+self.audit_interventions,
                'candidate_functions_in_library': len(self.library),
                'source_fingerprint_unchanged': self.source.fingerprint == self.source_fingerprint,
                'absolute_actuator_identity_authenticated': False,
                'state_coordinate_semantics_authenticated': False,
                'sensor_truth_authenticated': False,
                'grammar_preengineered': True,
                'raw_ordered_example_histories_saved': 0,
                'trace_sha256': self._trace.hexdigest()}
