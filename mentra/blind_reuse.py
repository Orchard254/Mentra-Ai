"""V23 research-only blind, inductive certification of a frozen neural skill.

Unlike V22, no future request coordinates are given to the learner. An ordinary
set and independently selected witness pool are the only inputs. The candidate
family remains finite: unchanged plus 400 pre-engineered 3/4-literal flips.
No claim of truth under deceptive feedback, distribution shift, or unknown rules.
This module never trains or mutates the bank of neural predictions.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations, product
import random

STATES = tuple(range(64))
POLICIES = ('blind_active', 'blind_fixed', 'blind_random')
CLAUSES = tuple((sum(1 << bit for bit in positions),
                 sum(value << bit for value, bit in zip(values, positions)))
                for arity in (3, 4)
                for positions in combinations(range(6), arity)
                for values in product((0, 1), repeat=arity))
FLIPS = tuple(sum(1 << (i + 1) for i, (mask, value) in enumerate(CLAUSES)
                  if state & mask == value) for state in STATES)
ALL = (1 << (len(CLAUSES) + 1)) - 1


def _bit(x: object) -> bool:
    return type(x) is int and x in (0, 1)


class BlindReuse:
    """Streaming, finite version-space guard without deployment-request previews.

    Twelve ordinary labels and twenty distinct witness labels form the evidence.
    When feedback falsifies the frozen expert or all proposed hypotheses, it
    refuses to reuse; it never trains a substitute skill. An external drift
    signal can invalidate earlier evidence but is not detected automatically.
    """

    def __init__(self, bank, ordinary, witness_pool, *, policy, seed, budget=20):
        if type(bank) not in (tuple, list) or len(bank) != 64 or not all(map(_bit, bank)):
            raise ValueError('INVALID_NEURAL_BANK')
        if type(ordinary) not in (tuple, list) or len(ordinary) != 12 or any(
                type(item) not in (tuple, list) or len(item) != 2 or
                type(item[0]) is not int or item[0] not in STATES or not _bit(item[1])
                for item in ordinary):
            raise ValueError('INVALID_ORDINARY_EVIDENCE')
        seen = [item[0] for item in ordinary]
        if len(set(seen)) != 12:
            raise ValueError('DUPLICATE_ORDINARY_INPUT')
        if (type(witness_pool) not in (tuple, list) or len(witness_pool) != 40 or
                any(type(s) is not int or s not in STATES for s in witness_pool) or
                len(set(witness_pool)) != 40 or set(seen) & set(witness_pool)):
            raise ValueError('INVALID_WITNESS_POOL')
        if (type(policy) is not str or policy not in POLICIES or
                type(seed) is not int or seed < 0 or type(budget) is not int or
                budget != 20):
            raise ValueError('INVALID_POLICY_OR_BUDGET')
        self.bank = tuple(bank)
        self.ordinary = tuple((int(s), int(v)) for s, v in ordinary)
        self.pool = tuple(witness_pool)
        self.policy = policy
        self.seed = seed
        self.budget = budget
        self.survivors = ALL
        self.answers = []
        self.invalidated = False
        self.bank_sha256 = sha256(bytes(bank)).hexdigest()
        self._trace = sha256(b'MENTRA_V23_BLIND_REUSE')
        for s, answer in self.ordinary:
            self._condition(s, answer)
            self._trace.update(f'O:{s}:{answer};'.encode())
        self._schedule = self._fixed_schedule() if policy != 'blind_active' else ()

    def _condition(self, state, label):
        if label == self.bank[state]:
            self.survivors &= ~FLIPS[state]
        else:
            self.survivors &= FLIPS[state]

    def _score(self, state, remaining):
        disagreeing = (remaining & FLIPS[state]).bit_count()
        total = remaining.bit_count()
        return (2 * disagreeing * (total - disagreeing), -state)

    def _fixed_schedule(self):
        if self.policy == 'blind_random':
            return tuple(random.Random(self.seed + 2301).sample(self.pool, self.budget))
        remaining = self.survivors
        order = []
        for _ in range(self.budget):
            s = max((x for x in self.pool if x not in order),
                    key=lambda x: self._score(x, remaining))
            order.append(s)
            # Hypothetical *unchanged* evidence, never actual future labels.
            remaining &= ~FLIPS[s]
        return tuple(order)

    def next_query(self):
        if self.invalidated or len(self.answers) == self.budget:
            return None
        if self._schedule:
            return self._schedule[len(self.answers)]
        used = {s for s, _ in self.answers}
        return max((x for x in self.pool if x not in used),
                   key=lambda x: self._score(x, self.survivors))

    def observe(self, state, label):
        if self.next_query() is None or state != self.next_query():
            raise ValueError('UNSCHEDULED_OR_STALE_PROBE')
        if not _bit(label):
            raise ValueError('INVALID_TEACHER_LABEL')
        self.answers.append((state, label))
        self._condition(state, label)
        self._trace.update(f'W:{state}:{label};'.encode())

    def invalidate(self):
        """Explicit signal only; cannot detect a shift without new evidence."""
        self.invalidated = True
        self._trace.update(b'EXTERNALLY_INVALIDATED;')

    def predict(self, state):
        if type(state) is not int or state not in STATES:
            raise ValueError('INVALID_REQUEST_STATE')
        if len(self.answers) != self.budget:
            raise ValueError('INCOMPLETE_EVIDENCE')
        if state in {s for s, _ in self.ordinary} or state in {s for s, _ in self.answers}:
            raise ValueError('NOT_AN_UNSEEN_REQUEST')
        if self.invalidated or not (self.survivors & 1):
            return None
        return self.bank[state] if not (self.survivors & FLIPS[state]) else None

    def report(self):
        if len(self.answers) != self.budget:
            raise ValueError('INCOMPLETE_EVIDENCE')
        return {'policy': self.policy, 'ordinary_labels':len(self.ordinary),
                'witness_labels':len(self.answers), 'future_request_inputs_seen_prequery':0,
                'witness_pool_provenance_verified':False,
                'hypotheses':len(CLAUSES)+1,
                'compatible_hypotheses':self.survivors.bit_count(),
                'old_skill_possible':bool(self.survivors & 1),
                'hypothesis_family_conflict':self.survivors == 0,
                'externally_invalidated':self.invalidated,
                'old_examples_replayed':0,
                'frozen_neural_bank_sha256':self.bank_sha256,
                'evidence_trace_sha256':self._trace.hexdigest()}
