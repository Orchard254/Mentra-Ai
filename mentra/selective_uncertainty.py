"""V22: request-scoped, transductive uncertainty management for frozen neural skills.

Learner is shown the *inputs*, never labels, of upcoming deployment requests.
It challenges 400 researcher-enumerated 3/4-feature exceptions to a frozen
neural operator with exactly 20 current-task teacher queries. Unmodeled rules,
lying feedback, and post-verification drift remain unprotected. These methods
CERTIFY REUSE; they do not train or discover a new neural skill.
"""
from __future__ import annotations
from hashlib import sha256
import random
from .progressive_hypothesis import generate_clauses, applies, STATES

POLICIES = ('target_active', 'target_fixed', 'global_active', 'random')
CLAUSES = generate_clauses((3, 4))
# Bit 0 is unchanged neural skill; bit i+1 is the hypothesis that flips when
# exception conjunction i applies. No teacher labels, hidden guards, or outcomes.
FLIPS = tuple(sum(1 << (i + 1) for i, clause in enumerate(CLAUSES)
                  if applies(s, clause)) for s in STATES)
ALL = (1 << (len(CLAUSES) + 1)) - 1


class SelectiveUncertainty:
    """Request-weighted version space. Request inputs are visible unlabeled.

    target_fixed precomputes an equally informed hypothetical no-change
    question order before any teacher replies. target_active reranks surviving
    explanations after each answer. global_active does not use request priority.
    All methods receive the identical fixed 20 labels per task.
    """
    def __init__(self, bank, witness_pool, requests, *, policy, seed, budget=20):
        if (type(bank) not in (list, tuple) or len(bank) != 64 or
                any(type(x) is not int or x not in (0, 1) for x in bank)):
            raise ValueError('INVALID_NEURAL_BANK')
        if (type(witness_pool) not in (list, tuple) or len(witness_pool) != 40 or
                len(set(witness_pool)) != 40 or
                any(type(s) is not int or s not in STATES for s in witness_pool)):
            raise ValueError('INVALID_WITNESS_POOL')
        if (type(requests) not in (list, tuple) or len(requests) != 12 or
                len(set(requests)) != 12 or
                any(type(s) is not int or s not in STATES for s in requests) or
                set(requests) & set(witness_pool)):
            raise ValueError('INVALID_OR_OVERLAPPING_REQUESTS')
        if (type(seed) is not int or seed < 0 or type(policy) is not str or
                policy not in POLICIES or type(budget) is not int or budget != 20):
            raise ValueError('INVALID_POLICY_OR_BUDGET')
        self.bank = tuple(bank)
        self.witness_pool = tuple(witness_pool)
        self.requests = tuple(requests)
        self.policy = policy
        self.seed = seed
        self.budget = budget
        self.survivors = ALL
        self.answers: list[tuple[int, int]] = []
        self._trace = sha256(b'MENTRA_V22_REQUEST_SCOPED_CERTIFICATION')
        self._fixed_order = self._schedule_fixed() if policy in ('target_fixed', 'random') else ()
        self.neural_hash = sha256(bytes(bank)).hexdigest()

    def _schedule_fixed(self):
        if self.policy == 'random':
            return tuple(random.Random(self.seed + 9281).sample(self.witness_pool, len(self.witness_pool)))
        remaining = ALL
        schedule = []
        for _ in range(self.budget):
            options = [s for s in self.witness_pool if s not in schedule]
            choice = max(options, key=lambda s: self._score_target(s, remaining))
            schedule.append(choice)
            # For fixed baseline, only *hypothetical* no-change answers used;
            # actual teacher outcomes are never inspected to make this order.
            remaining &= ~FLIPS[choice]
        return tuple(schedule)

    def _score_target(self, state, survivors):
        removing = FLIPS[state] & survivors
        score = 0.0
        for request in self.requests:
            alternatives = FLIPS[request] & survivors
            if alternatives:
                score += (removing & alternatives).bit_count() / alternatives.bit_count()
        return (score, removing.bit_count(), -state)

    def _score_global(self, state, survivors):
        disagreeing = (FLIPS[state] & survivors).bit_count()
        total = survivors.bit_count()
        return (2 * disagreeing * (total - disagreeing), -state)

    def next_query(self):
        if len(self.answers) == self.budget:
            return None
        if self._fixed_order:
            return self._fixed_order[len(self.answers)]
        used = {s for s, _ in self.answers}
        options = (s for s in self.witness_pool if s not in used)
        score = self._score_target if self.policy == 'target_active' else self._score_global
        return max(options, key=lambda s: score(s, self.survivors))

    def observe(self, state, label):
        if self.next_query() != state:
            raise ValueError('UNSCHEDULED_OR_OVER_BUDGET_PROBE')
        if type(label) is not int or label not in (0, 1):
            raise ValueError('INVALID_TEACHER_LABEL')
        self.answers.append((state, label))
        self._trace.update(f'{state}:{label};'.encode())
        if label == self.bank[state]:
            self.survivors &= ~FLIPS[state]
        else:
            self.survivors &= FLIPS[state]

    def _ready(self, ordinary_matches):
        if type(ordinary_matches) is not bool or len(self.answers) != self.budget:
            raise ValueError('INCOMPLETE_EVIDENCE')
        return ordinary_matches and bool(self.survivors & 1)

    def predict(self, state, ordinary_matches):
        if type(state) is not int or state not in STATES:
            raise ValueError('INVALID_STATE')
        if state not in self.requests:
            raise ValueError('NOT_A_DECLARED_REQUEST')
        if not self._ready(ordinary_matches):
            return None
        # A consensus of all hypotheses INCLUDING unchanged neural hypothesis
        # is necessary for reuse. Never infer an untrained new operator here.
        return self.bank[state] if not self.survivors & FLIPS[state] else None

    def report(self, ordinary_matches):
        ready = self._ready(ordinary_matches)
        covered = sum(not (self.survivors & FLIPS[s]) for s in self.requests) if ready else 0
        return {'policy':self.policy,'questions':len(self.answers),
                'target_requests':len(self.requests),'selectively_covered':covered,
                'request_local_certified':ready and covered == len(self.requests),
                'global_reuse_certified':ready and self.survivors == 1,
                'compatible_hypotheses':self.survivors.bit_count(),
                'considered_exception_templates':len(CLAUSES),
                'old_skill_possible':bool(self.survivors & 1),
                'labels_of_deployment_requests_seen':0,
                'unlabeled_deployment_request_inputs_seen':len(self.requests),
                'old_skill_labels_replayed':0,'teacher_guard_seen':False,
                'frozen_neural_bank_sha256':self.neural_hash,
                'trace_sha256':self._trace.hexdigest()}
