"""CPU-only active functional semantic repair, without hidden physical identities.

Searches every permutation of eight anonymous actions against two or more frozen
concepts. It asks only for the answers needed to distinguish relevant
interpretations, rather than asking a fixed 16 isolated-action questions.

This is a finite synthetic, teacher-assisted identification task, NOT generic
semantic learning. New-room labels are explicitly counted. The learner never
imports teacher laws, training examples, or ground-truth action mappings.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, permutations
import json

import numpy as np

N_ACTIONS = 8
DOMAIN = 1 << N_ACTIONS
MAX_LABELS = 16


def bits(mask: int) -> tuple[bool, ...]:
    if type(mask) is not int or not 0 <= mask < DOMAIN:
        raise ValueError('INVALID_OBSERVED_ACTION_MASK')
    return tuple(bool(mask & (1 << (7 - i))) for i in range(N_ACTIONS))


def action_mask(indices) -> int:
    output = 0
    for i in indices:
        if type(i) is not int or not 0 <= i < N_ACTIONS:
            raise ValueError('INVALID_ACTION_INDEX')
        output |= 1 << (7-i)
    return output


def public_probe_pool() -> tuple[int, ...]:
    """Predeclared, outcome-independent 48-action-set pool.

    8 singletons + all 28 pairs + 12 SHA-ranked triples. The pool depends on
    neither seed, teacher outputs, hidden action mapping, nor evaluation data.
    """
    singles = [action_mask(x) for x in combinations(range(N_ACTIONS), 1)]
    pairs = [action_mask(x) for x in combinations(range(N_ACTIONS), 2)]
    triples = sorted((action_mask(x) for x in combinations(range(N_ACTIONS), 3)),
        key=lambda m: sha256(f'MENTRA_ACTIVE_PROBES_V1|{m}'.encode()).digest())[:12]
    pool = tuple(sorted(set(singles+pairs+triples)))
    if len(pool) != 48 or any(m == 0 for m in pool):
        raise AssertionError('BAD_FIXED_PROBE_POOL')
    return pool


@dataclass(frozen=True)
class Query:
    mask: int
    concept_index: int
    possible_true: int
    possible_false: int


class ActiveSemanticProbeRepair:
    """Adaptive version space over 8! bijective new->old action maps.

    All mapping hypotheses have a uniform *working* weight; this is a
    consistency set rather than a calibrated Bayesian posterior. Every query
    returns a trusted Boolean concept label. The current model is explicitly
    no-gradient, fixed-domain, and never receives canonical physical IDs.
    """

    def __init__(self, concepts: tuple, pool: tuple[int, ...] | None = None):
        if not isinstance(concepts, tuple) or not 1 <= len(concepts) <= 4:
            raise ValueError('FROZEN_CONCEPTS_REQUIRED')
        if any(not hasattr(c, 'predict') or not hasattr(c, 'fingerprint') or
               not hasattr(c, 'verify_unchanged') or len(c.features) != N_ACTIONS
               for c in concepts):
            raise ValueError('INVALID_FROZEN_CONCEPT')
        self._concepts = concepts
        self._fingerprints = tuple(c.fingerprint for c in concepts)
        self._pool = public_probe_pool() if pool is None else pool
        if (not isinstance(self._pool, tuple) or len(set(self._pool)) != len(self._pool)
                or not self._pool or any(type(m) is not int or not 0 < m < DOMAIN for m in self._pool)):
            raise ValueError('INVALID_PROBE_POOL')
        self._perms = np.asarray(tuple(permutations(range(N_ACTIONS))), dtype=np.uint8)
        # All 256 frozen predictions are hypotheses, not observed examples.
        self._table = np.asarray([
            [concept.predict(bits(mask)) for mask in range(DOMAIN)]
            for concept in concepts], dtype=np.bool_)
        if any(type(c.predict(bits(0))) is not bool for c in concepts):
            raise ValueError('UNSUPPORTED_CONCEPT_PREDICTIONS')
        self._version = np.arange(len(self._perms), dtype=np.int32)
        self._queries = tuple((mask, c) for mask in self._pool for c in range(len(concepts)))
        self._precomputed = np.asarray([
            self._table[c, self._indices(self._perms, mask)]
            for mask, c in self._queries], dtype=np.bool_)
        # Only probe IDs persist temporarily, not their trusted answers.
        self._seen: set[tuple[int,int]] = set()
        self._trace = sha256(b'MENTRA_ACTIVE_PROBES_V1')
        self._audited: set[tuple[int,int]] = set()
        self._audit_failed = False
        self._invalid = False
        self._conflicted = False
        self._last_status = 'NEEDS_INFORMATION'

    def _verify(self) -> None:
        if self._fingerprints != tuple(c.fingerprint for c in self._concepts):
            self._invalid = True
            raise RuntimeError('FROZEN_SOURCE_FINGERPRINT_CHANGED')
        for c in self._concepts:
            c.verify_unchanged()

    @staticmethod
    def _indices(perms: np.ndarray, mask: int) -> np.ndarray:
        selected = [i for i in range(N_ACTIONS) if mask & (1 << (7 - i))]
        out = np.zeros(len(perms), dtype=np.uint16)
        for i in selected:
            out |= (1 << (7 - perms[:,i])).astype(np.uint16)
        return out

    def verified(self) -> bool:
        """All remaining interpretations must agree on ALL 256 possible states.

        This never looks at teacher test labels, evaluation examples or hidden
        physical assignments. It certifies functional output equivalence for
        this frozen concept portfolio only; not a unique physical identity.
        """
        self._verify()
        if self._invalid or self._conflicted or self._audit_failed or len(self._version) == 0:
            return False
        if len(self._version) == 1:
            return True
        perms = self._perms[self._version]
        for mask in range(DOMAIN):
            mapped = self._indices(perms, mask)
            for table in self._table:
                values = table[mapped]
                if np.any(values != values[0]):
                    return False
        return True

    def next_question(self) -> Query | None:
        self._verify()
        if self._invalid or self._conflicted or self._audit_failed or self.verified():
            self._last_status = ('VERIFIED_FOR_FROZEN_CONCEPTS' if self.verified()
                                 else 'CONTRADICTION')
            return None
        if len(self._seen) >= MAX_LABELS:
            self._last_status = 'BUDGET_EXHAUSTED'
            return None
        best = None
        for idx, (mask, concept) in enumerate(self._queries):
            if (mask, concept) in self._seen:
                continue
            yes = int(self._precomputed[idx, self._version].sum())
            no = len(self._version) - yes
            if not min(yes,no):
                continue
            # All observations cost one trusted concept label; prefer maximum
            # worst-case reduction; tie-break by fewer action interventions.
            key = (-min(yes,no), mask.bit_count(), mask, concept)
            if best is None or key < best[0]:
                best = (key, Query(mask, concept, yes, no))
        if best is None:
            self._last_status = 'UNIDENTIFIABLE_WITH_AVAILABLE_PROBES'
            return None
        self._last_status = 'QUESTION_AVAILABLE'
        return best[1]

    def observe(self, question: Query, answer: bool) -> None:
        self._verify()
        if not isinstance(question, Query) or type(answer) is not bool:
            raise ValueError('TRUSTED_BOOLEAN_PROBE_REQUIRED')
        if (question.mask,question.concept_index) in self._seen:
            raise ValueError('DUPLICATE_PROBE')
        if self._invalid or self._conflicted:
            raise RuntimeError('INVALIDATED_VERSION_SPACE')
        if len(self._seen) >= MAX_LABELS:
            raise RuntimeError('PROBE_BUDGET_EXCEEDED')
        if (question.mask,question.concept_index) not in self._queries:
            raise ValueError('PROBE_OUTSIDE_PUBLIC_POOL')
        idx = self._queries.index((question.mask,question.concept_index))
        # Reject stale or fabricated questions: only the next scheduled query
        # can be answered, not a post-hoc selected teacher-label sequence.
        expected = self.next_question()
        if expected != question:
            raise ValueError('NOT_THE_NEXT_ACTIVE_QUESTION')
        surviving = self._precomputed[idx, self._version] == answer
        self._version = self._version[surviving]
        self._seen.add((question.mask,question.concept_index))
        self._trace.update(f'{question.mask}|{question.concept_index}|{int(answer)};'.encode())
        if not len(self._version):
            self._conflicted = True
            self._last_status = 'CONTRADICTION'
        else:
            self._last_status = 'UPDATED'

    def predict(self, observed_features: tuple[bool, ...], concept_index: int) -> bool | None:
        self._verify()
        if (not isinstance(observed_features, tuple) or len(observed_features) != N_ACTIONS
                or any(type(x) is not bool for x in observed_features)
                or type(concept_index) is not int
                or not 0 <= concept_index < len(self._concepts)):
            raise ValueError('INVALID_FEATURES_OR_CONCEPT')
        if self._invalid or self._conflicted or self._audit_failed or not len(self._version):
            return None
        mask=action_mask(i for i,v in enumerate(observed_features) if v)
        output=self._table[concept_index,self._indices(self._perms[self._version],mask)]
        if np.any(output!=output[0]):
            return None
        return bool(output[0])

    def report(self) -> dict:
        self._verify()
        return {'status': 'CONTRADICTION' if self._conflicted or self._audit_failed else
                'VERIFIED_FOR_FROZEN_CONCEPTS' if self.verified() else self._last_status,
                'remaining_action_mappings':len(self._version),
                'trusted_concept_labels_used':len(self._seen),
                'intervention_actions_used':sum(m.bit_count() for m,_ in self._seen),
                'whole_domain_functionally_equivalent':self.verified(),
                'training_example_rows_saved':0,
                'transient_queried_probe_ids':len(self._seen),
                'previous_probe_answers_saved':0,
                'audit_labels_used':len(self._audited),
                'independent_audit_passed':len(self._audited)==2 and not self._audit_failed,
                'source_concepts_modified':False,
                'scope':'FROZEN_PORTFOLIO_SYNTHETIC_FINITE_DOMAIN'}

    def transcript_digest(self) -> str:
        self._verify()
        return self._trace.hexdigest()

    def audit_questions(self) -> tuple[tuple[int,int], ...]:
        '''Two prespecified unqueried teacher checks, one per concept.

        Never chosen using held-out test labels. These consume TWO additional
        trusted concept labels and can falsify an apparently certified mapping.
        '''
        self._verify()
        if not self.verified() or len(self._concepts)<2:
            return ()
        remaining=[]
        for c in range(2):
            options=[mask for mask in self._pool if (mask,c) not in self._seen]
            if not options:return ()
            chosen=min(options,key=lambda m:sha256(f'MENTRA_ACTIVE_AUDIT_V1|{c}|{m}'.encode()).digest())
            remaining.append((chosen,c))
        return tuple(remaining)

    def audit_observe(self, mask:int, concept_index:int, truth:bool) -> bool:
        self._verify()
        if type(truth) is not bool or not self.verified():
            raise ValueError('ONLY_VERIFIED_MODELS_CAN_BE_AUDITED')
        questions=self.audit_questions()
        if (mask,concept_index) not in questions or (mask,concept_index) in self._audited:
            raise ValueError('UNSCHEDULED_OR_DUPLICATE_AUDIT_PROBE')
        prediction=self.predict(bits(mask),concept_index)
        if prediction is not truth:
            self._audit_failed=True
            self._conflicted=True
            self._version=np.empty(0,dtype=np.int32)
            self._last_status='INDEPENDENT_AUDIT_CONTRADICTION'
            return False
        self._audited.add((mask,concept_index))
        return True
