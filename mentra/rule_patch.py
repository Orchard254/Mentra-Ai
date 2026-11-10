"""V24 exploratory: bounded online correction of a frozen neural operator.

No new neural weights; a separate concept hypothesis can be learned from current
labels when the old operator fails. This is a finite *research grammar*, not
open-world discovery. Observed label rows are not stored; only survivor bits,
a 64-bit used-state mask, counters and evidence hash persist in memory.
"""
from __future__ import annotations
from hashlib import sha256
import random
from .blind_reuse import STATES, CLAUSES, FLIPS, ALL, _bit

POLICIES=('patch_active','patch_fixed','patch_random')


class OnlineRulePatch:
    """Inductive version-space learner over old frozen output + one exception.

    No request preview and no raw labeled examples stored after updates.
    External teacher validation is still vulnerable to coordinated dishonesty,
    and a new unknown rule can masquerade as an enumerated rule.
    """
    def __init__(self,bank,ordinary,witness_pool,*,policy,seed,budget=20):
        if type(bank) not in (tuple,list) or len(bank)!=64 or any(not _bit(v) for v in bank):
            raise ValueError('INVALID_BANK')
        if type(ordinary) not in (tuple,list) or len(ordinary)!=12 or any(
                type(row) not in (tuple,list) or len(row)!=2 or
                type(row[0]) is not int or row[0] not in STATES or not _bit(row[1])
                for row in ordinary):
            raise ValueError('INVALID_ORDINARY')
        ordinary_states=[s for s,_ in ordinary]
        if len(set(ordinary_states))!=12:
            raise ValueError('DUPLICATE_ORDINARY')
        if (type(witness_pool) not in (tuple,list) or len(witness_pool)!=40 or
                any(type(s) is not int or s not in STATES for s in witness_pool) or
                len(set(witness_pool))!=40 or set(witness_pool)&set(ordinary_states)):
            raise ValueError('INVALID_POOL')
        if policy not in POLICIES or type(policy) is not str or type(seed) is not int or seed < 0 or type(budget) is not int or budget!=20:
            raise ValueError('INVALID_POLICY_BUDGET')
        self.bank=tuple(bank)
        self.pool=tuple(witness_pool)
        self.policy=policy
        self.seed=seed
        self.budget=budget
        self.survivors=ALL
        self.used_mask=0
        self.witness_count=0
        self.confirmed_disagreements=0
        self.ordinary_count=12
        self.invalidated=False
        self.digest=sha256(b'MENTRA_V24_ONLINE_PATCH')
        self.bank_sha256=sha256(bytes(bank)).hexdigest()
        for s,v in ordinary:
            self._consume(s,v)
        self._order=self._fixed_order() if policy!='patch_active' else ()

    def _consume(self,s,v):
        if self.used_mask&(1<<s):
            raise ValueError('DUPLICATE_EVIDENCE')
        self.used_mask|=1<<s
        if v != self.bank[s]:
            self.confirmed_disagreements += 1
        self.survivors &= (~FLIPS[s] if v==self.bank[s] else FLIPS[s])
        self.digest.update(f'{s}:{v};'.encode())

    @staticmethod
    def _score(s,remaining):
        n=remaining.bit_count()
        diff=(FLIPS[s]&remaining).bit_count()
        return (2*diff*(n-diff),-s)

    def _fixed_order(self):
        if self.policy=='patch_random':
            return tuple(random.Random(self.seed+2401).sample(self.pool,self.budget))
        remaining=self.survivors
        schedule=[]
        for _ in range(self.budget):
            s=max((t for t in self.pool if t not in schedule),key=lambda t:self._score(t,remaining))
            schedule.append(s)
            remaining&=~FLIPS[s]  # hypothetical no change; not actual feedback
        return tuple(schedule)

    def next_query(self):
        if self.invalidated or self.witness_count>=self.budget:
            return None
        if self._order:
            return self._order[self.witness_count]
        return max((s for s in self.pool if not self.used_mask&(1<<s)),
                   key=lambda s:self._score(s,self.survivors))

    def observe(self,s,v):
        if self.next_query()!=s:
            raise ValueError('INVALID_WITNESS_ORDER')
        if not _bit(v):
            raise ValueError('INVALID_WITNESS_LABEL')
        self._consume(s,v)
        self.witness_count+=1

    def predict(self,s):
        if type(s) is not int or s not in STATES:
            raise ValueError('INVALID_UNSEEN_INPUT')
        if self.witness_count!=self.budget:
            raise ValueError('INCOMPLETE_EVIDENCE')
        if self.used_mask & (1<<s):
            raise ValueError('OBSERVED_INPUT_NOT_HELDOUT')
        if self.invalidated or not self.survivors:
            return None
        # A single bad witness must not become a new skill. Require at least
        # three distinct contradictory states before trusting a correction.
        # This reduces utility for rare true rules and is NOT a truth guarantee.
        if self.confirmed_disagreements in (1,2):
            return None
        flips=self.survivors&FLIPS[s]
        unflipped=self.survivors&~FLIPS[s]
        if flips and unflipped:
            return None
        return self.bank[s]^int(bool(flips))

    def invalidate(self):
        self.invalidated=True
        self.digest.update(b'EXTERNAL_INVALIDATION;')

    def report(self):
        if self.witness_count!=self.budget:
            raise ValueError('INCOMPLETE_EVIDENCE')
        return {'policy':self.policy,'ordinary_labels':self.ordinary_count,
                'witness_labels':self.witness_count,'observed_state_mask_bits':self.used_mask.bit_count(),
                'retained_labeled_rows':0,'retained_raw_example_history':False,
                'future_request_input_preview':0,'finite_candidate_count':1+len(CLAUSES),
                'remaining_hypotheses':self.survivors.bit_count(),
                'distinct_counterexamples':self.confirmed_disagreements,
                'minimum_counterexamples_for_patch':3,
                'old_operator_still_consistent':bool(self.survivors&1),
                'unique_revised_concept':self.survivors.bit_count()==1 and not bool(self.survivors&1),
                'actionable_revised_concept':self.survivors.bit_count()==1 and not bool(self.survivors&1) and self.confirmed_disagreements>=3,
                'unknown_family_conflict':self.survivors==0,
                'externally_invalidated':self.invalidated,
                'frozen_bank_sha256':self.bank_sha256,
                'evidence_sha256':self.digest.hexdigest()}
