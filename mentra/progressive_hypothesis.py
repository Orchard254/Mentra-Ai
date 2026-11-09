"""V21 bounded structural hypothesis expansion for frozen neural skill certification.

A finite learner can synthesize 3- and 4-literal exception templates from six
observed coordinates, rather than receive a teacher-specified exception mask.
No open-world theorem: a 5-literal exception or dishonest oracle can still pass.
All policies share the same 20-label query budget and heldout interface.
"""
from __future__ import annotations
from hashlib import sha256
from itertools import combinations, product
import random

BITS=6
STATES=tuple(range(1<<BITS))
POLICIES=('three_only','expanded_active','expanded_fixed','expanded_random')


def generate_clauses(arities):
    if type(arities) is not tuple or not arities or any(type(a) is not int or a not in (3,4) for a in arities) or len(set(arities))!=len(arities):
        raise ValueError('INVALID_ARITY_FAMILY')
    return tuple((sum(1<<bit for bit in bits),sum(v<<bit for v,bit in zip(values,bits)))
                 for arity in arities for bits in combinations(range(BITS),arity)
                 for values in product((0,1),repeat=arity))


def applies(state,clause):
    if type(state) is not int or state not in STATES:raise ValueError('INVALID_STATE')
    return state&clause[0]==clause[1]


class ProgressiveCertifier:
    """Version-space guard that withholds global certification if alternatives remain.

    No learner receives the hidden guard identity. The expansion policy adds
    ALL 4-literal conjunctions before evidence-based certification; this is
    syntactic, researcher-scoped candidate generation, not invention of logic.
    """
    def __init__(self, bank, pool, *, policy, seed, budget=20):
        if type(bank) not in (tuple,list) or len(bank)!=64 or any(type(v) is not int or v not in (0,1) for v in bank):
            raise ValueError('INVALID_NEURAL_BANK')
        if type(pool) not in (tuple,list) or len(set(pool))!=len(pool) or len(pool)<budget or any(type(s) is not int or s not in STATES for s in pool):
            raise ValueError('INVALID_POOL')
        if policy not in POLICIES or type(policy) is not str or type(seed) is not int or type(budget) is not int or budget!=20:
            raise ValueError('INVALID_POLICY_OR_BUDGET')
        self.bank=tuple(bank);self.pool=tuple(pool);self.policy=policy;self.seed=seed;self.budget=budget
        self.clauses=generate_clauses((3,)) if policy=='three_only' else generate_clauses((3,4))
        self.survivors=set(range(len(self.clauses)+1))
        self.seen=[]
        self.trace=sha256(b'MENTRA_V21_PROGRESSIVE_HYPOTHESES')
        self.neural_fingerprint=sha256(bytes(bank)).hexdigest()
        self._order=self._make_order()

    def _predict_hyp(self,s,h):
        return self.bank[s] ^ int(h>0 and applies(s,self.clauses[h-1]))

    def _make_order(self):
        if self.policy=='expanded_random':
            return tuple(random.Random(self.seed+381).sample(self.pool,len(self.pool)))
        if self.policy!='expanded_fixed':return ()
        # Nonadaptive max-cover of EXACTLY the same expanded candidate grammar.
        uncovered=set(range(len(self.clauses)))
        pool=set(self.pool);order=[]
        while pool:
            s=max(pool,key=lambda state:(sum(applies(state,self.clauses[i]) for i in uncovered),
                                         min(((state^t).bit_count() for t in order),default=6),-state))
            pool.remove(s);order.append(s)
            uncovered={i for i in uncovered if not applies(s,self.clauses[i])}
        return tuple(order)

    def next_query(self):
        if len(self.seen)==self.budget:return None
        used={s for s,_ in self.seen}
        if self._order:return next(s for s in self._order if s not in used)
        surviving=self.survivors;total=len(surviving)
        def score(s):
            different=sum(self._predict_hyp(s,h)!=self.bank[s] for h in surviving)
            return (2*different*(total-different),
                    min(((s^t).bit_count() for t in used),default=6),-s)
        return max((s for s in self.pool if s not in used),key=score)

    def observe(self,s,answer):
        if s!=self.next_query():raise ValueError('UNSCHEDULED_WITNESS')
        if type(answer) is not int or answer not in (0,1):raise ValueError('INVALID_LABEL')
        self.seen.append((s,answer))
        self.survivors={h for h in self.survivors if self._predict_hyp(s,h)==answer}
        self.trace.update(f'{s}:{answer};'.encode())

    def evaluate(self,ordinary_matches):
        if type(ordinary_matches) is not bool or len(self.seen)!=self.budget:raise ValueError('INCOMPLETE_EVIDENCE')
        allowed=ordinary_matches and 0 in self.survivors
        return {'globally_certified':allowed and self.survivors=={0},
                'candidate_count':len(self.clauses),'compatible_count':len(self.survivors),
                'old_model_remains_possible':0 in self.survivors,
                'empirical_acceptance':ordinary_matches and all(self.bank[s]==v for s,v in self.seen),
                'tested_arity_max':max(c[0].bit_count() for c in self.clauses),
                'labels_used':len(self.seen),'prior_task_labels_replayed':0,
                'neural_output_fingerprint':self.neural_fingerprint,
                'trace_sha256':self.trace.hexdigest()}

    def predict(self,s,ordinary_matches):
        if type(s) is not int or s not in STATES:raise ValueError('INVALID_STATE')
        if type(ordinary_matches) is not bool or len(self.seen)!=self.budget:raise ValueError('INCOMPLETE_EVIDENCE')
        if not ordinary_matches or 0 not in self.survivors:return None
        answers={self._predict_hyp(s,h) for h in self.survivors}
        return next(iter(answers)) if len(answers)==1 else None
