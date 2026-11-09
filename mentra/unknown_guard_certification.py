"""V20: discover potential rare exceptions without being given their feature coordinates.

The learner enumerates every signed three-literal conjunction over six observed
bits, NOT a teacher-supplied guard location. It cannot discover an unobserved
feature or certify an unrestricted logical rule. A fixed-cover control has the
same candidate grammar and probe budget as the adaptive controller.
"""
from __future__ import annotations
from hashlib import sha256
from itertools import combinations, product
import random

STATES=tuple(range(64))
CLAUSES=tuple((sum(1<<j for j in bits), sum(v<<j for v,j in zip(values,bits)))
              for bits in combinations(range(6),3) for values in product((0,1), repeat=3))
assert len(CLAUSES)==160 and len(set(CLAUSES))==160
POLICIES=('adaptive','fixed_cover','random','diverse')


def matches(state,clause):
    if type(state) is not int or not 0<=state<64:raise ValueError('INVALID_STATE')
    mask,target=clause
    return (state&mask)==target


def candidate(base,state,hypothesis):
    if type(base) is not int or base not in (0,1):raise ValueError('INVALID_BASE')
    if type(hypothesis) is not int or not 0<=hypothesis<=len(CLAUSES):raise ValueError('INVALID_HYPOTHESIS')
    return base^int(hypothesis!=0 and matches(state,CLAUSES[hypothesis-1]))


class UnknownGuardCertifier:
    """Finite version space: base plus 160 possible unknown-three-bit guards.

    Every policy sees the same input features and candidate version library.
    Only the adaptive arm uses previous label feedback for selecting probes;
    fixed_cover knows the same library and selects all probes in advance.
    """
    def __init__(self,predictions,allowed,*,policy,seed,budget=20):
        if type(predictions) not in (tuple,list) or len(predictions)!=64 or any(type(v) is not int or v not in (0,1) for v in predictions):
            raise ValueError('INVALID_BASE_BANK')
        if type(allowed) not in (tuple,list) or len(allowed)<budget or len(set(allowed))!=len(allowed) or any(type(x) is not int or x not in STATES for x in allowed):
            raise ValueError('INVALID_POOL')
        if type(policy) is not str or policy not in POLICIES or type(seed) is not int or type(budget) is not int or budget!=20:
            raise ValueError('INVALID_POLICY_OR_BUDGET')
        self.bank=tuple(predictions);self.allowed=tuple(allowed);self.policy=policy
        self.seed=seed;self.budget=budget
        self.survivors=set(range(len(CLAUSES)+1))
        self.observed=[];self._digest=sha256(b'MENTRA_V20_UNKNOWN_GUARD')
        self._frozen_hash=sha256(bytes(self.bank)).hexdigest()
        self._order=self._make_order()

    def _covering_order(self):
        untouched=set(range(1,len(CLAUSES)+1));order=[]
        while len(order)<len(self.allowed):
            next_state=max((s for s in self.allowed if s not in order),key=lambda s:(
                sum(matches(s,CLAUSES[h-1]) for h in untouched),
                min(((s^other).bit_count() for other in order),default=6),-s))
            order.append(next_state)
            untouched={h for h in untouched if not matches(next_state,CLAUSES[h-1])}
        return tuple(order)

    def _diverse_order(self):
        order=[min(self.allowed,key=lambda s:((s^(self.seed%64)).bit_count(),s))]
        while len(order)<len(self.allowed):
            next_state=max((s for s in self.allowed if s not in order),key=lambda s:(
                min((s^t).bit_count() for t in order),sum((s^t).bit_count() for t in order),-s))
            order.append(next_state)
        return tuple(order)

    def _make_order(self):
        if self.policy=='random':return tuple(random.Random(self.seed+251).sample(self.allowed,len(self.allowed)))
        if self.policy=='diverse':return self._diverse_order()
        if self.policy=='fixed_cover':return self._covering_order()
        return ()

    def next_query(self):
        if len(self.observed)==self.budget:return None
        used={s for s,_ in self.observed}
        if self.policy!='adaptive':return next(s for s in self._order if s not in used)
        candidates=[s for s in self.allowed if s not in used]
        hypotheses=tuple(sorted(self.survivors))
        count=len(hypotheses)
        def measure(s):
            positive=sum(candidate(self.bank[s],s,h)==1 for h in hypotheses)
            # Exact version-space split, with coverage/min-distance tie breaks.
            return (2*positive*(count-positive),min(((s^t).bit_count() for t in used),default=6),-s)
        return max(candidates,key=measure)

    def observe(self,state,answer):
        if state!=self.next_query():raise ValueError('UNSCHEDULED_QUERY')
        if type(answer) is not int or answer not in (0,1):raise ValueError('INVALID_FEEDBACK')
        self.observed.append((state,answer))
        self.survivors={h for h in self.survivors if candidate(self.bank[state],state,h)==answer}
        self._digest.update(f'{state}:{answer};'.encode())

    def selective(self,state,ordinary_match):
        if type(ordinary_match) is not bool or len(self.observed)!=self.budget:raise ValueError('INCOMPLETE_CERTIFICATION')
        if not ordinary_match or 0 not in self.survivors:return None
        if type(state) is not int or state not in STATES:raise ValueError('INVALID_STATE')
        outputs={candidate(self.bank[state],state,h) for h in self.survivors}
        return next(iter(outputs)) if len(outputs)==1 else None

    def decision(self,ordinary_match):
        if type(ordinary_match) is not bool or len(self.observed)!=self.budget:raise ValueError('INCOMPLETE_CERTIFICATION')
        return {'certified':ordinary_match and self.survivors=={0},
                'empirical_only_acceptance':ordinary_match and all(answer==self.bank[s] for s,answer in self.observed),
                'survivors':len(self.survivors),'base_still_possible':0 in self.survivors,
                'queries':len(self.observed),'queried_states':[s for s,_ in self.observed],
                'frozen_bank_sha256':self._frozen_hash,'trace_sha256':self._digest.hexdigest(),
                'raw_old_labels_replayed':0,
                'guard_feature_positions_supplied':False,
                'hypothesis_family':'all-3-literal-conjunctions-on-observed-six-bits',
                'candidate_guard_count':len(CLAUSES)}
