"""V19 bounded rare-counterexample certification for an actually trained neural operator.

Hypothesis space is explicitly supplied: a frozen neural prediction, plus eight
alternatives that flip its output in one of eight known nuisance contexts.
This is NOT autonomous discovery of the guard variables or unrestricted proofs.

Every policy may request exactly eight teacher answers from the same reserved
candidate pool, never scoring labels before query selection. An unidentified
hypothesis is represented as uncertainty; label agreement on a few examples
alone does not license universal certification.
"""
from __future__ import annotations
from hashlib import sha256
import random

CONTEXT_BITS=(3,4,5)
GUARDS=tuple(range(8))
POLICIES=('contrastive','uniform','diverse','structured')


def guard_cell(state:int)->int:
    if type(state) is not int or not 0<=state<64:
        raise ValueError('INVALID_STATE')
    return (state >> 3) & 7


def alternative_output(frozen_prediction:int,state:int,hypothesis:int)->int:
    if type(frozen_prediction) is not int or frozen_prediction not in (0,1):
        raise ValueError('INVALID_FROZEN_PREDICTION')
    if type(hypothesis) is not int or hypothesis not in range(9):
        raise ValueError('INVALID_HYPOTHESIS')
    return frozen_prediction ^ int(hypothesis>0 and guard_cell(state)==hypothesis-1)


class RareSkillCertifier:
    """Probe all alternatives or abstain; teacher labels only at chosen states.

    The normal validation predicate uses 24 ordinary current-task examples and
    is deliberately evaluated outside the certifier. It is never assumed
    sufficient to certify a function on the entire 64-state universe.
    """
    def __init__(self,predictions,allowed,*,policy,seed,budget=8):
        if type(predictions) not in (tuple,list) or len(predictions)!=64 or any(
            type(p) is not int or p not in (0,1) for p in predictions):
            raise ValueError('INVALID_NEURAL_PREDICTION_BANK')
        if type(allowed) not in (tuple,list) or len(set(allowed))!=len(allowed) or any(
            type(s) is not int or not 0<=s<64 for s in allowed):
            raise ValueError('INVALID_RESERVED_POOL')
        if policy not in POLICIES or type(policy) is not str:
            raise ValueError('INVALID_QUERY_POLICY')
        if type(seed) is not int or type(budget) is not int or budget!=8 or len(allowed)<budget:
            raise ValueError('INVALID_BUDGET')
        self.predictions=tuple(predictions)
        self.allowed=tuple(allowed)
        self.policy=policy
        self.seed=seed
        self.budget=budget
        self.survivors=set(range(9))
        self.probes=[]
        self.teacher_matches=0
        self._trace=sha256(b'MENTRA_V19_NEURAL_RARE_SKILL_GATE')
        self._frozen_digest=sha256(bytes(self.predictions)).hexdigest()
        self._uniform_order=tuple(random.Random(seed+149).sample(self.allowed,len(self.allowed)))
        self._diverse_order=self._make_diverse_order()
        self._structured_order=self._make_structured_order()

    def _make_diverse_order(self):
        """Strong ordinary validation: max-min Hamming diverse 6-bit inputs.

        It is not allowed to see the hypothesis disagreements or teacher labels.
        """
        order=[min(self.allowed,key=lambda s:((s^(self.seed%64)).bit_count(),s))]
        remainder=set(self.allowed)-set(order)
        while remainder:
            chosen=max(remainder,key=lambda s:(
                min((s^other).bit_count() for other in order),
                sum((s^other).bit_count() for other in order),-s))
            order.append(chosen);remainder.remove(chosen)
        return tuple(order)

    def _make_structured_order(self):
        """Strong validation using known guard features, but no neural disagreements.

        A prespecified check of one state per context is a control capable of
        reproducing active discrimination when the guard family is known.
        """
        ordered=[]
        for ctx in GUARDS:
            states=sorted(s for s in self.allowed if guard_cell(s)==ctx)
            if not states:continue
            ordered.append(random.Random(self.seed+ctx*53).choice(states))
        ordered+=sorted(set(self.allowed)-set(ordered))
        return tuple(ordered)

    def next_query(self):
        if len(self.probes)>=self.budget:return None
        used={s for s,_ in self.probes}
        if self.policy=='uniform':return next(s for s in self._uniform_order if s not in used)
        if self.policy=='diverse':return next(s for s in self._diverse_order if s not in used)
        if self.policy=='structured':return next(s for s in self._structured_order if s not in used)
        options=[s for s in self.allowed if s not in used]
        # Predictive-disagreement score only; no target labels or teacher truth.
        n=len(self.survivors)
        def key(s):
            counts=[0,0]
            for h in self.survivors:
                counts[alternative_output(self.predictions[s],s,h)]+=1
            return (n*n-sum(c*c for c in counts),
                    min(((s^other).bit_count() for other in used),default=6),-s)
        return max(options,key=key)

    def observe(self,state:int,answer:int):
        expected=self.next_query()
        if state!=expected:
            raise ValueError('UNSCHEDULED_OR_DUPLICATE_QUERY')
        if type(answer) is not int or answer not in (0,1):
            raise ValueError('INVALID_TEACHER_LABEL')
        # Atomic validation preceding all state changes.
        self.probes.append((state,answer))
        self.teacher_matches+=int(answer==self.predictions[state])
        self.survivors={h for h in self.survivors if alternative_output(
            self.predictions[state],state,h)==answer}
        self._trace.update(f'{state}:{answer};'.encode())

    def selective_prediction(self,state:int,ordinary_match:bool):
        """Predict only if all surviving alternatives agree for this state."""
        if type(ordinary_match) is not bool or len(self.probes)!=self.budget:
            raise ValueError('INCOMPLETE_DECISION')
        if not ordinary_match or 0 not in self.survivors:return None
        if type(state) is not int or not 0<=state<64:raise ValueError('INVALID_STATE')
        outputs={alternative_output(self.predictions[state],state,h) for h in self.survivors}
        return next(iter(outputs)) if len(outputs)==1 else None

    def decide(self,ordinary_match:bool):
        if type(ordinary_match) is not bool or len(self.probes)!=self.budget:
            raise ValueError('INCOMPLETE_DECISION')
        baseline_consistent=0 in self.survivors
        fully_identified=self.survivors=={0}
        empirical_accepted=ordinary_match and self.teacher_matches==self.budget
        certified=ordinary_match and fully_identified
        if not ordinary_match:status='ORDINARY_VALIDATION_REJECTED'
        elif not baseline_consistent:status='OBSERVED_COUNTEREXAMPLE_REJECTED'
        elif not fully_identified:status='UNRESOLVED_ALTERNATIVES_ABSTAIN'
        else:status='CERTIFIED_UNDER_BOUNDED_HYPOTHESES'
        return {'status':status,'certified':certified,
                'empirical_accepted_without_consensus':empirical_accepted,
                'surviving_hypotheses':sorted(self.survivors),
                'surviving_count':len(self.survivors),
                'probe_states':[s for s,_ in self.probes],
                'probe_contexts':[guard_cell(s) for s,_ in self.probes],
                'teacher_label_queries':len(self.probes),
                'neural_fingerprint':self._frozen_digest,
                'raw_old_training_examples_replayed':0,
                'new_task_labels_retained':len(self.probes),
                'trace_sha256':self._trace.hexdigest()}
