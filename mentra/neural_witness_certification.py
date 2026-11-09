"""V18: current-task counterexample checks before publishing/reusing neural skills.

Finite 6-bit synthetic environment. Requires a supplied operand bit and a
frozen source probability; observes current-task labels from an external
teacher ONLY for states chosen before viewing those labels. The policy does
not reveal any heldout answers. No guarantee against dishonest evidence,
unsampled states, new latent factors or moving targets.
"""
from __future__ import annotations
from collections import Counter
from hashlib import sha256
import random
import torch
from .neural_capacity_reuse import (NeuralFamilyPool, TinyOperator, operator_inputs,
                                    train_expert, correct, fingerprint, MAX_STEPS)

GOOD = ('NEW_CERTIFIED_EXPERT', 'REUSED_CERTIFIED_EXPERT')


def choose_witnesses(bank, task, allowed, policy, seed, count=8):
    """Select distinct probes from reserved states, without accessing labels.

    'cells' seeks 2 witnesses for every combination of learned source sign and
    operand. 'random' simply samples 8 controls. This doesn't prove a model's
    correctness beyond the queried states. No hidden test state is allowed.
    """
    if policy not in ('cells', 'random') or type(policy) is not str:
        raise ValueError('INVALID_CERTIFICATION_POLICY')
    if type(seed) is not int or type(count) is not int or count != 8:
        raise ValueError('INVALID_WITNESS_SETUP')
    allowed=tuple(allowed)
    if len(set(allowed))!=len(allowed) or any(type(s) is not int or s not in range(64) for s in allowed):
        raise ValueError('INVALID_CANDIDATE_STATES')
    if len(allowed)<count:return ()
    if policy=='random':return tuple(random.Random(seed).sample(allowed,count))
    features=operator_inputs(bank,task)
    buckets={cell:[] for cell in ((0,0),(0,1),(1,0),(1,1))}
    for s in allowed:
        pair=(int(features[s,0]>=.5),int(features[s,1]>=.5))
        buckets[pair].append(s)
    if any(not v for v in buckets.values()):return ()
    # Every quadrant is queried at least once. Four more checks target
    # different contexts when available, but do not make a scarce quadrant
    # with only one available sample an automatic false abstention.
    chosen=[min(buckets[cell]) for cell in sorted(buckets)]
    remaining=[s for s in allowed if s not in chosen]
    while len(chosen)<count:
        pick=max(remaining, key=lambda s:(min((s^other).bit_count() for other in chosen),
                          (s^chosen[0]).bit_count(),-s))
        chosen.append(pick); remaining.remove(pick)
    return tuple(chosen)


class WitnessCertifiedPool(NeuralFamilyPool):
    """A V17 3-expert pool whose every route must pass reserved current-task labels.

    Critical order: read current-task train/validation, choose witness indices,
    then request witness labels; never query teacher before selection. A failed
    certification is refused, not silently overwritten. Immutable earlier
    experts never see old training labels or updates.
    """
    def __init__(self, *,policy='cells',max_experts=3):
        super().__init__(max_experts)
        if policy not in ('cells','random'):
            raise ValueError('INVALID_CERTIFICATION_POLICY')
        self.policy=policy
        self.witness_queries=0
        self.rejected_routes=0
        self.certification_trace=sha256(b'MENTRA_V18_WITNESS_CHECKS')

    def acquire_checked(self,bank,states,validation,available_witness_states,
                        label_provider,task,seed,cap=MAX_STEPS):
        if any(x['task']==task for x in self.hist):
            raise ValueError('DUPLICATE_SKILL')
        train=tuple(states);val=tuple(validation);reserve=tuple(available_witness_states)
        if (not train or not val or set(train)&set(val) or
            set(train+val)&set(reserve) or len(set(reserve))!=len(reserve)):
            raise ValueError('AUDIT_NOT_HELD_ASIDE')
        if not callable(label_provider):raise ValueError('LABEL_PROVIDER_REQUIRED')
        if not self.stable():raise RuntimeError('FROZEN_EXPERT_MUTATED')
        # The same 24 task labels are visible to V17 and V18.
        self.supervised_checks+=len(train)+len(val)
        probes=choose_witnesses(bank,task,reserve,self.policy,seed)
        ids=torch.tensor(probes,dtype=torch.long) if probes else None
        # Hold aside all selected positions; obtain teacher labels only after
        # a candidate passes the ordinary train/validation check.
        audit_labels=None
        def certification(model):
            nonlocal audit_labels
            if not probes:return False
            if audit_labels is None:
                audit_labels=tuple(int(x) for x in label_provider(probes,task))
                if len(audit_labels)!=len(probes) or any(x not in (0,1) for x in audit_labels):
                    raise ValueError('INVALID_WITNESS_LABELS')
                self.witness_queries+=len(probes)
                for s,y in zip(probes,audit_labels):
                    self.certification_trace.update(f'{task}|{s}|{y};'.encode())
            with torch.no_grad():
                logits=model(operator_inputs(bank,task)[ids])
                predicted=tuple(int(x) for x in logits.argmax(-1))
            return predicted==audit_labels
        for i,expert in enumerate(self.experts):
            a=correct(expert,bank,train,task);b=correct(expert,bank,val,task)
            if a[0]==a[1] and b[0]==b[1]:
                if certification(expert):
                    self.routes[task]=i
                    row={'task':task,'status':'REUSED_CERTIFIED_EXPERT','expert_index':i,
                         'optimizer_steps':0,'label_presentations':0,
                         'current_task_label_checks':len(train)+len(val),
                         'witness_labels':len(probes),'train_val_mastery':True}
                    self.hist.append(row);return row
                self.rejected_routes+=1
        if len(self.experts)>=self.limit:
            row={'task':task,'status':'CAPACITY_OR_AUDIT_ABSTAIN','expert_index':None,
                 'optimizer_steps':0,'label_presentations':0,
                 'current_task_label_checks':len(train)+len(val),
                 'witness_labels':len(probes) if audit_labels is not None else 0,
                 'train_val_mastery':False}
            self.hist.append(row);return row
        torch.manual_seed(seed+931)
        module=TinyOperator()
        meta=train_expert(module,bank,train,val,task,seed,cap=cap)
        self.train_steps+=meta['optimizer_steps']
        if not meta['mastered_train_validation']:
            status='ACQUISITION_UNMASTERED_ABSTAIN'
        elif not certification(module):
            self.rejected_routes+=1
            status='FAILED_COUNTEREXAMPLE_CERTIFICATION'
        else:status='NEW_CERTIFIED_EXPERT'
        if status==GOOD[0]:
            module.eval()
            for p in module.parameters():p.requires_grad_(False)
            self.routes[task]=len(self.experts)
            self.experts.append(module)
            self.fingerprints.append(fingerprint(module))
        row={'task':task,'status':status,'expert_index':self.routes.get(task),
             'current_task_label_checks':len(train)+len(val),
             'witness_labels':len(probes) if audit_labels is not None else 0,
             'train_val_mastery':meta['mastered_train_validation'],
             **{'optimizer_steps':meta['optimizer_steps'],
                'label_presentations':meta['label_presentations']}}
        self.hist.append(row);return row

    def report(self):
        out=super().report()
        out.update({'certification_policy':self.policy,
                    'new_task_witness_labels':self.witness_queries,
                    'certification_rejections':self.rejected_routes,
                    'witness_trace_sha256':self.certification_trace.hexdigest(),
                    'certified_routes':len(self.routes),
                    'prior_task_labels_replayed':0})
        return out
