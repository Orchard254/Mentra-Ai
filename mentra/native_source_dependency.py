"""V43: source-qualification and native-representation dependency audit.

Ablate the token-identity skip from V42 and enforce *validation-only* source
qualification before allowing reuse. Designed for scoped synthetic CPU research,
not general language understanding, open-world safety, or real continual learning.

No V42 source or frozen verdict is modified. Current task targets are obtained
only when fitting the finite 32-hypothesis affine learner, never when fitting
intervention features or qualifying a source. Test is read-only throughout.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import hashlib, json, math, platform, random, time
import torch
from .native_relational_chain import Sentence,RoutedMentra,tensors,learn,correct,digest,TASKS
from .factor_transfer import change
from .native_factor_sidecar import FactorSidecar,fit_sidecar,oracle_features,predicted_factors,factor_accuracy,task_laws

DEV_SEEDS = (62301,62302,62303)
FRESH_SEEDS = (62401,62402,62403,62404,62405)
SOURCE_STEPS=200
FACTOR_STEPS=300
ACTION_TRIPLETS=512
SOURCE_VAL_THRESHOLD=92  # ceil(.95 * 96)
ARMS=('gated_pretrained','ungated_pretrained','skip_only','native_only','scratch_full')


def examples(seed,part):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or part not in ('train','val','test'):
        raise ValueError('INVALID_SEED_OR_SPLIT')
    offsets=list(range(1,8));random.Random(f'MENTRA_V43_PAIRS|{seed}').shuffle(offsets)
    chosen={'train':offsets[:4],'val':offsets[4:5],'test':offsets[5:]}[part]
    directed=[(a,(a+d)%8) for d in chosen for a in range(8)]
    per={'train':8,'val':12,'test':8}[part]
    rng=random.Random(f'MENTRA_V43_ROWS|{seed}|{part}')
    result=[]
    for a,b in directed:
        candidates=[Sentence(a,b,v,voice,negative,past) for v,voice,negative,past
                    in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(candidates);result.extend(candidates[:per])
    rng.shuffle(result)
    return tuple(result)


def transitions(seed,rows,count=ACTION_TRIPLETS):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or count<16 or count%4:
        raise ValueError('INVALID_TRANSITION_REQUEST')
    rng=random.Random(f'MENTRA_V43_TRIPLETS|{seed}')
    result=[]
    for _ in range(count//4):
        s=rows[rng.randrange(len(rows))]
        for action in range(4):
            a=change(s,action)
            result.append((s.tokens(),a.tokens(),change(a,action).tokens(),action))
    rng.shuffle(result)
    return tuple(result)


def source_qualified(validation_correct,stable_mastery_step):
    """No heldout truth is allowed into the gate, and no test audit override."""
    if type(validation_correct) is not int or not 0<=validation_correct<=96:
        raise ValueError('INVALID_VALIDATION_COUNT')
    if stable_mastery_step is not None and (type(stable_mastery_step) is not int or stable_mastery_step<1):
        raise ValueError('INVALID_MASTERY_STEP')
    return validation_correct>=SOURCE_VAL_THRESHOLD and stable_mastery_step is not None


def configure_sidecar(sidecar,mode):
    """Predeclared path ablations: no privileged factor bits or row positions.

    Both variants use precisely the same intervention evidence and loss. Removing
    a path disables its gradients AND its contribution to the forward function.
    """
    if mode not in ('full','skip_only','native_only'):
        raise ValueError('UNKNOWN_ABLATION')
    if mode=='skip_only':
        # Exact bypass: no native or delta contribution to factor predictions.
        sidecar.delta.weight.requires_grad_(False)
        sidecar.position_logits.requires_grad_(False)
        sidecar.proj.requires_grad_(False)
        sidecar.native_gain.data.zero_()
        sidecar.native_gain.requires_grad_(False)
    if mode=='native_only':
        # Exact native-only: no trainable identity-only embeddings or projection.
        for p in (sidecar.skip_embedding.weight,sidecar.skip_position_logits,sidecar.skip_projection):
            p.requires_grad_(False)
        sidecar.skip_projection.data.zero_()
        sidecar.native_gain.data.fill_(1.)
        sidecar.native_gain.requires_grad_(False)
    return sidecar


def score_arm(source,seed,mode,triplets,rows,factor_steps=FACTOR_STEPS):
    sidecar=FactorSidecar(source,seed)
    configure_sidecar(sidecar,mode)
    native_before=digest(source.native.parameters())
    old_route_before=digest(source.route_params(0))
    cost=fit_sidecar(sidecar,triplets,seed,steps=factor_steps)
    if (digest(source.native.parameters())!=native_before or
        digest(source.route_params(0))!=old_route_before):
        raise AssertionError('OLD_SOURCE_MUTATED')
    factor_sets={part:predicted_factors(sidecar,torch.tensor([s.tokens() for s in batch],dtype=torch.long))
                 for part,batch in rows.items()}
    stages,laws,indices=task_laws(factor_sets,rows,seed)
    factor_audit=factor_accuracy(sidecar,rows['test'])
    # Direct count excludes shared native values, which are frozen for all arms.
    optimizer_values=cost['sidecar_optimizer_values']
    return {'decision':'ATTEMPT_REUSE','factor_fit':cost,'factor_correct_up_to_sign':factor_audit,
            'complete_chain':all(s['coverage']==128 and s['right']>=122 for s in stages),
            'new_correct':sum(s['right'] for s in stages[1:]),
            'new_covered':sum(s['coverage'] for s in stages[1:]),
            'possible_new':5*128,
            'stages':stages,
            'native_frozen':digest(source.native.parameters())==native_before,
            'old_route_frozen':digest(source.route_params(0))==old_route_before,
            'factor_optimizer_steps':cost['steps'],
            'factor_optimizer_values':optimizer_values,
            'factor_presentations':cost['presentations'],
            'task_teacher_labels':sum(s['selected_teacher_labels'] for s in stages),
            'task_rule_optimizer_steps':0,
            'old_labels_in_factor_optimizer':0,
            'teacher_true_bits_in_factor_optimizer':0,
            'extra_full_transformer_copies':0}


def study_seed(seed,source_steps=SOURCE_STEPS,factor_steps=FACTOR_STEPS):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('INVALID_SEED')
    if type(source_steps) is not int or not 1<=source_steps<=SOURCE_STEPS:
        raise ValueError('INVALID_SOURCE_BUDGET')
    if type(factor_steps) is not int or not 1<=factor_steps<=FACTOR_STEPS:
        raise ValueError('INVALID_FACTOR_BUDGET')
    torch.set_num_threads(2)
    rows={part:examples(seed,part) for part in ('train','val','test')}
    old={part:tensors(rows[part],0) for part in rows}
    source=RoutedMentra(seed);source.add_route(seed,0)
    before=time.process_time()
    mastery,_=learn(source,0,old['train'],old['val'],seed,0,source_steps,True)
    source_cpu=time.process_time()-before
    # This validation set is separate from heldout, which is audit-only.
    val_correct=correct(source,old['val'],0)
    test_correct=correct(source,old['test'],0)
    qualifies=source_qualified(val_correct,mastery)
    triplets=transitions(seed,rows['train'])
    old_native=digest(source.native.parameters());old_route=digest(source.route_params(0))
    arms={}
    ungated=score_arm(source,seed,'full',triplets,rows,factor_steps)
    arms['ungated_pretrained']=ungated
    if qualifies:
        # Same weights, evidence and training as ungated: no redundant training.
        arms['gated_pretrained']={**ungated,'source_qualification_gate':'PASS'}
    else:
        # Gate MUST stop before training a reusable child; zero scored coverage.
        arms['gated_pretrained']={'decision':'ABSTAIN_SOURCE_UNQUALIFIED',
            'source_qualification_gate':'FAIL','complete_chain':False,'new_correct':0,
            'new_covered':0,'possible_new':5*128,'factor_optimizer_steps':0,
            'factor_presentations':0,'task_teacher_labels':0,'native_frozen':True,
            'old_route_frozen':True,'old_labels_in_factor_optimizer':0,
            'extra_full_transformer_copies':0}
    arms['skip_only']=score_arm(source,seed,'skip_only',triplets,rows,factor_steps)
    arms['native_only']=score_arm(source,seed,'native_only',triplets,rows,factor_steps)
    # Source-free scratch retains the same random init style, transitions,
    # action supervision, and rule learner as pretrained full. No old source cost.
    scratch=RoutedMentra(seed);scratch.add_route(seed,0)
    arms['scratch_full']=score_arm(scratch,seed,'full',triplets,rows,factor_steps)
    if digest(source.native.parameters())!=old_native or digest(source.route_params(0))!=old_route:
        raise AssertionError('SOURCE_CHANGED')
    return {'seed':seed,'source_validation_correct':val_correct,
            'source_stable_validation_mastery':mastery,'source_qualification':qualifies,
            'source_heldout_audit_correct':test_correct,'source_heldout_possible':128,
            'source_steps':source_steps,'source_train_presentations':source_steps*32,
            'source_cpu_seconds':source_cpu,'arms':arms,'old_native_unchanged':True,
            'old_route_unchanged':True}


def study(seeds,source_steps=SOURCE_STEPS,factor_steps=FACTOR_STEPS):
    if not seeds or any(type(s) is not int or s not in DEV_SEEDS+FRESH_SEEDS for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError('INVALID_SEED_SET')
    rows=[study_seed(s,source_steps,factor_steps) for s in seeds]
    summary={}
    for arm in ARMS:
        rs=[r['arms'][arm] for r in rows]
        summary[arm]={'complete_chains':sum(bool(x['complete_chain']) for x in rs),
            'correct':sum(x['new_correct'] for x in rs),
            'covered':sum(x['new_covered'] for x in rs),
            'possible':len(seeds)*640,
            'source_gate_refusals':sum(x['decision']=='ABSTAIN_SOURCE_UNQUALIFIED' for x in rs),
            'factor_steps_in_policy':sum(x['factor_optimizer_steps'] for x in rs)}
    return {'study':'MENTRA_V43_SOURCE_QUALIFICATION_AND_NATIVE_DEPENDENCY',
            'seeds':list(seeds),'source_qualified':sum(r['source_qualification'] for r in rows),
            'records':rows,'summary':summary,
            'environment':{'python':platform.python_version(),'torch':torch.__version__},
            'limitations':['Synthetic named intervention identities and affine task-law solver',
                           'Source gate uses 96 current validation labels and a two-checkpoint mastery criterion',
                           'No extra native-copy in factor arms, but sidecar has new parameters',
                           'Matched scratch has no old-source pretraining and must be charged accordingly',
                           'Heldout is never used for gate, factor optimization, task-law fitting or seed selection']}


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('dev','fresh'),required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--source-steps',type=int,default=SOURCE_STEPS)
    p.add_argument('--factor-steps',type=int,default=FACTOR_STEPS)
    a=p.parse_args()
    data=study(DEV_SEEDS if a.phase=='dev' else FRESH_SEEDS,a.source_steps,a.factor_steps)
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'seeds':data['seeds'],'source_qualified':data['source_qualified'],
                      'summary':data['summary']},sort_keys=True))
if __name__=='__main__':main()
