"""V45: causal-contrast *diagnostic*, not proof of independent module function.

One group at a time of pretrained AGENT native weights transplanted into an
otherwise identical original-initialization model, with reverse ablations.
The old model stays immutable; every factor arm learns from identical,
correctly involutive, action-labelled training transitions and teacher labels.
No token-ID skip, explicit factor positions or true factor bits in gradients.
"""
from __future__ import annotations
import copy, hashlib, json, math, platform, time, random
from itertools import product
from pathlib import Path
import torch
from .native_relational_chain import RoutedMentra, Sentence, learn, correct, tensors, digest
from .native_lora_factors import (
    toggle_involution, NativeAttentionLoRAFactors, fit_factor,
    predicted_factors, factor_accuracy, task_laws,
)

DEV_SEEDS=(64501,64502,64503)
FRESH_SEEDS=(64601,64602,64603,64604,64605)
GROUPS=("embeddings", "attention", "mlp", "final_norm")
ARMS=("source", "scratch", "scratch_with_embeddings", "scratch_with_attention",
      "scratch_with_mlp", "scratch_with_final_norm", "source_reset_embeddings",
      "source_reset_attention", "source_reset_mlp", "source_reset_final_norm")
SOURCE_STEPS=200
FACTOR_STEPS=300


def examples(seed,part):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or part not in ('train','val','test'):
        raise ValueError('INVALID_SPLIT')
    offs=list(range(1,8));random.Random(f'V45_PAIRS|{seed}').shuffle(offs)
    chosen={'train':offs[:4],'val':offs[4:5],'test':offs[5:]}[part]
    directed=[(a,(a+d)%8) for d in chosen for a in range(8)]
    count={'train':8,'val':12,'test':8}[part]
    rng=random.Random(f'V45_ROWS|{seed}|{part}')
    out=[]
    for a,b in directed:
        opts=[Sentence(a,b,v,vo,neg,past) for v,vo,neg,past in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(opts);out.extend(opts[:count])
    rng.shuffle(out)
    return tuple(out)


def triplets(seed,train_rows,count=512):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or count%4 or count<16:
        raise ValueError('INVALID_INTERVENTIONS')
    rng=random.Random(f'V45_ACTION_TRIPLETS|{seed}')
    out=[]
    for _ in range(count//4):
        row=train_rows[rng.randrange(len(train_rows))]
        for action in range(4):
            changed=toggle_involution(row,action)
            restored=toggle_involution(changed,action)
            if restored!=row:raise AssertionError('NON_INVOLUTIVE_INTERVENTION')
            out.append((row.tokens(),changed.tokens(),restored.tokens(),action))
    rng.shuffle(out)
    return tuple(out)


def get_group(native,group):
    if group=="embeddings":return (native.token_embedding,native.position_embedding)
    if group=="attention":return (native.blocks[0].ln1,native.blocks[0].attn)
    if group=="mlp":return (native.blocks[0].ln2,native.blocks[0].mlp)
    if group=="final_norm":return (native.final_norm,)
    raise ValueError("UNKNOWN_WEIGHT_GROUP")


def copy_native_group(target,donor,group):
    """State dictionary replacement, without modifying donor or extra model layers."""
    if group not in GROUPS:raise ValueError("UNKNOWN_WEIGHT_GROUP")
    for dst,src in zip(get_group(target.native,group),get_group(donor.native,group)):
        dst.load_state_dict(src.state_dict())
    return target


def group_digest(model,group):
    return digest(p for m in get_group(model.native,group) for p in m.parameters())


def make_arm_model(source,initial,arm):
    if arm not in ARMS:raise ValueError("INVALID_ARM")
    if arm in ("source","scratch"):
        return copy.deepcopy(source if arm=="source" else initial)
    if arm.startswith("scratch_with_"):
        group=arm[len("scratch_with_"):]
        return copy_native_group(copy.deepcopy(initial),source,group)
    group=arm[len("source_reset_"):]
    return copy_native_group(copy.deepcopy(source),initial,group)


def exact_model_difference(source,initial):
    return {group:{"source_sha256":group_digest(source,group),
                   "initial_sha256":group_digest(initial,group),
                   "changed_by_source_training":group_digest(source,group)!=group_digest(initial,group),
                   "parameter_values":sum(p.numel() for m in get_group(source.native,group) for p in m.parameters())}
            for group in GROUPS}


def score_factor_arm(base,seed,arm,transitions,rows,factor_steps):
    factor=NativeAttentionLoRAFactors(base,seed,rank=4)
    native_hash=digest(base.native.parameters())
    route_hash=digest(base.route_params(0))
    cost=fit_factor(factor,transitions,seed,factor_steps)
    if native_hash!=digest(base.native.parameters()) or route_hash!=digest(base.route_params(0)):
        raise AssertionError("FACTOR_CHANGED_FROZEN_BASE")
    fs={part:predicted_factors(factor,torch.tensor([r.tokens() for r in batch],dtype=torch.long))
        for part,batch in rows.items()}
    stages,_,_=task_laws(fs,rows,seed)
    audit=factor_accuracy(factor,rows['test'])
    return {"arm":arm,"complete_chain":all(s['coverage']==128 and s['right']>=122 for s in stages),
            "new_correct":sum(s['right'] for s in stages[1:]),
            "new_covered":sum(s['coverage'] for s in stages[1:]),
            "possible_new":640,"factor_accuracy_up_to_sign":audit,
            "stages":stages,"factor_cost":cost,
            "optimizer_slots":factor.trainable_values(),
            "old_source_training_used_for_this_arm":arm!="scratch",
            "no_old_labels_in_new_gradients":True,"frozen_base_intact":True,
            "old_task_model_shared":False,"token_id_shortcut":False}


def study_seed(seed,source_steps=SOURCE_STEPS,factor_steps=FACTOR_STEPS,arms=ARMS):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError("UNREGISTERED_SEED")
    if type(source_steps) is not int or not 1<=source_steps<=SOURCE_STEPS:raise ValueError("INVALID_SOURCE_STEPS")
    if type(factor_steps) is not int or not 1<=factor_steps<=FACTOR_STEPS:raise ValueError("INVALID_FACTOR_STEPS")
    if not arms or any(a not in ARMS for a in arms) or len(set(arms))!=len(arms):raise ValueError("INVALID_ARM_SET")
    torch.set_num_threads(2)
    rows={part:examples(seed,part) for part in ("train","val","test")}
    old={part:tensors(rows[part],0) for part in rows}
    initial=RoutedMentra(seed);initial.add_route(seed,0)
    source=copy.deepcopy(initial)
    old_init=digest(initial.native.parameters())
    first,source_parameters=learn(source,0,old['train'],old['val'],seed,0,source_steps,True)
    v=correct(source,old['val'],0)
    heldout=correct(source,old['test'],0)  # Audit only, never gate or optimization
    qualified=v>=92 and first is not None
    before_source=digest(source.native.parameters())
    before_route=digest(source.route_params(0))
    changed=exact_model_difference(source,initial)
    interventions=triplets(seed,rows['train'])
    for row in interventions:
        if row[0]!=row[2]:raise AssertionError("NON_INVOLUTIVE_INTERVENTION")
    outcome={}
    for arm in arms:
        base=make_arm_model(source,initial,arm)
        outcome[arm]=score_factor_arm(base,seed,arm,interventions,rows,factor_steps)
    if digest(source.native.parameters())!=before_source or digest(source.route_params(0))!=before_route:
        raise AssertionError("SAVED_SOURCE_CHANGED")
    if digest(initial.native.parameters())!=old_init:
        raise AssertionError("SCRATCH_INITIALIZATION_CHANGED")
    return {"seed":seed,"source_qualified":qualified,"source_stable_val_mastery":first,
            "source_val_correct":v,"source_heldout_audit_correct":heldout,
            "source_steps":source_steps,"source_presentations":32*source_steps,
            "group_changes":changed,"runs":outcome,
            "source_native_digest_unchanged":True,"source_route_digest_unchanged":True}


def study(seeds,source_steps=SOURCE_STEPS,factor_steps=FACTOR_STEPS,arms=ARMS):
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):raise ValueError("INVALID_SEED_SET")
    records=[study_seed(seed,source_steps,factor_steps,arms) for seed in seeds]
    summary={a:{"complete_chains":sum(int(r['runs'][a]['complete_chain']) for r in records),
                "correct":sum(r['runs'][a]['new_correct'] for r in records),
                "covered":sum(r['runs'][a]['new_covered'] for r in records),
                "possible":640*len(records),"factor_steps_total":factor_steps*len(records)} for a in arms}
    return {"study":"V45_PRETRAINED_WEIGHT_GROUP_TRANSPLANT_DIAGNOSTIC",
            "seeds":list(seeds),"arms":list(arms),"records":records,"summary":summary,
            "qualified_sources":sum(int(r['source_qualified']) for r in records),
            "source_steps":source_steps,"factor_steps_per_arm":factor_steps,
            "environment":{"torch":torch.__version__,"python":platform.python_version()},
            "limitations":["One-group weight transplants break learned co-adaptation; not a uniquely identified causal mechanism",
                           "No new learnable token-ID shortcut, but frozen native embedding tokens are available",
                           "Intervention actions are named, the downstream affine rule solver is hand-designed",
                           "Scores are conditional on coverage; withheld outputs are not correct answers",
                           "Old model preserved by frozen route isolation, not simultaneous shared plasticity"]}


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['dev','fresh'],required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--source-steps',type=int,default=SOURCE_STEPS)
    p.add_argument('--factor-steps',type=int,default=FACTOR_STEPS)
    p.add_argument('--arms',nargs='*',choices=ARMS,default=list(ARMS))
    a=p.parse_args()
    report=study(DEV_SEEDS if a.phase=='dev' else FRESH_SEEDS,a.source_steps,a.factor_steps,tuple(a.arms))
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print(json.dumps(report['summary'],sort_keys=True))
if __name__=='__main__':main()
