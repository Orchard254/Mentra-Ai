"""Exploratory native MentraLM sequential actor->recipient learning on EXISTING dev seeds.
Uses train-only pretraining, validation-only mastery; never touches protected seeds.
This is NOT an independent confirmation or final model promotion.
"""
from __future__ import annotations
import argparse, copy, json, platform, time
from pathlib import Path
import torch
from scripts.benchmark_continual_transfer_dev import dataset,source_lm
from mentra.continual import ContinualMentra,train_current,parameter_digest

SEEDS=(722,723)

def run_seed(seed):
    if type(seed) is not int or seed not in SEEDS:raise ValueError('EXISTING_DEV_SEEDS_ONLY')
    torch.set_num_threads(2)
    groups=dataset(seed)
    base,source_cost=source_lm(groups['train'],seed,source_steps=500)
    torch.manual_seed(seed*23)
    learned=ContinualMentra(base,rank=8,readout_rank=32,attention_rank=8,reuse=True)
    learned.add_skill('actor')
    prior=train_current(learned,'actor',tuple(r['actor'] for r in groups['train']),
        tuple(r['actor'] for r in groups['val']),steps=700,batch_size=16,lr=.015,
        eval_every=50,seed=seed*19,mastery_threshold=.9)
    print('SEED',seed,'ACTOR',prior['qualified'],prior['optimizer_steps'],prior['val_free_generation'],flush=True)
    if not prior['qualified']:
        return {'seed':seed,'source':source_cost,'actor':prior,'new_task_status':'BLOCKED_PRIOR_NOT_QUALIFIED'}
    source_hash=learned.base_hash
    prior_params=parameter_digest(learned.skills[0].parameters())
    validation_tokens=torch.tensor([[65,66,67],[65,66,70,72]],dtype=torch.long) if False else torch.tensor([[65,66,67]],dtype=torch.long)
    old_logits=learned(validation_tokens,'actor').detach().clone()
    arms={}
    for arm in ('reuse','no_reuse'):
        model=copy.deepcopy(learned)
        model.reuse=arm=='reuse'
        torch.manual_seed(seed*31+11)
        model.add_skill('recipient')
        before=parameter_digest(model.skills[1].parameters())
        cost=train_current(model,'recipient',tuple(r['recipient'] for r in groups['train']),
            tuple(r['recipient'] for r in groups['val']),steps=700,batch_size=16,lr=.015,
            eval_every=50,seed=seed*29,mastery_threshold=.9)
        if model.base_hash!=source_hash or parameter_digest(model.skills[0].parameters())!=prior_params:
            raise AssertionError('OLD_KNOWLEDGE_NEURAL_PARAMS_MUTATED')
        if not torch.equal(old_logits,model(validation_tokens,'actor')):
            raise AssertionError('OLD_KNOWLEDGE_MODEL_OUTPUT_CHANGED')
        if not (before!=parameter_digest(model.skills[1].parameters())):
            raise AssertionError('NEW_SKILL_NOT_TRAINED')
        arms[arm]={'training':cost,'source_native_retained':True,'old_skill_weights_retained':True,
                   'old_skill_logits_exact':True,
                   'total_optimizer_updates':500+prior['optimizer_steps']+cost['optimizer_steps'],
                   'old_and_new_skill_parameters':sum(p.numel() for p in model.parameters()),
                   'source_train_only':True,'trained_on_previous_skill_labeled_examples':False}
        print('SEED',seed,'ARM',arm,cost['qualified'],cost['optimizer_steps'],cost['val_free_generation'],flush=True)
    return {'seed':seed,'source':source_cost,'actor':prior,'arms':arms,
            'full_chain_passes_validation':all(x['training']['qualified'] for x in arms.values()),
            'notes':'Free-running validation repeatedly inspected; no fresh unseen test scored'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or any(s not in SEEDS for s in a.seeds):
        raise ValueError('UNAUTHORIZED_SEED')
    results={'status':'EXPLORATORY_EXISTING_DEV_SEEDS_ONLY','experiment':'causal-native-replay-free-actor-recipient',
       'environment':{'python':platform.python_version(),'torch':torch.__version__},
       'protocol':{'source_steps':500,'max_actor_steps':700,'max_recipient_steps':700,
                   'batch_size':16,'eval_every':50,'mastery':0.9,'consecutive':2,
                   'readout_rank':32,'mlp_rank':8,'attention_rank':8,
                   'tasks':['actor','recipient'],'validation_only':True},
       'limitations':['Existing inspected development seeds 722/723; NOT independent replication',
                      'No heldout final test evaluated in this run',
                      'Known names/verbs and generated active/passive patterns, not open-world semantics',
                      'Source 500 steps/train-only language samples paid in total',
                      'Old native model and skill adapters frozen; no shared-weight plasticity',
                      'Two skills only; no evidence of decreasing five-skill marginal cost',
                      'Model-memory and peak activation bytes not measured',
                      'No source official V0.3 checkpoint installed'],
       'records':[run_seed(s) for s in a.seeds]}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
