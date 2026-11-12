"""Offline development study: disjoint actor/recipient raw sentences on native MentraLM.

Two exposed development seeds only. No source or old training examples enter
new-task training. Select validation only; record new-task qualification.
No claim of fresh generalization, causal mechanism discovery, or efficiency.
"""
from __future__ import annotations
import argparse,copy,json,random,hashlib,time,platform
from pathlib import Path
import torch
import mentra.continual as core
from mentra.continual import ContinualMentra,Example,train_current,parameter_digest
from scripts.benchmark_continual_transfer_dev import source_lm,batch_greedy,VERBS,PEOPLE

DEV_SEEDS=(722,723)
EXTRA_PEOPLE=('Cleo','Dina','Ezra','Jade')
SKILLS=('actor','recipient')
# Source, old task, and new task use different raw sentences.

def dataset(seed):
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('EXPOSED_DEV_SEEDS_ONLY')
    people=PEOPLE+EXTRA_PEOPLE
    examples=[]
    for actor in people:
        for recipient in people:
            if actor==recipient:continue
            for verb,past in VERBS:
                for voice in ('active','passive'):
                    sentence=(f'{actor} {verb} {recipient}.' if voice=='active'
                              else f'{recipient} is {past} by {actor}.')
                    examples.append({'sentence':sentence,'voice':voice,'actor':Example(sentence+' Who acts? ',actor),
                                     'recipient':Example(sentence+' Who receives? ',recipient)})
    assert len(examples)==1456
    random.Random(seed*449+7).shuffle(examples)
    spans={'old_train':(0,504),'new_train':(504,1008),
           'old_val':(1008,1080),'new_val':(1080,1152),
           'old_test':(1152,1296),'new_test':(1296,1440)}
    parts={k:examples[a:b] for k,(a,b) in spans.items()}
    sets={k:{row['sentence'] for row in rows} for k,rows in parts.items()}
    for left in sets:
        for right in sets:
            if left<right and not sets[left].isdisjoint(sets[right]):
                raise AssertionError('REPLAY_OR_VALIDATION_SENTENCE_LEAK')
    return parts


def fast_exact(model,skill,examples,max_bytes=12):
    if any(len(r.answer.encode('utf-8')) + 1 > max_bytes for r in examples):
        raise AssertionError('ANSWER_EXCEEDS_EVALUATION_LIMIT')
    preds=batch_greedy(model,skill,examples,max_bytes=max_bytes)
    return {'right':sum(p==r.answer for p,r in zip(preds,examples)),'total':len(examples),
            'exact_match':sum(p==r.answer for p,r in zip(preds,examples))/len(examples)}


def run_seed(seed,*,source_steps=500,skill_steps=700):
    all_data=dataset(seed)  # Fail on unauthorized seed before optimizer steps.
    torch.set_num_threads(2)
    old_train=tuple(r['actor'] for r in all_data['old_train'])
    old_val=tuple(r['actor'] for r in all_data['old_val'])
    new_train=tuple(r['recipient'] for r in all_data['new_train'])
    new_val=tuple(r['recipient'] for r in all_data['new_val'])
    # Source training sees ONLY old-task raw sentences and never sees
    # new training sentences, validation or test strings.
    base,source_stats=source_lm(all_data['old_train'],seed,source_steps=source_steps)
    print('SOURCE_DONE',seed,flush=True)
    torch.manual_seed(seed*23)
    actor=ContinualMentra(copy.deepcopy(base),rank=8,readout_rank=32,attention_rank=8,reuse=True)
    actor.add_skill('actor')
    old_stats=train_current(actor,'actor',old_train,old_val,
                            steps=skill_steps,batch_size=16,lr=.015,eval_every=50,
                            seed=seed*19,mastery_threshold=.9)
    print('ACTOR',seed,old_stats['qualified'],old_stats['optimizer_steps'],
          old_stats['val_free_generation'],flush=True)
    if not old_stats['qualified']:
        return {'seed':seed,'status':'OLD_SKILL_NOT_QUALIFIED','source':source_stats,'old':old_stats}
    old_digest=parameter_digest(actor.skills[0].parameters())
    native_digest=actor.base_hash
    eval_tokens=torch.tensor([[65,66,67,68]],dtype=torch.long)
    frozen_old_logits=actor(eval_tokens,'actor').detach().clone()
    arms={}
    for name in ('off','legacy_positive'):
        m=copy.deepcopy(actor)
        m.reuse=(name!='off')
        torch.manual_seed(seed*31+11)
        m.add_skill('recipient')
        first=parameter_digest(m.skills[-1].parameters())
        cost=train_current(m,'recipient',new_train,new_val,steps=skill_steps,batch_size=16,
                           lr=.015,eval_every=50,seed=seed*29,mastery_threshold=.9)
        if m.base_hash!=native_digest or parameter_digest(m.skills[0].parameters())!=old_digest:
            raise AssertionError('OLD_NEURAL_MODEL_MUTATED')
        if not torch.equal(m(eval_tokens,'actor'),frozen_old_logits):
            raise AssertionError('OLD_OUTPUT_CHANGED')
        if parameter_digest(m.skills[-1].parameters())==first:
            raise AssertionError('NO_NEW_WEIGHTS_CHANGED')
        current=m.skills[-1]
        gates=[round(x,5) for x in torch.sigmoid(current.gates).detach().tolist()]
        arms[name]={'training':cost,'gates':gates,'same_model_parameters':sum(p.numel() for p in m.parameters()),
                    'old_skill_weights_identical':True,'old_skill_logits_identical':True,
                    'new_skill_train_used_old_task_sentences':False,
                    'new_optimizer_steps':cost['optimizer_steps'],
                    'source_plus_old_plus_new_optimizer_steps':source_steps+old_stats['optimizer_steps']+cost['optimizer_steps']}
        print('ARM',seed,name,cost['qualified'],cost['optimizer_steps'],cost['val_free_generation'],gates,flush=True)
    return {'seed':seed,'status':'DEVELOPMENT_ONLY','source':source_stats,'old':old_stats,'arms':arms,
            'raw_sentences_disjoint_across_source_old_and_new':True,
            'new_skill_teacher_supervision_from_old_data':0}


def run(seeds,*,source_steps=500,skill_steps=700):
    if (not seeds or any(type(s) is not int or s not in DEV_SEEDS for s in seeds)
         or len(set(seeds))!=len(seeds)):
        raise ValueError('EXPOSED_DEVELOPMENT_SEEDS_ONLY')
    core.generative_accuracy=fast_exact
    return {'experiment':'NATIVE_DISJOINT_POSITIVE_REUSE_DEV',
            'status':'DEVELOPMENT_ONLY',
            'seeds':list(seeds),'torch':torch.__version__,'python':platform.python_version(),
            'source_steps':source_steps,'max_old_and_new_steps':skill_steps,
            'old_train_rows':504,'new_train_rows':504,'old_val_rows':72,'new_val_rows':72,
            'validation_threshold':.9,'consecutive_validations':2,'eval_every':50,
            'source_training_rows_old_only':True,
            'limitations':['Previously inspected development seeds, not prospective confirmation',
              'Synthetic role-labelled sentences; no open-world semantics',
              'Attended adapter shares frozen native features but no shared-base plasticity',
              'No meaningful reduction in total label budget shown by this study',
              'No released official V0.3 checkpoint used',
              'No final test split evaluated; selection uses dev validation'],
            'records':[run_seed(s,source_steps=source_steps,skill_steps=skill_steps) for s in seeds]}


def main():
    a=argparse.ArgumentParser();a.add_argument('--seeds',nargs='+',type=int,default=[722,723]);
    a.add_argument('--source-steps',type=int,default=500);a.add_argument('--skill-steps',type=int,default=700)
    a.add_argument('--output',required=True);cfg=a.parse_args()
    report=run(cfg.seeds,source_steps=cfg.source_steps,skill_steps=cfg.skill_steps)
    target=Path(cfg.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')

if __name__=='__main__': main()
