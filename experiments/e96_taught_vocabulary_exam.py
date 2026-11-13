"""E96 focused exam: heldout sentence templates with ONLY taught vocabulary.

Trains original E96 models unchanged; test sentences use only word forms present
in training, and have equal noun and verb target counts (30+30 per seed).
The 60-item exams contain very few distinct templates and are NOT blind exams.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch
from structural_sentence_e96 import (datasets, encode, frozen_foundation,
  SentenceModel, train_one, eval_one, fingerprint)

CONDITIONS=('target_only','all_word_tags','full_breakdown')
METRICS=('target_accuracy','noun_accuracy','verb_accuracy','token_pos_accuracy',
         'semantic_role_accuracy','sentence_frame_accuracy')

def restrict_to_taught_vocabulary(split, seed):
    train=split['train'];original=split['test']
    taught={token for row in train for token in row['tokens']}
    selected=[r for r in original if all(token in taught for token in r['tokens'])]
    rng=random.Random(seed+960)
    noun=[r for r in selected if r['label']==0]
    verb=[r for r in selected if r['label']==1]
    rng.shuffle(noun);rng.shuffle(verb)
    assert len(noun)>=30 and len(verb)>=30
    exam=noun[:30]+verb[:30]
    rng.shuffle(exam)
    assert len(exam)==60 and sum(r['label']==0 for r in exam)==30
    assert len({r['template'] for r in exam})>=2
    assert all(set(r['tokens'])<=taught for r in exam)
    assert set(r['template'] for r in exam).isdisjoint({r['template'] for r in train})
    return exam,{'train_vocabulary_size':len(taught),
            'original_test_sentences':len(original),'eligible_fully_taught_vocabulary_sentences':len(selected),
            'exam_sentences':60,'noun_examples':30,'verb_examples':30,
            'distinct_exam_templates':len({r['template'] for r in exam}),
            'previously_unseen_tokens_in_exam':[]}

def run(seed,foundation,steps=150):
    split=datasets(seed,'rotated')
    exam,protocol=restrict_to_taught_vocabulary(split,seed)
    train=encode(split['train']);dev=encode(split['dev']);final=encode(exam)
    old_emb=fingerprint(torch.nn.Embedding.from_pretrained(foundation,freeze=True))
    models={}
    for condition in CONDITIONS:
        model=SentenceModel(foundation,seed+2001)
        selection=train_one(model,train,dev,condition,seed,steps)
        models[condition]={'training':eval_one(model,train),'taught_vocabulary_exam':eval_one(model,final),
                           'selected_update':selection['selected_update']}
        assert fingerprint(model.letters)==old_emb
    return {'seed':seed,'protocol':protocol,'frozen_alphabet_unchanged':True,'models':models}

def experiment(seeds,steps=150):
    torch.set_num_threads(1)
    foundation=frozen_foundation()
    rows=[run(seed,foundation,steps) for seed in seeds]
    for r in rows:
        print('seed',r['seed'],'taught-only',r['protocol']['distinct_exam_templates'],'templates',
              *(f'{k}:{r["models"][k]["taught_vocabulary_exam"]["target_accuracy"]:.3f}' for k in CONDITIONS),flush=True)
    return {'study':'E96 focused exam: test only explicitly taught vocabulary and labels',
            'no_novel_vocabulary_at_exam':True,'novel_sentence_templates':True,
            'balanced_noun_and_verb_cases':True,
            'train_sentences_per_seed':480,'test_sentences_per_seed':60,
            'seeds':seeds,'rows':rows,
            'means':{cond:{metric:sum(r['models'][cond]['taught_vocabulary_exam'][metric] for r in rows)/len(rows)
                            for metric in METRICS} for cond in CONDITIONS},
            'limitations':[
                 'Repeated synthetic templates and just 60 cases per seed; no sealed external exam',
                 'Same known word forms, but withheld compositions and contexts may still be new',
                 'More auxiliary annotations per sentence for structured models',
                 'Not a test of emergent untrained relationships',
                 'All previous weights unchanged, no official Mentra checkpoint modified',
            ]}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(range(20261113,20261118)))
    p.add_argument('--steps',type=int,default=150)
    p.add_argument('--output',type=Path,default=Path('e96_taught_vocabulary_exam.json'))
    args=p.parse_args()
    out=experiment(args.seeds,args.steps)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print('MEANS',json.dumps({x:{k:round(v,4) for k,v in out['means'][x].items()} for x in CONDITIONS},indent=2))
    print('WROTE',args.output)
