"""V0.18: one-time recombination/structure-transfer probe after tiny in-sample fit.

No checkpoint writes or promotions. Both source and fitted checkpoints are scored
on untouched holdouts exactly once, after training has stopped by in-sample fit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .learnability_v017 import (SOURCE, FORMAT, PAIRS, SEED, LR, CLIP_NORM,
                                 dataset as training_data, measure as measure_train)
from .order_curriculum import NEW_SKILLS, QUESTIONS, evaluate as score_roles
from .qa_data import QAExample
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .workflow import digest

VERSION = "mentra-v0.18-tiny-transfer-one-shot-v1"
TRAINING_STEPS = 40
EVAL_EVERY = 20
# Cross original pair boundaries. None of these four semantic pairs, nor their
# reverse orientations, occurs in the four original training sentences.
CROSS_PAIRS = (
    ("abcde", "cdefg", "efghi", "ghiab"),
    ("bcdef", "defgh", "fghia", "hiabc"),
    ("abcde", "defgh", "fghia", "ghiab"),
    ("bcdef", "cdefg", "efghi", "hiabc"),
)
NEW_FORMATS = (
    "{a1}+{b1};{a2}+{b2}.",
    "({a1}/{b1}),({a2}/{b2}).",
)


def digest_json(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _from_pairs(pairs: tuple, formats: tuple) -> list[QAExample]:
    rows = []
    for a1,a2,b1,b2 in pairs:
        for x1,x2,y1,y2 in ((a1,a2,b1,b2),(a2,a1,b2,b1)):
            for fmt in formats:
                sentence = fmt.format(a1=x1, a2=x2, b1=y1, b2=y2)
                for skill,answer in zip(NEW_SKILLS,(x1,x2,y1,y2)):
                    row = QAExample(sentence+'\n'+QUESTIONS[skill], answer, skill, sentence)
                    if len((row.prompt+row.answer+'\n').encode('utf-8'))>65:
                        raise ValueError('Example exceeds 64-byte context')
                    rows.append(row)
    return rows


def holdout_sets() -> dict[str,list[QAExample]]:
    sets={
        'recombined_same_format':_from_pairs(CROSS_PAIRS,(FORMAT,)),
        'trained_pairs_new_format':_from_pairs(PAIRS,NEW_FORMATS),
        'recombined_new_format':_from_pairs(CROSS_PAIRS,NEW_FORMATS),
    }
    validate_sets(sets)
    return sets


def validate_sets(sets: dict) -> None:
    if set(sets)!={'recombined_same_format','trained_pairs_new_format','recombined_new_format'}:
        raise ValueError('Holdout partition missing')
    train=training_data()
    training_sentences={row.sentence for row in train}
    words_train={row.answer for row in train}
    training_semantics={(a1,a2,b1,b2) for a1,a2,b1,b2 in PAIRS}
    training_semantics|={(a2,a1,b2,b1) for a1,a2,b1,b2 in PAIRS}
    holdout_semantics={(a1,a2,b1,b2) for a1,a2,b1,b2 in CROSS_PAIRS}
    holdout_semantics|={(a2,a1,b2,b1) for a1,a2,b1,b2 in CROSS_PAIRS}
    if training_semantics & holdout_semantics:
        raise ValueError('Cross pair is already in training')
    if any(len({a1,a2,b1,b2})!=4 for a1,a2,b1,b2 in CROSS_PAIRS):
        raise ValueError('Ambiguous actor/action pair')
    if len(set(NEW_FORMATS))!=len(NEW_FORMATS) or FORMAT in NEW_FORMATS:
        raise ValueError('Format collision')
    seen=set()
    expected={'recombined_same_format':8,'trained_pairs_new_format':8,'recombined_new_format':16}
    for group,rows in sets.items():
        by_sentence=defaultdict(dict)
        for row in rows:
            if row.answer not in words_train:
                raise ValueError('Unseen lexeme in seen-word benchmark')
            if row.sentence in training_sentences or len((row.prompt+row.answer+'\n').encode())>65:
                raise ValueError('Train leakage or context overflow')
            if row.skill in by_sentence[row.sentence]:
                raise ValueError('Duplicate sentence/skill')
            by_sentence[row.sentence][row.skill]=row.answer
            if row.prompt!=row.sentence+'\n'+QUESTIONS[row.skill]:
                raise ValueError('Question mismatch')
        if len(by_sentence)!=expected[group] or len(rows)!=4*expected[group]:
            raise ValueError('Wrong sample counts')
        for sentence,answers in by_sentence.items():
            if set(answers)!=set(NEW_SKILLS) or sentence in seen:
                raise ValueError('Missing role or cross-split collision')
            seen.add(sentence)
            found=False
            pairs=PAIRS if group=='trained_pairs_new_format' else CROSS_PAIRS
            formats=NEW_FORMATS if group!='recombined_same_format' else (FORMAT,)
            for a1,a2,b1,b2 in pairs:
                for values in ((a1,a2,b1,b2),(a2,a1,b2,b1)):
                    for fmt in formats:
                        if sentence==fmt.format(a1=values[0],a2=values[1],b1=values[2],b2=values[3]):
                            if answers!=dict(zip(NEW_SKILLS,values)):
                                raise ValueError('Oracle mismatch')
                            found=True
            if not found:raise ValueError('Unknown sentence')


def protocol() -> dict:
    sets=holdout_sets()
    spec={
        'version':VERSION, 'source_checkpoint':SOURCE, 'source_sha256':digest(Path(SOURCE)),
        'train_data_sha256':digest_json({'rows':[r.__dict__ for r in training_data()]}),
        'training_sentences':sorted({r.sentence for r in training_data()}),
        'heldout_sets':{k:[{'sentence':r.sentence,'question':r.prompt,'answer':r.answer,'skill':r.skill} for r in v] for k,v in sets.items()},
        'heldout_hashes':{k:digest_json({'rows':[r.__dict__ for r in v]}) for k,v in sets.items()},
        'train_steps':TRAINING_STEPS,'batch_size':16,'optimizer':'AdamW',
        'seed':SEED,'lr':LR,'clip_norm':CLIP_NORM,'eval_every':EVAL_EVERY,
        'training_stop':'fixed 40 steps, in-sample only; score holdouts after training',
        'final_test_access':'single post-training measurement of source and fitted models; no tuning',
        'mastery':'all four questions correct for each unique sentence',
        'not_release_or_generalization_across_new_words':True,
        'no_checkpoint_saved':True,'no_rehearsal':True,
    }
    spec['protocol_sha256']=digest_json(spec)
    return spec


def verify_protocol(frozen:dict)->None:
    if frozen!=protocol() or frozen.get('protocol_sha256')!=digest_json({k:v for k,v in frozen.items() if k!='protocol_sha256'}):
        raise ValueError('Protocol mismatch or corruption')


def _score(model, rows:list[QAExample], token:ByteTokenizer)->dict:
    per_role={skill:[] for skill in NEW_SKILLS}
    for r in rows:per_role[r.skill].append(r)
    scores=score_roles(model,per_role,token)
    return scores


def run(frozen:dict, output:Path)->dict:
    if output.exists():raise FileExistsError(output)
    verify_protocol(frozen)
    torch.set_num_threads(2)
    random.seed(SEED)
    torch.manual_seed(SEED)
    token=ByteTokenizer()
    examples=training_data()
    batch=qa_batch(examples,token,'cpu')
    model=load_model(SOURCE,'cpu')
    initial=measure_train(model,examples,token,batch)
    opt=torch.optim.AdamW(model.parameters(),lr=LR)
    fit=[{'step':0,**initial}]
    start=time.monotonic()
    for step in range(1,TRAINING_STEPS+1):
        model.train()
        _,loss=model(*batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),CLIP_NORM)
        opt.step()
        if step % EVAL_EVERY == 0:
            fit.append({'step':step,**measure_train(model,examples,token,batch)})
    elapsed=time.monotonic()-start
    # Only now reveal the one-time heldout cases. Never use their scores to
    # choose the step, optimizer, source checkpoint or a further intervention.
    cases=holdout_sets()
    base=load_model(SOURCE,'cpu')
    scores={}
    for name,rows in cases.items():
        scores[name]={'source':_score(base,rows,token),'after_fit':_score(model,rows,token)}
    if digest(Path(SOURCE))!=frozen['source_sha256']:
        raise RuntimeError('Source weights changed')
    result={'version':VERSION,'protocol_sha256':frozen['protocol_sha256'],
        'source_sha256':frozen['source_sha256'],'fit':fit,'holdout':scores,
        'fit_seconds':round(elapsed,3),'holdout_scored_only_after_training':True,
        'status':'one-time post-training research probe; no checkpoint or release',
        'limitations':['Same finite four trained sentences','Same known synthetic word lexicon in all stages',
                       'One research checkpoint and one optimizer run','No old-skill retention',
                       'Not an independent natural-language understanding benchmark']}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze',type=Path)
    group.add_argument('--protocol',type=Path)
    parser.add_argument('--output',type=Path,default=Path('benchmarks/v0.18_transfer_probe.json'))
    args=parser.parse_args()
    if args.freeze:
        if args.freeze.exists():raise FileExistsError(args.freeze)
        args.freeze.parent.mkdir(parents=True,exist_ok=True)
        args.freeze.write_text(json.dumps(protocol(),indent=2)+'\n',encoding='utf-8')
        print('FROZEN',args.freeze,protocol()['protocol_sha256'])
    else:
        result=run(json.loads(args.protocol.read_text(encoding='utf-8')),args.output)
        print('FIT',[(x['step'],x['complete_sentences_correct']) for x in result['fit']]);
        for k,v in result['holdout'].items():
            print(k,'source',v['source']['complete_sentences'],'fitted',v['after_fit']['complete_sentences'],flush=True)

if __name__=='__main__':main()
