"""V0.35: one prerequisite pattern—copy the *marked* span in a short sentence.

The word is explicitly bracketed. This is neither actor identification nor
spontaneous entity-boundary recognition. Train from research copy checkpoint
V0.5, with new lexical splits and untrained sentence frames. Rehearse old
copy/QA/language. Seal final data until both optimizer seeds meet the
validation/retention gate. CPU-only. No weights saved unless final gate passes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import random
from pathlib import Path

import torch

from .actor_from_copy_v034 import words as v034_words
from .compositional_curriculum import load_model
from .copy_curriculum import ALPHABET, make_splits as copy_splits
from .evaluate import evaluate_bytes
from .qa_data import QAExample, examples as historical_qa
from .span_curriculum import _unique_words
from .syntax_curriculum import batched_answers, unique_lexicons
from .teach import qa_batch
from .tokenizer import ByteTokenizer

VERSION = 'mentra-v0.35-marked-span-prerequisite-v1'
SOURCE = 'checkpoints/mentra-v0.5-copy.pt'
SOURCE_SHA = '536157727937b30a44841dd54c55d300f15441c702d4a3a55724a031ad0cc672'
SEEDS = (3501, 3502)
DATA_SEED = 350035
SIZES = {'train': 140, 'validation': 32, 'sealed_final': 32}
STEPS, CHECKS, BATCH, LR = 600, (200, 400, 600), 16, 0.00035
# a, b, and c are distinct four-character words, *not* semantic roles.
FRAMES = {
    'train': ('{a} met {b} near {c}.', '{a}, {b}, and {c}.'),
    'validation': ('Near {c}, {a} met {b}.', 'Between {a} and {b} stood {c}.'),
    'sealed_final': ('To {c}, {a} gave {b}.', '{b} beside {c} watched {a}.'),
}
TASK = 'Marked? '


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def splits():
    reserved = {x.text for section in copy_splits(202605).values() for x in section}
    reserved.update(_unique_words(606, 580))
    for section in unique_lexicons(707).values():
        reserved.update(section['actors'])
        reserved.update(section['actions'])
    for section in v034_words().values():
        reserved.update(section)
    pool = [''.join(w) for w in itertools.product(ALPHABET, repeat=4)
            if ''.join(w) not in reserved]
    random.Random(DATA_SEED).shuffle(pool)
    assert sum(SIZES.values())*3 <= len(pool)
    result = {}
    offset = 0
    for part, n in SIZES.items():
        result[part] = tuple(tuple(pool[i:i+3]) for i in range(offset, offset+n*3, 3))
        offset += n*3
    return result


def mark_sentence(template, triple, target):
    words = dict(zip(('a', 'b', 'c'), triple))
    # Literal bracketing isolates a single target and allows controlled location changes.
    words[target] = '[' + words[target] + ']'
    return template.format(**words)


def rows(part, *, allow_final=False):
    if part == 'sealed_final' and not allow_final:
        raise PermissionError('Independent final locked until all seeds qualify')
    cases = []
    for template_idx, template in enumerate(FRAMES[part]):
        for target in ('a', 'b', 'c'):
            examples = []
            for triple in splits()[part]:
                sentence = mark_sentence(template, triple, target)
                answer = triple[('a','b','c').index(target)]
                prompt = sentence + '\n' + TASK
                if len((prompt + answer + '\n').encode('utf-8')) > 65:
                    raise AssertionError('QA exceeds model 64-byte context')
                examples.append(QAExample(prompt, answer, 'marked_span', sentence))
            cases.append((f'frame{template_idx+1}_{target}', examples))
    return dict(cases)


def schedule(seed):
    rng = random.Random(seed + DATA_SEED)
    result = []
    for step in range(STEPS):
        slot = step % 10
        task = 'new' if slot < 6 else 'old_copy' if slot < 8 else 'old_qa' if slot == 8 else 'language'
        if task == 'old_qa':
            skill = 'who' if (step//10) % 2 == 0 else 'action'
            size = 72
        else:
            skill = None
            size = {'new': 6*SIZES['train'], 'old_copy':1500,
                    'language': len(Path('data/language_v0.2/train.txt').read_bytes()) - 65}.get(task, 0)
        assert size > 0
        result.append({'task':task, 'skill':skill,
                       'indices':[rng.randrange(size) for _ in range(BATCH)]})
    return result


def integrity():
    parts = splits()
    assert [len(parts[k]) for k in SIZES] == list(SIZES.values())
    vocab = [{w for t in parts[k] for w in t} for k in SIZES]
    assert sum(map(len,vocab)) == sum(SIZES.values())*3
    assert all(not vocab[i].intersection(vocab[j]) for i in range(3) for j in range(i+1,3))
    assert len(set(sum((list(x) for x in FRAMES.values()), []))) == 6
    for part in ('train','validation'):
        entries = rows(part)
        assert len(entries)==6 and all(len(v)==SIZES[part] for v in entries.values())
        for case in entries.values():
            assert all(x.sentence.count('[')==x.sentence.count(']')==1 for x in case)
            assert all(x.answer in x.sentence and '['+x.answer+']' in x.sentence for x in case)
    try:
        rows('sealed_final')
    except PermissionError:
        pass
    else:
        raise AssertionError('Final must stay sealed')
    assert all(len(schedule(s)) == STEPS for s in SEEDS)
    assert all({name:sum(x['task']==name for x in schedule(s)) for name in ('new','old_copy','old_qa','language')}
               == {'new':360,'old_copy':120,'old_qa':60,'language':60} for s in SEEDS)
    return True


def protocol():
    integrity()
    p = {
        'version':VERSION, 'code_sha256':digest(__file__),
        'source':SOURCE, 'source_sha256':SOURCE_SHA,
        'seeds':list(SEEDS), 'train_triples':SIZES['train'],
        'validation_triples':SIZES['validation'],'sealed_final_triples':SIZES['sealed_final'],
        'train_frames':list(FRAMES['train']), 'validation_frames':list(FRAMES['validation']),
        'sealed_final_frames':list(FRAMES['sealed_final']),
        'split_sha256':{k:sha(v) for k,v in splits().items()},
        'schedule_sha256':{str(s):sha(schedule(s)) for s in SEEDS},
        'steps_per_seed':STEPS, 'checkpoints':list(CHECKS),'batch_size':BATCH,
        'lr':LR,'cpu_threads':2,'optimizer':'AdamW','clip_norm':1.0,
        'rehearsal':'60% new marked span, 20% old copy, 10% old QA (alternating Who/Action), 10% language',
        'gate':{'min_validation_per_frame_position_32':29,
                'min_retained_old_who_of12':11,'min_retained_old_action_of12':11,
                'min_retained_copy_of24':21, 'max_language_loss_increase':0.15,
                'both_optimizer_seeds':True},
        'final_gate':{'min_each_of_six_32':29,'both_optimizer_seeds':True},
        'sealed_final_policy':'Only produce final cases once both seeds have validation+retention qualifying checkpoint; evaluate once; never tune on it.',
        'limitations':['Explicit bracket marker; this tests span selection/copying, not entity detection or agent understanding.',
                       'All 4-character strings use only the historic nine-character copy alphabet.',
                       'Two optimizer seeds share one V0.5 source checkpoint; not independent source-lineage replications.',
                       'Old skill retention uses historically exposed validation samples.'],
        'save_qualified_research_checkpoint':True,
        'official_release_unchanged':True,
    }
    p['protocol_sha256'] = sha(p)
    return p


def verify(p):
    if sha(p) != sha(protocol()):
        raise ValueError('Frozen code, source, split or schedule mismatch')
    if p['protocol_sha256']!=sha({k:v for k,v in p.items() if k!='protocol_sha256'}):
        raise ValueError('Bad protocol self-hash')
    if digest(SOURCE)!=SOURCE_SHA:
        raise ValueError('Copy-trained source SHA mismatch')


def score(model, cases, tok):
    out = {}
    for cell, items in cases.items():
        got = batched_answers(model, [x.prompt for x in items], tok, limit=8, batch_size=32)
        out[cell] = {'correct':sum(int(x==y.answer) for x,y in zip(got,items)), 'total':len(items)}
    return out


def retention(model, tok, qa, copies, lang):
    return {'who':score(model, {'who':qa['val']['who']},tok)['who'],
            'action':score(model, {'action':qa['val']['action']},tok)['action'],
            'copy':score(model, {'copy':copies['val'][:24]},tok)['copy'],
            'language':evaluate_bytes(model,lang,windows=16)}


def passes_gate(validation, old, base):
    return (all(v['correct']>=29 for v in validation.values())
            and old['who']['correct']>=11 and old['action']['correct']>=11
            and old['copy']['correct']>=21
            and old['language']['loss']<=base['language']['loss']+0.15)


def train(p, output, qualified_dir=None):
    verify(p)
    output=Path(output)
    if output.exists():raise FileExistsError('Refuse to overwrite measurements')
    torch.set_num_threads(2)
    tok=ByteTokenizer()
    train_examples=[x for group in rows('train').values() for x in group]
    val_rows=rows('validation')
    qa=historical_qa(1327)
    copies=copy_splits(202605)
    old_language=torch.tensor(tok.encode(Path('data/language_v0.2/val.txt').read_text()),dtype=torch.long)
    train_language=torch.tensor(tok.encode(Path('data/language_v0.2/train.txt').read_text()),dtype=torch.long)
    source=load_model(SOURCE,'cpu')
    before={'validation':score(source,val_rows,tok),'retention':retention(source,tok,qa,copies,old_language)}
    experiments={}; selected={}
    for seed in SEEDS:
        torch.manual_seed(seed);random.seed(seed)
        model=load_model(SOURCE,'cpu')
        optimizer=torch.optim.AdamW(model.parameters(),lr=LR)
        history=[]
        plan=schedule(seed)
        for step, spec in enumerate(plan,1):
            if spec['task']=='language':
                idx=spec['indices']
                x=torch.stack([train_language[i:i+64] for i in idx])
                y=torch.stack([train_language[i+1:i+65] for i in idx])
            else:
                pool = (train_examples if spec['task']=='new' else copies['train'] if spec['task']=='old_copy'
                        else qa['train'][spec['skill']])
                x,y=qa_batch([pool[i] for i in spec['indices']],tok,'cpu')
            model.train();_,loss=model(x,y)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            if step in CHECKS:
                val=score(model,val_rows,tok)
                old=retention(model,tok,qa,copies,old_language)
                passed=passes_gate(val,old,before['retention'])
                history.append({'step':step,'validation':val,'retention':old,
                                'gate_pass':passed, 'training_loss':round(float(loss.item()),6)})
                if passed and seed not in selected:
                    selected[seed]=(step,copy.deepcopy(model.state_dict()))
                print('V0.35',seed,step,'validation',[v['correct'] for v in val.values()],
                      'old',[old[k]['correct'] for k in ('who','action','copy')],
                      'gate',passed,flush=True)
        experiments[str(seed)]=history
    eligible=len(selected)==len(SEEDS)
    final=None
    qualified=[]
    if eligible:
        # Do not even generate final prompts before checkpoints are fixed.
        final_cases=rows('sealed_final',allow_final=True)
        final={}
        for seed in SEEDS:
            step,weights=selected[seed]
            model=load_model(SOURCE,'cpu');model.load_state_dict(weights)
            res=score(model,final_cases,tok)
            final[str(seed)]={'selected_step':step,'cells':res}
        if all(all(x['correct']>=29 for x in final[str(seed)]['cells'].values()) for seed in SEEDS):
            if qualified_dir:
                directory=Path(qualified_dir);directory.mkdir(parents=True,exist_ok=True)
                for seed in SEEDS:
                    ckpt=load_model(SOURCE,'cpu');ckpt.load_state_dict(selected[seed][1])
                    src=torch.load(SOURCE,map_location='cpu',weights_only=True)
                    src['model']=ckpt.state_dict()
                    src['source']=SOURCE
                    src['research_pattern']='marked-span-v035'
                    path=directory/f'mentra-v0.35-seed{seed}.pt'
                    if path.exists():raise FileExistsError('Refuse overwrite checkpoint')
                    torch.save(src,path)
                    qualified.append({'seed':seed,'path':str(path),'sha256':digest(path)})
    payload={'version':VERSION,'protocol_sha256':p['protocol_sha256'],'source_sha256':SOURCE_SHA,
             'baseline':before,'seeds':experiments,'validation_gate_all_seeds_pass':eligible,
             'independent_final_scored':eligible,'final':final,'qualified_checkpoints':qualified,
             'mastery_criteria_passed':bool(qualified) if qualified_dir else bool(eligible and final and
                 all(all(x['correct']>=29 for x in final[str(seed)]['cells'].values()) for seed in SEEDS)),
             'official_v03_unchanged':True}
    if digest(SOURCE)!=SOURCE_SHA:raise RuntimeError('Source checkpoint changed')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,indent=2)+'\n')
    return payload


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    x=ap.add_mutually_exclusive_group(required=True)
    x.add_argument('--freeze',type=Path)
    x.add_argument('--protocol',type=Path)
    x.add_argument('--validate',action='store_true')
    ap.add_argument('--output',type=Path,default=Path('benchmarks/v0.35_results.json'))
    ap.add_argument('--qualified-dir',type=Path,default=Path('checkpoints/v035'))
    args=ap.parse_args()
    if args.validate:
        assert integrity()
        assert sha(protocol())==sha(json.loads(json.dumps(protocol())))
        assert not passes_gate({k:{'correct':0} for k in rows('validation')},
                               {'who':{'correct':12},'action':{'correct':12},
                                'copy':{'correct':24},'language':{'loss':0.2}},
                               {'language':{'loss':0.2}})
        assert not passes_gate({k:{'correct':32} for k in rows('validation')},
                               {'who':{'correct':12},'action':{'correct':12},
                                'copy':{'correct':20},'language':{'loss':0.2}},
                               {'language':{'loss':0.2}})
        print('V0.35 integrity passed')
    elif args.freeze:
        if args.freeze.exists():raise FileExistsError(args.freeze)
        args.freeze.parent.mkdir(parents=True,exist_ok=True)
        args.freeze.write_text(json.dumps(protocol(),indent=2)+'\n')
        print('FROZEN',protocol()['protocol_sha256'])
    else:
        train(json.loads(args.protocol.read_text()),args.output,args.qualified_dir)

if __name__=='__main__':main()
