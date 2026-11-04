"""V0.36 CPU study: does explicit delimiter-stripping improve an old copy skill?

A matched plain-copy control and a bracket/parenthesis curriculum train on the
same new 4-byte strings, source V0.5, optimizer steps and old-skill rehearsal.
Only data values and delimiters differ. The single claimed target pattern is
'copy the span inside explicit delimiters', NOT general span discovery, entity
recognition, or agent identification. Fresh final names stay sealed until two
seeds independently qualify within an arm. Do not release official weights.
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

from .compositional_curriculum import load_model
from .copy_curriculum import ALPHABET, make_splits as copy_splits
from .evaluate import evaluate_bytes
from .marked_span_v035 import splits as previous_v035_splits
from .qa_data import QAExample, examples as original_qa
from .syntax_curriculum import batched_answers
from .teach import qa_batch
from .tokenizer import ByteTokenizer

VERSION='mentra-v0.36-delimiter-copy-ablation-v1'
SOURCE='checkpoints/mentra-v0.5-copy.pt'
SOURCE_SHA='536157727937b30a44841dd54c55d300f15441c702d4a3a55724a031ad0cc672'
SEEDS=(3601,3602)
ARMS=('plain_replay','delimited')
DATA_SEED=360036
COUNT={'train':320,'validation':64,'sealed_final':64}
STEPS, CHECKS, BATCH, LR=400,(100,200,400),16,0.00035
WRAPPERS=('[{name}]','({name})')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def names():
    from .actor_from_copy_v034 import words as prev_names
    from .span_curriculum import _unique_words
    from .syntax_curriculum import unique_lexicons
    reserved={x.text for subset in copy_splits(202605).values() for x in subset}
    reserved.update(_unique_words(606,580))
    for v in unique_lexicons(707).values():
        reserved.update(v['actors']);reserved.update(v['actions'])
    for subset in prev_names().values():reserved.update(subset)
    for triples in previous_v035_splits().values():
        reserved.update(w for triple in triples for w in triple)
    available=[''.join(chars) for chars in itertools.product(ALPHABET,repeat=4)
               if ''.join(chars) not in reserved]
    random.Random(DATA_SEED).shuffle(available)
    assert sum(COUNT.values())<=len(available)
    out={}; offset=0
    for split,n in COUNT.items():
        out[split]=tuple(available[offset:offset+n]);offset+=n
    return out


def examples(stage,arm,*,allow_final=False):
    if stage=='sealed_final' and not allow_final:
        raise PermissionError('Final samples are sealed')
    if arm not in ARMS:raise ValueError('Unknown arm')
    grouped={}
    for idx,wrapper in enumerate(WRAPPERS):
        samples=[]
        for name in names()[stage]:
            word=name if arm=='plain_replay' else wrapper.format(name=name)
            prompt='Copy: '+word+'\nAnswer: '
            row=QAExample(prompt,name,'delimiter_copy',word)
            assert len((prompt+name+'\n').encode())<=65
            samples.append(row)
        grouped[f'wrapper{idx+1}']=samples
    return grouped


def schedule(seed):
    rng=random.Random(seed+DATA_SEED)
    result=[]
    for n in range(STEPS):
        slot=n%10
        task='new' if slot<6 else 'old_copy' if slot<8 else 'old_qa' if slot==8 else 'language'
        if task=='new':size=COUNT['train']*len(WRAPPERS);skill=None
        elif task=='old_copy':size=1500;skill=None
        elif task=='old_qa':size=72;skill='who' if (n//10)%2==0 else 'action'
        else:size=len(Path('data/language_v0.2/train.txt').read_bytes())-65;skill=None
        result.append({'task':task,'skill':skill,'indices':[rng.randrange(size) for _ in range(BATCH)]})
    return result


def integrity():
    pool=names()
    assert [len(pool[k]) for k in COUNT]==list(COUNT.values())
    assert all(len(x)==4 and set(x)<=set(ALPHABET) for v in pool.values() for x in v)
    assert all(not(set(pool[a])&set(pool[b])) for a in COUNT for b in COUNT if a!=b)
    for arm in ARMS:
        for s in ('train','validation'):
            xs=examples(s,arm)
            assert len(xs)==2 and all(len(v)==COUNT[s] for v in xs.values())
            assert all(x.answer==y.answer for x,y in zip(xs['wrapper1'],xs['wrapper2']))
    for arm in ARMS:
        try:examples('sealed_final',arm)
        except PermissionError:pass
        else:raise AssertionError('Final leak')
    for seed in SEEDS:
        xs=schedule(seed)
        assert len(xs)==STEPS
        assert {t:sum(x['task']==t for x in xs) for t in ('new','old_copy','old_qa','language')}=={
            'new':240,'old_copy':80,'old_qa':40,'language':40}
    return True


def protocol():
    integrity()
    r={
        'version':VERSION,'code_sha256':digest(__file__),'source':SOURCE,'source_sha256':SOURCE_SHA,
        'seeds':list(SEEDS),'arms':list(ARMS),
        'steps_per_run':STEPS,'checkpoints':list(CHECKS),'batch_size':BATCH,
        'learning_rate':LR,'cpu_threads':2,'optimizer':'AdamW','gradient_clip':1.0,
        'alphabet':ALPHABET,'names_per_split':COUNT,'wrappers':list(WRAPPERS),
        'split_hashes':{k:sha(v) for k,v in names().items()},
        'schedule_hashes':{str(s):sha(schedule(s)) for s in SEEDS},
        'plain_control':'Uses exactly same 4-byte words and targets, but excludes delimiter characters.',
        'training_mix':'60% new, 20% old copy, 10% old Who/Action alternating, 10% language',
        'validation_gate':{'min_exact_per_64_wrapper':58,'old_who_min_of12':10,
                           'old_action_min_of12':11,'old_copy_min_of24':21,
                           'language_loss_max_increase':0.15,'all_seeds_required':True},
        'final_gate':{'min_exact_per_64_wrapper':58,'all_seeds_required':True},
        'sealed_final_policy':'Within each arm, only score final after both seeds qualify on validation+retention; final once; no selection on test.',
        'limitations':['Only two familiar delimiters, four-character strings and nine-character alphabet.',
                       'Wrapper formats are shown in training; novel words, not novel syntax, are tested.',
                       'Control differs in prompt and target exposure due to delimiter characters; cannot infer all causal mechanisms.',
                       'Both seeds share one pretrained V0.5 source; not an independent lineage.',
                       'Historical QA/copy retention sets are exposed.'],
        'qualified_research_checkpoint_only':True,'official_v03_unchanged':True,
    }
    r['protocol_sha256']=sha(r)
    return r


def verify(p):
    if sha(p)!=sha(protocol()):raise ValueError('Frozen protocol/code/schedule mismatch')
    if p['protocol_sha256']!=sha({k:v for k,v in p.items() if k!='protocol_sha256'}):
        raise ValueError('Protocol self hash mismatch')
    if digest(SOURCE)!=SOURCE_SHA:raise ValueError('Source checkpoint SHA mismatch')


def score(model, cases, tok, limit=8):
    return {cell:{'correct':sum(x==e.answer for x,e in zip(
        batched_answers(model,[r.prompt for r in examples],tok,limit=limit,batch_size=32),examples)),
                 'total':len(examples)} for cell,examples in cases.items()}


def retention(model,tok,qa,copies,lang):
    return {
        'who':score(model,{'who':qa['val']['who']},tok,limit=28)['who'],
        'action':score(model,{'action':qa['val']['action']},tok,limit=28)['action'],
        'copy':score(model,{'copy':copies['val'][:24]},tok,limit=10)['copy'],
        'language':evaluate_bytes(model,lang,windows=16),
    }


def qualifies(v,old,old0):
    return (all(x['correct']>=58 for x in v.values()) and
            old['who']['correct']>=10 and old['action']['correct']>=11 and
            old['copy']['correct']>=21 and
            old['language']['loss']<=old0['language']['loss']+0.15)


def execute(frozen,output,qualified_dir):
    output=Path(output)
    if output.exists():raise FileExistsError('Refuse overwrite')
    verify(frozen)
    torch.set_num_threads(2)
    tok=ByteTokenizer()
    qa=original_qa(1327)
    copies=copy_splits(202605)
    oldlang=torch.tensor(tok.encode(Path('data/language_v0.2/val.txt').read_text()),dtype=torch.long)
    trainlang=torch.tensor(tok.encode(Path('data/language_v0.2/train.txt').read_text()),dtype=torch.long)
    source=load_model(SOURCE,'cpu')
    val=examples('validation','delimited')
    baseline={'validation':score(source,val,tok),'retention':retention(source,tok,qa,copies,oldlang)}
    result={}; selected={}
    for seed in SEEDS:
        plan=schedule(seed)
        for arm in ARMS:
            torch.manual_seed(seed);random.seed(seed)
            m=load_model(SOURCE,'cpu')
            opt=torch.optim.AdamW(m.parameters(),lr=LR)
            curr=[ex for ls in examples('train',arm).values() for ex in ls]
            history=[]
            for step,row in enumerate(plan,1):
                if row['task']=='language':
                    i=row['indices']
                    x=torch.stack([trainlang[j:j+64] for j in i])
                    y=torch.stack([trainlang[j+1:j+65] for j in i])
                else:
                    source_examples=(curr if row['task']=='new' else copies['train']
                                     if row['task']=='old_copy' else qa['train'][row['skill']])
                    x,y=qa_batch([source_examples[j] for j in row['indices']],tok,'cpu')
                m.train();_,loss=m(x,y)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
                if step in CHECKS:
                    performance=score(m,val,tok)
                    old=retention(m,tok,qa,copies,oldlang)
                    ok=qualifies(performance,old,baseline['retention'])
                    history.append({'step':step,'validation':performance,'retention':old,
                                    'passes_gate':ok,'batch_loss':round(float(loss.item()),6)})
                    if ok and (seed,arm) not in selected:
                        selected[seed,arm]=(step,copy.deepcopy(m.state_dict()))
                    print('V0.36',seed,arm,step,[v['correct'] for v in performance.values()],
                          'retained',[old[k]['correct'] for k in ('who','action','copy')],
                          'gate',ok,flush=True)
            result[f'{seed}:{arm}']=history
    final={}
    checkpoint_refs=[]
    for arm in ARMS:
        if all((seed,arm) in selected for seed in SEEDS):
            independent=examples('sealed_final','delimited',allow_final=True)
            final[arm]={}
            for seed in SEEDS:
                step,weights=selected[seed,arm]
                m=load_model(SOURCE,'cpu');m.load_state_dict(weights)
                final[arm][str(seed)]={'step':step,'scores':score(m,independent,tok)}
            if all(all(x['correct']>=58 for x in final[arm][str(seed)]['scores'].values()) for seed in SEEDS):
                directory=Path(qualified_dir);directory.mkdir(parents=True,exist_ok=True)
                src=torch.load(SOURCE,map_location='cpu',weights_only=True)
                for seed in SEEDS:
                    path=directory/f'mentra-v0.36-{arm}-seed{seed}.pt'
                    if path.exists():raise FileExistsError('Refuse overwrite binary')
                    state=copy.deepcopy(src)
                    state['model']=selected[seed,arm][1]
                    state['source']=SOURCE;state['research_pattern']='delimiter-copy-v036'
                    state['selected_step']=selected[seed,arm][0]
                    torch.save(state,path)
                    checkpoint_refs.append({'arm':arm,'seed':seed,'file':str(path),'sha256':digest(path)})
    result_obj={'version':VERSION,'protocol_sha256':frozen['protocol_sha256'],
                'source_sha256':SOURCE_SHA,'baseline':baseline,'runs':result,
                'independent_final_scored_arms':list(final),'final':final,
                'qualified_research_checkpoints':checkpoint_refs,
                'official_release_unchanged':True}
    if digest(SOURCE)!=SOURCE_SHA:raise RuntimeError('Source changed during training')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result_obj,indent=2)+'\n')
    return result_obj


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze',type=Path)
    g.add_argument('--protocol',type=Path)
    g.add_argument('--validate',action='store_true')
    ap.add_argument('--output',type=Path,default=Path('benchmarks/v0.36_results.json'))
    ap.add_argument('--qualified-dir',type=Path,default=Path('checkpoints/v036'))
    args=ap.parse_args()
    if args.validate:
        assert integrity()
        assert sha(protocol())==sha(json.loads(json.dumps(protocol())))
        assert not qualifies({'w':{'correct':64}},
                             {'who':{'correct':11},'action':{'correct':12},'copy':{'correct':20},
                              'language':{'loss':0.2}}, {'language':{'loss':0.2}})
        assert qualifies({'w':{'correct':58}},
                         {'who':{'correct':11},'action':{'correct':12},'copy':{'correct':22},
                          'language':{'loss':0.2}}, {'language':{'loss':0.2}})
        print('V0.36 integrity passed')
    elif args.freeze:
        if args.freeze.exists():raise FileExistsError(args.freeze)
        args.freeze.parent.mkdir(parents=True,exist_ok=True)
        args.freeze.write_text(json.dumps(protocol(),indent=2)+'\n')
        print('FROZEN',protocol()['protocol_sha256'])
    else:
        execute(json.loads(args.protocol.read_text()),args.output,args.qualified_dir)

if __name__=='__main__':main()
