"""E133 failure-first follow-up to frozen E132: isolate repeated exposure vs varied relational observation.

All 'held' categories stay unobserved. Stable E132 checkpoints are read only;
new training occurs only in provisional copies. This is not the Academy model.
"""
from __future__ import annotations
import sys, json, hashlib, collections, random, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
E132=ROOT/'e132_parent'
sys.path.insert(0,str(E132))
import e132_foundation as E
SEEDS=(1301,1302,1303)
GROUPS=('animal','vehicle','plant')

def as_rec(sentence, target):
    toks=E.tokenize(sentence)
    indices=[i for i,w in enumerate(toks) if w==target]
    if not indices: raise ValueError((sentence,target))
    return {'tokens':toks,'mask':indices[-1],'answer':target,'sentence':sentence}

def property_rec(sentence,verb,obj):
    toks=E.tokenize(sentence);i=toks.index(verb)+len(E.tokenize(obj))
    assert toks[i]==E.tokenize(obj)[-1],(sentence,verb,obj,toks[i])
    return {'tokens':toks,'mask':i,'answer':toks[i],'sentence':sentence}

def data(lex):
    observations=E.build_observations()
    catA=[];factsA=[];catB=[];factsB=[]
    exemplar={ent:kind for kind,ents in E.KINDS.items() for ent in ents if ent not in E.HELD}
    for s in observations:
        toks=E.tokenize(s)
        if any(k in toks for k in GROUPS):
            kind=next(k for k in GROUPS if k in toks)
            catA.append(as_rec(s,kind))
        else:
            found=[(kind,ent) for kind,entities in E.KINDS.items() for ent in entities if ent in toks]
            assert len(found)==1,(s,found)
            kind,ent=found[0]
            located=[]
            for v,obj in E.PROPERTIES[kind]:
                o=E.tokenize(obj)
                if any(toks[i]==v and toks[i+1:i+1+len(o)]==o for i in range(len(toks)-len(o))):
                    located.append((v,obj))
            assert len(located)==1, (s,located)
            v,obj=located[0]
            factsA.append(property_rec(s,v,obj))
    for ent,kind in exemplar.items():
        for v,obj in E.PROPERTIES[kind]:
            catB.append(as_rec(f'The {ent} {v} {obj}. The {ent} is a type of {kind}.',kind))
            catB.append(as_rec(f'The classification for the {ent} is {kind}. Today the {ent} {v} {obj}.',kind))
    for kind,entities in E.KINDS.items():
        for ent in entities:
            for v,obj in E.PROPERTIES[kind]:
                factsB.extend([
                    property_rec(f'Today at home the {ent} {v} {obj}.',v,obj),
                    property_rec(f'The {ent} usually {v} {obj} outside.',v,obj),
                    property_rec(f'Outside the {ent} often {v} {obj}.',v,obj)])
    # Guarantees against direct target leakage and OOV data.
    old_facts,old_cats=E.split_evaluation()
    tests={tuple(r['tokens']) for r in old_facts+old_cats}
    for name,records in [('A-cat',catA),('A-facts',factsA),('B-cat',catB),('B-facts',factsB)]:
        for r in records:
            assert len(r['tokens'])<=20,(name,r)
            assert not any(w not in lex.ids for w in r['tokens']), (name,r)
            assert (name.startswith('A-') or tuple(r['tokens']) not in tests),('test overlap',name,r)
            if r['answer'] in GROUPS:
                assert not any(w in r['tokens'] for w in E.HELD), ('held label leak',name,r)
    assert len(catA)==81 and len(factsA)==504
    assert len(catB)==108 and len(factsB)==216
    return dict(A=(catA,factsA),B=(catB,factsB))

def make_batch(cat,facts,lex,rng,per=32):
    # Exactly 32 category and 32 property targets in both conditions.
    out=[cat[int(i)] for i in rng.integers(len(cat),size=per)]
    out += [facts[int(i)] for i in rng.integers(len(facts),size=per)]
    rng.shuffle(out)
    ids=[];at=[];answers=[]
    for r in out:
        tokens=lex.encode_words(r['tokens']); answers.append(tokens[r['mask']]);
        assert answers[-1]>2
        at.append(r['mask']);tokens[r['mask']]=lex.mask;ids.append(tokens)
    L=max(map(len,ids));xx=np.full((len(ids),L),lex.pad,dtype=np.int64)
    for j,a in enumerate(ids):xx[j,:len(a)]=a
    return torch.from_numpy(xx),torch.tensor(list(map(len,ids))),torch.tensor(at),torch.tensor(answers)

def load_parent(seed,lex):
    f=E132/f'seed_{seed}_neural.pt'
    ck=torch.load(f,map_location='cpu',weights_only=True)
    assert ck['lexicon']==lex.words
    model=E.AttentionCloze(len(lex.words));model.load_state_dict(ck['weights']);model.eval()
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    return model,sha,ck['fingerprint']

def train(seed,arm,records,lex,steps=180,lr=0.0008):
    torch.set_num_threads(1)
    model,sha,parent_fingerprint=load_parent(seed,lex)
    initial_fingerprint=hash_model(model)
    rng=np.random.default_rng(seed*337+31415)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.001)
    model.train(); curve=[]
    for step in range(1,steps+1):
        x,l,at,y=make_batch(*records,lex,rng)
        logits=model(x,l,at);loss=F.cross_entropy(logits,y)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        if step%45==0:curve.append([step,round(float(loss.item()),5)])
    model.eval();learned=hash_model(model)
    assert learned!=initial_fingerprint
    # Read only original saved parent file never touch
    assert hashlib.sha256((E132/f'seed_{seed}_neural.pt').read_bytes()).hexdigest()==sha
    ck={'parent_sha256':sha,'parent_fingerprint':parent_fingerprint,'fingerprint':learned,
         'seed':seed,'arm':arm,'weights':model.state_dict(),'curve':curve,
         'steps':steps,'lr':lr,'category_targets':steps*32,'property_targets':steps*32}
    path=ROOT/f'seed_{seed}_arm_{arm}.pt'
    torch.save(ck,path)
    return model,curve,hashlib.sha256(path.read_bytes()).hexdigest()

def hash_model(model):
    return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()

def category_prompt(ent,kind,tmpl):
    toks=E.tokenize(tmpl.format(entity=ent,kind=kind))
    return {'tokens':toks,'mask':len(toks)-1,'answer':kind}

def score(model,lex,old):
    facts,cats=E.split_evaluation()
    exemplar=[category_prompt(ent,kind,templ) for kind,ents in E.KINDS.items() for ent in ents
            if ent not in E.HELD for templ in E.CATEGORY_TEMPLATES]
    def test(rs):
        matches=0; rows=[]
        for r in rs:
            p,a=E.score_one(model,lex,r)
            win=lex.words[int(np.argmax(p))];correct=(win==r['answer']);matches+=correct
            actual=[ent for ents in E.KINDS.values() for ent in ents if ent in r['tokens']]
            rows.append(dict(entity=actual[0] if actual else None,
                  prompt=' '.join(r['tokens']),expected=r['answer'],predicted=win,correct=bool(correct),
                  class_scores={k:round(float(p[lex.ids[k]]),4) for k in GROUPS},
                  context_attention=round(float(a[r['tokens'].index(actual[0])]),4) if actual else None))
        return dict(correct=int(matches),total=len(rs)),rows
    known,knownrows=test(exemplar)
    held,heldrows=test(cats)
    fact,_=test(facts)
    # Hold out same 100 masked observed examples for every arm; independently selected.
    rng=np.random.default_rng(40404)
    observations=E.build_observations()
    memories=[]
    for _ in range(100):
        s=observations[int(rng.integers(len(observations)))];tok=E.tokenize(s)
        at=int(rng.integers(len(tok)))
        memories.append(dict(tokens=tok,mask=at,answer=tok[at]))
    familiarity,_=test(memories)
    top={}
    for subject in ['cow','goat','truck','tractor','rose','cactus']:
        r=category_prompt(subject,'animal','the {entity} is a type of {kind}')
        p,a=E.score_one(model,lex,r)
        top[subject]={k:round(float(p[lex.ids[k]]),5) for k in GROUPS}
    return dict(known=known,held=held,fact=fact,familiar=familiarity,held_prompts=heldrows,
                known_prompts=knownrows,subject_probe=top)

def run():
    lex=E.Lexicon(E.build_observations())
    sets=data(lex)
    (ROOT/'VARIED_SENTENCES.txt').write_text('\n'.join(r['sentence'] for arm in ['B'] for group in sets[arm] for r in group)+'\n')
    results={'protocol':'PRE-TRAINING E133 as committed to GitHub','sets':{arm:{'category_records':len(sets[arm][0]),'property_records':len(sets[arm][1])} for arm in sets},'seeds':{}}
    for seed in SEEDS:
        parent,sha,fp=load_parent(seed,lex)
        baseline=score(parent,lex,E.build_observations())
        results['seeds'][str(seed)]={'PARENT':baseline,'original_checkpoint_sha256':sha}
        print('BASELINE',seed,'known',baseline['known'],'held',baseline['held'],'facts',baseline['fact'],flush=True)
        for arm in ('A','B'):
            m,curve,weights_sha=train(seed,arm,sets[arm],lex)
            scored=score(m,lex,E.build_observations())
            scored['training_loss']=curve
            scored['weights_sha256']=weights_sha
            results['seeds'][str(seed)][arm]=scored
            print('TRAINED',seed,arm,'known',scored['known'],'held',scored['held'],'facts',scored['fact'],'old',scored['familiar'],'loss',curve[-1],flush=True)
        (ROOT/'RESULTS.json').write_text(json.dumps(results,indent=2)+'\n')
    summary={arm:{metric:sum(results['seeds'][str(sd)][arm][metric]['correct'] for sd in SEEDS)
                       for metric in ('known','held','fact','familiar')}
                for arm in ('PARENT','A','B')}
    summary['denominators']={'known':27*3,'held':9*3,'fact':216*3,'familiar':100*3}
    (ROOT/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('FINAL',json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':run()