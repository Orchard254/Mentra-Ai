"""Mentra E118: non-invertible contextual masked-letter disambiguation.

Uses authentic saved E106->E117 surrogate ancestor weights, read-only. Trains a
NEW text-to-candidate reranker and optionally combines read-only E112 memory
prior with context. No verifier compares an intact source word to target.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, random, re, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from e118_data import MASKS, LESSONS, make_rows, sanity

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
for name in ('mentra_e117','mentra_e116','mentra_e112','mentra_e109','mentra_e114'):
    p=ROOT/name
    if not p.exists():p=ROOT/('e'+name.rsplit('e',1)[-1])
    sys.path.insert(0,str(p))
from e117_open_vocabulary_repair import load_new
from e116_genuine_error_detector import (
  load_parents, load_memory, NaturalErrorGate, fingerprint,
  old_snapshot, assert_equal_snapshots, signature,
)
from e112_missing_letters import tokenize_masked

SEEDS=(1301,1302,1303)
ANSWER_WORDS=tuple(sorted({w for choices in MASKS.values() for w in choices}))
INDEX={w:i for i,w in enumerate(ANSWER_WORDS)}
PAIRS={p:tuple(INDEX[w] for w in vs) for p,vs in MASKS.items()}


def dataset_hash():
    return hashlib.sha256(json.dumps({'patterns':MASKS,'sentences':LESSONS},sort_keys=True).encode()).hexdigest()


def load_full_lineage(seed):
    parents,_,_,known=load_parents(seed)
    source,memory,bank=load_memory(seed)
    if fingerprint(parents[0])!=fingerprint(source):raise ValueError('E112 memory parent mismatch')
    ptr=load_new(seed)
    gate_ck=torch.load(ROOT/'mentra_e116'/'results'/f'learned_error_gate_{seed}.pt',weights_only=True,map_location='cpu')
    gate=NaturalErrorGate();gate.load_state_dict(gate_ck['state'],strict=True)
    if fingerprint(gate)!=gate_ck['fingerprint']:raise ValueError('E116 gate tampering')
    gate.eval().requires_grad_(False)
    modules=dict(zip(('source','recognizer','pos','reverse','router','cloze'),parents))
    modules.update(memory=memory, error_detector=gate, correction=ptr)
    if not all(not p.requires_grad for m in modules.values() for p in m.parameters()):
        raise AssertionError('Prior weight not frozen')
    if any(w not in bank for w in ANSWER_WORDS):raise AssertionError('Missing familiar candidates')
    return parents,modules,bank,known


def pattern_prior(source,memory,bank,patterns):
    with torch.no_grad():
        tokens=tokenize_masked(list(patterns))
        log_p=memory(tokens,source.encoder.chars).log_softmax(-1).detach().cpu()
    word_to_i={w:i for i,w in enumerate(bank)}
    z=torch.zeros(len(patterns),len(ANSWER_WORDS))
    for j,p in enumerate(patterns):
        ix=[INDEX[w] for w in MASKS[p]]
        for w in MASKS[p]:z[j,INDEX[w]]=log_p[j,word_to_i[w]]
        z[j,ix]=z[j,ix]-z[j,ix].mean()
    return z


def preprocess(s,pattern):
    if s.count(pattern)!=1:raise ValueError('Pattern not present once')
    # The spelling pattern is not a semantic feature; candidates are provided by
    # the frozen memory bank and exact wildcard matching, not a gold label.
    return s.replace(pattern,' blank ').lower()


def fit_vectorizer(train):
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True,lowercase=True,
        token_pattern=r'(?u)\b[a-z]{2,}\b',max_features=2000)
    vec.fit([preprocess(r['context'],r['pattern']) for r in train]);return vec


def make_features(vec,rows):
    text=[preprocess(r['context'],r['pattern']) for r in rows]
    x=torch.from_numpy(vec.transform(text).toarray().astype('float32'))
    allowed=torch.full((len(rows),len(ANSWER_WORDS)),-1e7)
    for i,r in enumerate(rows):allowed[i,list(PAIRS[r['pattern']])]=0
    targets=torch.tensor([INDEX[r['answer']] for r in rows],dtype=torch.long)
    return x,allowed,targets


class ContextReranker(nn.Module):
    def __init__(self,n_input,with_memory=False):
        super().__init__()
        self.semantic=nn.Sequential(nn.Linear(n_input,96),nn.Tanh(),nn.Dropout(p=.12),
                                    nn.Linear(96,len(ANSWER_WORDS)))
        self.with_memory=with_memory
        if with_memory:self.prior_scale=nn.Parameter(torch.tensor(.15))

    def forward(self,x,allowed,memory_scores=None):
        scores=self.semantic(x)
        if self.with_memory:
            if memory_scores is None:raise ValueError('Frozen memory priors required')
            scores=scores+self.prior_scale.clamp(-2,2)*memory_scores
        return scores+allowed


def eval_model(model,parts,prior,rows):
    model.eval()
    x,allow,target=parts
    with torch.no_grad():pred=model(x,allow,prior).argmax(-1).tolist()
    records=[{'pattern':r['pattern'],'context':r['context'],'expected':r['answer'],
              'predicted':ANSWER_WORDS[ix],'correct':ANSWER_WORDS[ix]==r['answer']}
             for r,ix in zip(rows,pred)]
    return {'correct':sum(a['correct'] for a in records),'total':len(records),
            'per_pattern':{p:{'correct':sum(a['correct'] for a in records if a['pattern']==p),
                              'total':sum(a['pattern']==p for a in records)} for p in MASKS},
            'predictions':records}


def train_one(seed,with_memory,rows,vec,priors,steps=650):
    torch.manual_seed(seed+11800+(101 if with_memory else 0));torch.set_num_threads(1)
    rng=random.Random(seed+18118+(40 if with_memory else 0))
    train_data=make_features(vec,rows['train']);dev_data=make_features(vec,rows['dev'])
    model=ContextReranker(train_data[0].shape[1],with_memory)
    before=fingerprint(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.014,weight_decay=.005)
    best=-1;best_state=None;best_step=0
    for step in range(1,steps+1):
        model.train()
        idx=torch.tensor([rng.randrange(len(rows['train'])) for _ in range(64)])
        x,allow,y=train_data
        pred=model(x[idx],allow[idx],priors['train'][idx] if with_memory else None)
        loss=F.cross_entropy(pred,y[idx]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%25==0:
            model.eval()
            with torch.no_grad():
                x,allow,y=dev_data
                correct=int((model(x,allow,priors['dev'] if with_memory else None).argmax(-1)==y).sum())
            if best_state is None or correct>best:
                best=correct;best_state=copy.deepcopy(model.state_dict());best_step=step
    assert before!=fingerprint(model)
    model.load_state_dict(best_state,strict=True);model.eval().requires_grad_(False)
    return model,{'steps':steps,'selected_step':best_step,'dev_correct':best,
                  'trainable_parameters':sum(p.numel() for p in model.parameters()),
                  'memory_prior_scale':float(model.prior_scale.item()) if with_memory else None}


def simple_baselines(rows,vec):
    train=rows['train'];train_text=[preprocess(r['context'],r['pattern']) for r in train]
    matrix=vec.transform(train_text)
    lr=LogisticRegression(max_iter=2500,C=10.)
    lr.fit(matrix,[r['answer'] for r in train])
    out={}
    for split in ('dev','paraphrase','novel'):
        data=rows[split]
        ps=lr.predict_proba(vec.transform([preprocess(r['context'],r['pattern']) for r in data]))
        cols=list(lr.classes_)
        pred=[max(MASKS[r['pattern']],key=lambda w:ps[i,cols.index(w)]) for i,r in enumerate(data)]
        out[split]={'correct':sum(p==r['answer'] for p,r in zip(pred,data)), 'total':len(data),
                    'wrong':[{'context':r['context'],'expected':r['answer'],'predicted':p} for p,r in zip(pred,data) if p!=r['answer']]}
    return out


def parent_baseline(rows,prior):
    return {part:{'correct':sum(ANSWER_WORDS[int(j)]==r['answer'] for j,r in zip(prior[part].argmax(-1),rows[part])),
                  'total':len(rows[part])} for part in ('train','dev','paraphrase','novel')}


def swap_context_probe(model,vec,rows,prior,seed=118):
    # Randomly redistribute full sentences WITHIN the same mask; true targets
    # remain attached to their original rows. Improvement requires context.
    rng=random.Random(seed)
    swapped=[dict(r) for r in rows]
    for p in MASKS:
        ids=[i for i,r in enumerate(rows) if r['pattern']==p]
        origin=[rows[i]['context'] for i in ids]
        shuffled=origin[:];rng.shuffle(shuffled)
        for i,context in zip(ids,shuffled):swapped[i]['context']=context
    x,allow,t=make_features(vec,swapped)
    with torch.no_grad():p=model(x,allow,prior).argmax(-1)
    return {'correct':int((p==t).sum()),'total':len(rows)}


def evaluate_seed(seed,steps=650):
    torch.set_num_threads(1)
    parents,modules,bank,known=load_full_lineage(seed)
    hashes=signature(modules)
    old_outputs=old_snapshot(parents,known)
    rows={k:make_rows(k) for k in ('train','dev','paraphrase','novel')}
    vec=fit_vectorizer(rows['train'])
    prior_by_pattern=pattern_prior(parents[0],modules['memory'],bank,MASKS)
    ix={p:j for j,p in enumerate(MASKS)}
    priors={part:prior_by_pattern[torch.tensor([ix[r['pattern']] for r in rs])]
            for part,rs in rows.items()}
    arms={};nets={}
    for arm in ('context_only','context_plus_memory'):
        use_mem=arm=='context_plus_memory'
        net,stats=train_one(seed,use_mem,rows,vec,priors,steps)
        scores={part:eval_model(net,make_features(vec,rs),priors[part] if use_mem else None,rs)
                for part,rs in rows.items()}
        scores['context_swapped_paraphrase']=swap_context_probe(net,vec,rows['paraphrase'],
                                                                 priors['paraphrase'] if use_mem else None,seed)
        arms[arm]={'train':stats,'scores':scores,'state_fingerprint':fingerprint(net)}
        nets[arm]=net
    assert hashes==signature(modules)
    assert_equal_snapshots(old_outputs,old_snapshot(parents,known))
    assert all(not p.requires_grad for mod in modules.values() for p in mod.parameters())
    out=HERE/'results'/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    import pickle
    with (out/'context_vectorizer.pkl').open('wb') as f:pickle.dump(vec,f)
    for name,net in nets.items():
        payload={'scope':'E118 contextual disambiguation on frozen E117 surrogate ancestry; NOT Academy',
                 'seed':seed,'with_memory':name=='context_plus_memory','answer_words':ANSWER_WORDS,
                 'train_data_hash':dataset_hash(),'model_fingerprint':fingerprint(net),'parent_fingerprints':hashes,
                 'vectorizer_vocabulary_sha':hashlib.sha256(json.dumps({k:int(v) for k,v in vec.vocabulary_.items()},sort_keys=True).encode()).hexdigest(),
                 'state_dict':net.state_dict()}
        torch.save(payload,out/f'{name}.pt')
        check=torch.load(out/f'{name}.pt',weights_only=True)
        fresh=ContextReranker(len(vec.vocabulary_),name=='context_plus_memory')
        fresh.load_state_dict(check['state_dict']);assert fingerprint(fresh)==check['model_fingerprint']
    report={'seed':seed,'old_parameter_count':sum(p.numel() for m in modules.values() for p in m.parameters()),
            'old_fingerprints':hashes,'old_outputs_unchanged':True,
            'arms':arms,'memory_only':parent_baseline(rows,priors),'tfidf_logistic':simple_baselines(rows,vec)}
    (out/'report.json').write_text(json.dumps(report,indent=2))
    return report


def run(steps=650):
    meta={'experiment':'E118_NONINVERTIBLE_CONTEXTUAL_MISSING_LETTER_DISAMBIGUATION',
        'data_counts':sanity(),'answer_words':ANSWER_WORDS,'ambiguous_patterns':MASKS,
        'dataset_sha256':dataset_hash(), 'study_limitation':'All candidate words familiar to E112. Test sentence templates/cues were manually authored by the same researcher, not independently blind. Fixed small bank and synthetic setup.',
        'runs':{}}
    started=time.time()
    for seed in SEEDS:
        res=evaluate_seed(seed,steps);meta['runs'][str(seed)]={k:v for k,v in res.items() if k!='old_fingerprints'}
        print('seed',seed,'context',[(name,arm['scores']['paraphrase']['correct'],arm['scores']['novel']['correct']) for name,arm in res['arms'].items()],
              'tfidf',res['tfidf_logistic']['paraphrase']['correct'],res['tfidf_logistic']['novel']['correct'],
              'memory',res['memory_only']['paraphrase']['correct'],flush=True)
    def sum_arm(name,split):return sum(meta['runs'][str(seed)]['arms'][name]['scores'][split]['correct'] for seed in SEEDS)
    meta['aggregate']={name:{part:{'correct':sum_arm(name,part),'total':len(make_rows(part))*len(SEEDS)}
                              for part in ('train','dev','paraphrase','novel')}
                       for name in ('context_only','context_plus_memory')}
    meta['aggregate']['memory_only']={part:{'correct':sum(meta['runs'][str(s)]['memory_only'][part]['correct'] for s in SEEDS),
                                           'total':len(make_rows(part))*3} for part in ('paraphrase','novel')}
    meta['aggregate']['tfidf_logistic']={part:{'correct':meta['runs']['1301']['tfidf_logistic'][part]['correct'],
                                             'total':len(make_rows(part))} for part in ('paraphrase','novel')}
    meta['wall_seconds']=round(time.time()-started,2)
    (HERE/'results'/'summary.json').write_text(json.dumps(meta,indent=2))
    print('SUMMARY',json.dumps(meta['aggregate'],indent=2));print('elapsed',meta['wall_seconds'])
    return meta

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=650)
    run(parser.parse_args().steps)