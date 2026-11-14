"""E117: frozen-E116 detector + newly TRAINED source-grounded candidate generator.

This is an architectural experiment, NOT evidence of discovering reversal:
inputs contain an intact reversed string, and reverse-by-index is a perfect
algorithmic comparator. The new model is a separate trainable attention pointer.
No old weights change; the verifier explicitly checks invertibility.
"""
from __future__ import annotations
import json, random, hashlib, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
for name in ('mentra_e116','mentra_e109','mentra_e113','mentra_e112'):
    sys.path.insert(0,str(ROOT/name))
from e116_genuine_error_detector import (SEEDS,get_dictionary,split_word,feature_from_prob,
    NaturalErrorGate,torch as T,fingerprint,load_parents,load_memory,signature,old_snapshot,assert_equal_snapshots)
from e109_reverse_recovery import ReversalPointer,tokenize_words,decode_ids,loss_from_pairs,tokenize_words,predict_words

OUT=HERE/'results';OUT.mkdir(exist_ok=True)


def build_split():
    words,excluded=get_dictionary(); states={}
    bysplit={x:[] for x in ('train','dev','test')}
    for i,w in enumerate(words):bysplit[split_word(w)].append(i)
    for seed in SEEDS:
        with np.load(ROOT/'mentra_e116'/f'data_{seed}.npz') as z:
            y=np.array(z['y'],dtype=np.uint8)
        states[str(seed)]={'errors':set(np.flatnonzero(y).tolist()),'labels':y}
    return words,bysplit,states


def make_training_words(words,splits,states,seed):
    # ALL the genuinely incorrect E109 outputs on TRAIN words, across all
    # 3 parent seeds. No deliberately flipped responses or labels on TEST.
    err_ids=sorted(set.union(*(states[str(s)]['errors'] for s in SEEDS)) &set(splits['train']))
    randomizer=random.Random(117170+seed)
    eligible=sorted(set(splits['train'])-set(err_ids))
    # 90 correct words per length + 110 original E106 source training words.
    controls=[]
    for n in range(4,13):
        pool=[i for i in eligible if len(words[i])==n]
        randomizer.shuffle(pool); controls+=pool[:100]
    from e109_reverse_recovery import prepare_dataset
    known=prepare_dataset(81109)[0]['train'][:110]   # original E109 seen words
    train=sorted(set(words[i] for i in err_ids)|set(words[i] for i in controls)|set(known))
    dev_err=sorted(set.union(*(states[str(s)]['errors'] for s in SEEDS))&set(splits['dev']))
    dev_nonerrors=[i for i in splits['dev'] if all(i not in states[str(s)]['errors'] for s in SEEDS)]
    randomizer.shuffle(dev_nonerrors)
    dev=sorted({words[i] for i in dev_err+dev_nonerrors[:180]})
    assert not set(train)&set(dev)
    assert not (set(train)|set(dev))&{words[i] for i in splits['test']}
    return train,dev,{'genuine_error_train_types':len(err_ids),'genuine_error_dev_types':len(dev_err),
                      'train_all_types':len(train),'dev_all_types':len(dev)}


def train_one(source_seed,train,dev,steps=350,save_name=None):
    torch.manual_seed(source_seed+11700);torch.set_num_threads(1)
    parents,_,_,known=load_parents(source_seed)
    src=parents[0]
    memory_src,memory,bank=load_memory(source_seed)
    assert fingerprint(memory_src)==fingerprint(src)
    old={**dict(zip(('source','recognizer','pos','reverse','router','cloze'),parents)),'memory':memory}
    hashes=signature(old)
    prior_outputs=old_snapshot(parents,known)
    assert all(not p.requires_grad for m in old.values() for p in m.parameters())
    new=ReversalPointer();opt=torch.optim.Adam(new.parameters(),lr=.008)
    train_src=tokenize_words([w[::-1] for w in train]);train_tgt=tokenize_words(train)
    dev_src=[w[::-1] for w in dev]
    rng=random.Random(source_seed+121)
    best=-1;record={};best_state=None
    for step in range(steps):
        idx=torch.tensor(rng.choices(range(len(train)),k=96))
        loss=loss_from_pairs(new,src,train_src[idx],train_tgt[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%25==24 or step==steps-1:
            p=predict_words(new,src,dev_src)
            correct=sum(x==y for x,y in zip(p,dev))
            if correct>best:
                best=correct;best_state={k:v.clone() for k,v in new.state_dict().items()}
                record={'checkpoint_step':step+1,'dev_correct':correct,'dev_total':len(dev)}
    new.load_state_dict(best_state);new.eval().requires_grad_(False)
    assert signature(old)==hashes
    assert_equal_snapshots(prior_outputs,old_snapshot(parents,known))
    out_file=OUT/(save_name or f'candidate_{source_seed}.pt')
    payload={'scope':'E117 experimental E106 surrogate, source-grounded neural reverse candidate','parent_seed':source_seed,
             'state_dict':new.state_dict(),'state_sha':fingerprint(new),'parent_fingerprints':hashes,'selected_dev':record,
             'train_word_sha':hashlib.sha256('\n'.join(train).encode()).hexdigest(),
             'dev_word_sha':hashlib.sha256('\n'.join(dev).encode()).hexdigest(),
             'trainable_params':sum(x.numel() for x in new.parameters())}
    torch.save(payload,out_file)
    return new,record,hashes


def load_new(seed):
    state=torch.load(OUT/f'candidate_{seed}.pt',weights_only=True,map_location='cpu')
    assert state['scope']=='E117 experimental E106 surrogate, source-grounded neural reverse candidate'
    a=ReversalPointer();a.load_state_dict(state['state_dict']);a.eval().requires_grad_(False)
    assert fingerprint(a)==state['state_sha']
    return a


def verify_repair(input_reversed,old_answer,candidate):
    """The rule itself is a deterministic reversal-equivalence proof.
    This is *much stronger than* a general error verifier; disclose it.
    """
    if not (isinstance(input_reversed,str) and input_reversed.isascii() and input_reversed.isalpha()):
        raise ValueError('Only ASCII alphabetic word tasks are supported')
    if not (4<=len(input_reversed)<=12):raise ValueError('Length outside E117 training scope')
    if candidate[::-1]==input_reversed:return candidate,True
    return old_answer,False


def inspect_candidates(model,src,words):
    out=[]
    for start in range(0,len(words),512):
        chunk=words[start:start+512]
        out.extend(predict_words(model,src,[w[::-1] for w in chunk]))
    return out


def evaluate(steps=350, train=True, heldout_gate_seed=1301):
    ts=time.perf_counter()
    words,splits,states=build_split();
    result={'experiment':'E117_OPEN_VOCABULARY_SOURCE_GROUNDED_REPAIR',
            'lineage':'E106 surrogate; NOT authentic E105 or official Academy',
            'source_sha':hashlib.sha256((ROOT/'mentra_e116'/'dictionary_words.txt').read_bytes()).hexdigest(),
            'train_dev_test_sizes':{x:len(ids) for x,ids in splits.items()},
            'baseline_direct_reverse':'100% by construction on these exact-string reversal tasks',
            'experimental_limit':'Neural candidate trained for reverse order using explicit copy-pointer inductive bias; verifier uses deterministic reverse-equality, which alone suffices to solve task.',
            'runs':{},'gate_seed':heldout_gate_seed}
    parent_models={};loaded={}
    for seed in SEEDS:
        tr,dv,meta=make_training_words(words,splits,states,seed)
        if train:new,record,hashes=train_one(seed,tr,dv,steps)
        else:new=load_new(seed);record=torch.load(OUT/f'candidate_{seed}.pt',weights_only=True)['selected_dev'];hashes=None
        parents,_,_,_=load_parents(seed)
        parent_models[seed]=parents
        loaded[seed]=new
        result['runs'][str(seed)]={'training':meta,'selected':record,'new_head_sha':fingerprint(new),
                     'new_params':sum(p.numel() for p in new.parameters()),'parent_fingerprints':hashes}
        print('trained',seed,meta,record,'sec',round(time.perf_counter()-ts,1),flush=True)
    # Diagnostic raw neural candidate accuracy on **all 85 genuine heldout native errors**.
    # The candidate head has NEVER seen these word identities (prefix-family split).
    for seed in SEEDS:
        errors=[i for i in splits['test'] if i in states[str(seed)]['errors']]
        test_words=[words[i] for i in errors]
        candidates=inspect_candidates(loaded[seed],parent_models[seed][0],test_words)
        correct=sum(a==b for a,b in zip(candidates,test_words))
        result['runs'][str(seed)]['native_heldout_error_candidates']={'correct':correct,'total':len(test_words),
            'all_failures':[{'input':w[::-1],'correct':w,'candidate':p} for w,p in zip(test_words,candidates) if p!=w]}
        print('native errors, candidate',seed,correct,'/',len(test_words),flush=True)
    # End-to-end: frozen E116 neural detector scores existing E116 saved feature tables.
    # Only flagged cases ask for a correction; no oracle labels on inference path.
    # Three gate seeds × 3 frozen E109 parent seeds; 65,880 model-word outcomes each.
    testidx=np.asarray(splits['test'],dtype=np.int64)
    union_words=[]
    for seed in SEEDS:
        with np.load(ROOT/'mentra_e116'/f'data_{seed}.npz') as z:
            X=z['X'][testidx];Y=z['y'][testidx]
        parent_models[seed]=parent_models[seed]
        union_words.append((X,Y))
    poolX=np.concatenate([x[0] for x in union_words]);poolY=np.concatenate([x[1] for x in union_words])
    from e116_genuine_error_detector import NaturalErrorGate
    E116=ROOT/'mentra_e116'/'results';N=len(splits['test']);total=len(poolY);oldcorrect=int((poolY==0).sum())
    report={}
    for gate_seed in SEEDS:
        s=torch.load(E116/f'learned_error_gate_{gate_seed}.pt',weights_only=True,map_location='cpu')
        gate=NaturalErrorGate();gate.load_state_dict(s['state']);gate.eval().requires_grad_(False)
        assert fingerprint(gate)==s['fingerprint']
        with torch.no_grad():scores=torch.cat([gate(torch.from_numpy(poolX[k:k+4096])).sigmoid() for k in range(0,total,4096)]).numpy()
        chosen=np.flatnonzero(scores>=s['threshold'])
        corrected=0;harm=0;accepted=0;candidate_good=0;changes=[];rejected=[]
        for parent_seed in SEEDS:
            local=np.asarray([i for i in chosen if (parent_seed-1301)*N<=i<(parent_seed-1300)*N],dtype=np.int64)
            if not len(local):continue
            j=(local-(parent_seed-1301)*N).tolist()
            asks=[words[int(testidx[k])] for k in j]
            src,rev=parent_models[parent_seed][0],parent_models[parent_seed][3]
            original=predict_words(rev,src,[w[::-1] for w in asks]);new=inspect_candidates(loaded[parent_seed],src,asks)
            for offset,w,o,c in zip(local,asks,original,new):
                final,ok=verify_repair(w[::-1],o,c)
                accepted+=int(ok)
                candidate_good+=int(c==w)
                corrected+=int(o!=w and final==w)
                harm+=int(o==w and final!=w)
                if final!=o:changes.append({'parent_seed':parent_seed,'input':w[::-1], 'E109':o,'E117':c,'final':final,'verified':ok})
                elif o!=w and len(rejected)<10:rejected.append({'parent_seed':parent_seed,'input':w[::-1], 'E109':o,'E117_candidate':c,'target_for_audit_only':w})
        report[str(gate_seed)]={'heldout_model_word_cases':total,'natural_errors':total-oldcorrect,
               'E116_requests':len(chosen),'new_head_candidates_exact':candidate_good,
               'source_verified':accepted,'real_errors_repaired':corrected,'correct_outputs_damaged':harm,
               'after_correct':oldcorrect+corrected-harm,'before_correct':oldcorrect,
               'all_repairs':changes,'some_abstentions':rejected}
        assert harm==0
        print('gate',gate_seed,{k:v for k,v in report[str(gate_seed)].items() if not isinstance(v,list)},flush=True)
    result['end_to_end']=report
    # Independent nonce strings (entirely new to any word-specific model) — raw
    # neural generator vs deterministic baseline and frozen E109.
    rng=random.Random(117391);nonce=[];seen=set(words)
    while len(nonce)<900:
        w=''.join(rng.choices('abcdefghijklmnopqrstuvwxyz',k=rng.randint(4,12)))
        if w not in seen:nonce.append(w);seen.add(w)
    for seed in SEEDS:
        src,rev=parent_models[seed][0],parent_models[seed][3];old=predict_words(rev,src,[w[::-1] for w in nonce]);new=inspect_candidates(loaded[seed],src,nonce)
        old_acc=sum(p==w for p,w in zip(old,nonce));new_acc=sum(p==w for p,w in zip(new,nonce))
        result['runs'][str(seed)]['nonce_900']={'old_correct':old_acc,'new_correct':new_acc,'total':900}
        print('nonce',seed,old_acc,new_acc,flush=True)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    print('total_secs',round(time.perf_counter()-ts,1),flush=True)
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=350);p.add_argument('--reuse-weights',action='store_true');a=p.parse_args()
    evaluate(steps=a.steps,train=not a.reuse_weights)