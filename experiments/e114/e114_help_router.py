"""E114 research: train a new help-request/acceptance neural gate, frozen E109+E112.

Uses replayed E109 greedy and temperature-conditioned token substitutions (induced
errors). The intervention is *not* a learned new correction generator: frozen E112
proposes candidates with E113's one-position search. Learns when to invoke/accept.
All word identities are split BEFORE gate training. E112 memory already learned the
entire bank (including heldout gate words): withheld = gate supervision, not memory.
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys, time, collections, copy
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mentra_e113'))
sys.path.insert(0,str(ROOT/'mentra_e112'))
sys.path.insert(0,str(ROOT/'mentra_e109'))
import torch
import torch.nn.functional as F
from torch import nn
from e113_cross_skill_repair import (
  load_parents,load_memory,proposals_from_memory,with_uncertainty_gate,
  lexicon_baseline,make_fresh_words,REVERSE_UNCERTAINTY_GATE,CONFIDENCE)
from e109_reverse_recovery import tokenize_words,decode_ids,prepare_dataset
from e112_missing_letters import fingerprint,old_snapshot,assert_equal_snapshots

SEEDS=(1301,1302,1303)
TORCH_THREADS=1
RAW_FEATURES=9
CAND_FEATURES=6
HARD_WORDS={'exasperation','expensively','seamon','laughter'}


def sha_json(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def choose_word_splits(bank,known_seed=114013):
    cache=HERE/"word_splits.json"
    if cache.exists():
        saved=json.loads(cache.read_text())
        if len(saved["train"]["known"])+len(saved["dev"]["known"])+len(saved["test"]["known"])==len(bank):return saved
    bank=list(bank)
    r=random.Random(known_seed)
    # Include both E113 historical corrections in the gate-test partition;
    # these are regression probes, NOT novel independently sealed cases.
    historic=[w for w in ('exasperation','expensively') if w in bank]
    other=sorted(set(bank)-set(historic));r.shuffle(other)
    train=sorted(other[:64]);dev=sorted(other[64:88]);test=sorted(other[88:]+historic)
    assert len(train)==64 and len(dev)==24 and len(test)==len(bank)-88
    assert not (set(train)&set(dev) or set(dev)&set(test) or set(train)&set(test))
    fresh=make_fresh_words(270,seed=114014)
    # Independent hard negatives: OOV *real dictionary entries* differing by one
    # letter from one of E112's known words. The memory model often proposes
    # the wrong familiar word with near-1.0 confidence for these.
    import cmudict
    patterns=collections.defaultdict(set)
    for w in bank:
        for i in range(len(w)):patterns[w[:i]+'_'+w[i+1:]].add(w)
    near_by_base=collections.defaultdict(list)
    excluded=set(bank)|set(fresh)
    for w in sorted(set(x.lower() for x in cmudict.words())):
        if not (w.isascii() and w.isalpha() and 4<=len(w)<=12) or w in excluded:continue
        base=set()
        for i in range(len(w)):base.update(patterns.get(w[:i]+'_'+w[i+1:],()))
        if len(base)==1:near_by_base[next(iter(base))].append(w)
    def collect_near(words,limit,selector):
        found=sorted({w for b in words for w in near_by_base[b]})
        rnd=random.Random(114117+selector);rnd.shuffle(found)
        return sorted(found[:limit])
    near_train=collect_near(train,140,1)
    near_dev=collect_near(dev,55,2)
    near_test_pool=collect_near(test,160,3)
    near_test=near_test_pool[:60]
    near_confirm=near_test_pool[60:]
    # Disjoint one-letter nonce decoys of heldout known words. They are not
    # meaningful dictionary words: only a refusal-to-overcorrect probe.
    rng_decoy=random.Random(114202)
    nonce_confirm=[]
    forbidden=set(bank)|set(fresh)|set(near_train)|set(near_dev)|set(near_test_pool)
    for base in test:
        made=0
        for _ in range(200):
            index=rng_decoy.randrange(len(base))
            replacement=rng_decoy.choice('abcdefghijklmnopqrstuvwxyz')
            if replacement==base[index]:continue
            fake=base[:index]+replacement+base[index+1:]
            if fake in forbidden:continue
            forbidden.add(fake);nonce_confirm.append(fake);made+=1
            if made>=2:break
        assert made==2
    assert near_train and near_dev and near_test
    assert not(set(near_train)&set(near_dev)|set(near_train)&set(near_test)|set(near_dev)&set(near_test))
    train_oov=sorted(fresh[:150]+near_train)
    dev_oov=sorted(fresh[150:200]+near_dev)
    test_oov=sorted(fresh[200:]+near_test)
    # An independent confirmation vocabulary set; no overlap with train/dev/test.
    fresh2=make_fresh_words(270,seed=114015,exclude=fresh+near_train+near_dev+near_test_pool)
    assert set(fresh2).isdisjoint(set(fresh))
    result={'train':{'known':train,'oov':train_oov},
            'dev':{'known':dev,'oov':dev_oov},
            'test':{'known':test,'oov':test_oov},
            'confirmation':{'known':test,'oov':sorted(fresh2+near_confirm+nonce_confirm)}}
    cache.write_text(json.dumps(result,indent=2))
    return result


def generated_decodes(words,src,reverse,seed,aug_known=5,aug_oov=3,bank=None):
    """Actual frozen E109 distributions; originals plus ONE alternative token draw.

    Draws one non-argmax token *from E109 distribution* at weighted uncertain
    positions. These are intentionally induced errors, not natural greedy errors.
    Excludes padding, source class 0, and chars the model gives zero probability.
    """
    assert bank is not None
    rng=random.Random(seed)
    samples=[]
    for first in range(0,len(words),192):
        current=words[first:first+192]
        x=tokenize_words([w[::-1] for w in current])
        with torch.no_grad():prob,_,_=reverse(x,src.encoder.chars)
        for j,w in enumerate(current):
            p=prob[j].detach().clone()
            decoded=decode_ids(p[:len(w)].argmax(-1))
            n=aug_known if w in bank else aug_oov
            records=[('greedy',decoded,None)]
            for attempt in range(n):
                # Bias towards the uncertain positions, retaining coverage.
                margin=[max(0.02,1-float(p[k].max())) for k in range(len(w))]
                pos=rng.choices(list(range(len(w))),weights=margin,k=1)[0]
                original=decoded[pos]
                pp=p[pos].clone()
                pp[0]=0
                pp[ord(original)-96]=0
                # Temper to permit authentic model-supported low-probability choices.
                pp=pp.clamp_min(0).pow(0.65)
                if not bool(pp.sum()>1e-10):continue
                alt=int(torch.multinomial(pp,1,generator=torch.Generator().manual_seed(rng.randint(0,2**31-1))).item())
                new=decoded[:pos]+chr(96+alt)+decoded[pos+1:]
                if new==decoded:continue
                records.append(('induced_one_token',new,pos))
            for typ,obs,modpos in records:
                assert len(obs)==len(w)
                cp=[max(float(p[k,ord(obs[k])-96].item()),1e-12) for k in range(len(w))]
                top=[float(p[k].max().item()) for k in range(len(w))]
                # Short key for efficient batched proposal generation.
                samples.append({'gold':w,'input':w[::-1],'observed':obs,
                                'kind':typ,'perturb_pos':modpos,'seed':seed,
                                'chosen_probs':cp,'best_probs':top,
                                'token_probs':p[:len(w)].tolist(),
                                'frozen_model_correct':obs==w})
    return samples


def base_features(record):
    cp=record['chosen_probs'];best=record['best_probs'];m=min(cp);n=len(cp)
    losses=[max(0.,a-b) for a,b in zip(best,cp)]
    return [float(n/12.),m,sum(cp)/n, sum(p<0.75 for p in cp)/n,
            max(losses),sum(losses)/n,min(best),sum(best)/n,
            float(record.get('is_in_bank',False))]


def candidate_features(record):
    act=record['proposal']
    if act is None:return [0.0]*CAND_FEATURES
    pos=act['masked_position'];cand=record['candidate'];dist=abs(record['chosen_probs'][pos]-record['best_probs'][pos])
    cp=record['token_probs'][pos]
    suggested=cp[ord(cand[pos])-96]
    old=record['chosen_probs'][pos]
    return [1.0,float(act['confidence']),old,float(suggested),
            float(suggested-old),pos/max(len(record['observed'])-1,1)]


def add_memory_proposals(samples,source,memory,bank):
    # No gold labels are passed into memory candidate generation.
    obs=[x['observed'] for x in samples]
    proposed,acts=proposals_from_memory(obs,source,memory,bank,confidence=CONFIDENCE)
    bankset=set(bank)
    for record,new,act in zip(samples,proposed,acts):
        record['candidate']=new if act else None
        record['proposal']=act
        record['is_in_bank']=record['observed'] in bankset
        record['help_correct']=int(act is not None and new==record['gold'] and record['observed']!=record['gold'])
        record['proposal_damaging']=int(act is not None and record['observed']==record['gold'] and new!=record['gold'])
        record['ask_features']=base_features(record)
        record['accept_features']=base_features(record)+candidate_features(record)
    return samples


class LearnedHelpRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.ask=nn.Sequential(nn.Linear(RAW_FEATURES,24),nn.ReLU(),nn.Linear(24,12),nn.ReLU(),nn.Linear(12,1))
        self.accept=nn.Sequential(nn.Linear(RAW_FEATURES+CAND_FEATURES,24),nn.ReLU(),nn.Linear(24,12),nn.ReLU(),nn.Linear(12,1))
    def forward(self,ask,accept):
        return self.ask(ask).squeeze(-1),self.accept(accept).squeeze(-1)


def train_gate(samples,seed,epochs=250):
    torch.manual_seed(seed+114000)
    model=LearnedHelpRouter()
    opt=torch.optim.AdamW(model.parameters(),lr=0.007,weight_decay=.001)
    a=torch.tensor([r['ask_features'] for r in samples],dtype=torch.float32)
    b=torch.tensor([r['accept_features'] for r in samples],dtype=torch.float32)
    y=torch.tensor([r['help_correct'] for r in samples],dtype=torch.float32)
    mask=torch.tensor([r['proposal'] is not None for r in samples],dtype=torch.bool)
    assert 0<y.sum()<len(y) and bool(mask.any())
    weights= min(8., max(1., float((len(y)-y.sum())/y.sum())))
    posweight=torch.tensor(weights)
    for i in range(epochs):
        ask,accept=model(a,b)
        loss=F.binary_cross_entropy_with_logits(ask,y,pos_weight=posweight)+F.binary_cross_entropy_with_logits(accept[mask],y[mask],pos_weight=posweight)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    model.eval().requires_grad_(False)
    return model,{'train_count':len(samples),'useful_repairs':int(y.sum()),'proposals':int(mask.sum()),
                  'loss':float(loss.item()),'epochs':epochs,'trained_parameters':sum(x.numel() for x in model.parameters())}


def scores(model,samples):
    a=torch.tensor([r['ask_features'] for r in samples],dtype=torch.float32)
    b=torch.tensor([r['accept_features'] for r in samples],dtype=torch.float32)
    with torch.no_grad():
        ask,accept=model(a,b)
        return ask.sigmoid().tolist(),accept.sigmoid().tolist()


def apply_policy(samples,ask,accept,ta,tb):
    assert len(samples)==len(ask)==len(accept)
    out=[];queries=0;changes=0
    for r,pa,pb in zip(samples,ask,accept):
        request=pa>=ta
        if request:queries+=1
        accepted=request and pb>=tb and r['candidate'] is not None
        out.append(r['candidate'] if accepted else r['observed'])
        changes+=int(accepted)
    return out,queries,changes


def baseline_outputs(samples):
    always=[];e113=[];heur=[]
    for r in samples:
        obs=r['observed'];act=r['proposal'];cand=r['candidate']
        always.append(cand if act else obs)
        if act is not None and r['chosen_probs'][act['masked_position']]<REVERSE_UNCERTAINTY_GATE:
            e113.append(cand)
        else:e113.append(obs)
        if act and r['token_probs'][act['masked_position']][ord(cand[act['masked_position']])-96]>r['chosen_probs'][act['masked_position']]:
            heur.append(cand)
        else:heur.append(obs)
    return {'always_accept':always,'e113_fixed_gate':e113,'prefer_e109_probability':heur}


def evaluate(samples,pred,queries=None,changes=None):
    total=len(samples)
    original=[r['observed'] for r in samples]
    gold=[r['gold'] for r in samples]
    stats={'correct':sum(x==y for x,y in zip(pred,gold)),'total':total,
           'original_correct':sum(x==y for x,y in zip(original,gold)),
           'repaired':sum(a!=y and b==y for a,b,y in zip(original,pred,gold)),
           'broken':sum(a==y and b!=y for a,b,y in zip(original,pred,gold)),
           'changed':sum(a!=b for a,b in zip(original,pred)),
           'queries':queries,'accepted':changes}
    stats['accuracy']=round(stats['correct']/total,5) if total else None
    return stats


def tune_thresholds(model,dev):
    ask,accept=scores(model,dev)
    # precommitted dev-only objective: repairs - 5 x breaks, with query penalty
    best=None
    for ta in (.1,.2,.3,.4,.5,.6,.7,.8,.9):
        for tb in (.1,.2,.3,.4,.5,.6,.7,.8,.9):
            pred,q,c=apply_policy(dev,ask,accept,ta,tb)
            res=evaluate(dev,pred,q,c)
            obj=res['repaired']-5*res['broken']-.015*q
            key=(round(obj,6),-res['broken'],-q,ta+tb)
            if best is None or key>best[0]:best=(key,ta,tb,res)
    return best[1],best[2],best[3]


def evaluate_group(name,samples,model,ta,tb,save_cases=True):
    ask,accept=scores(model,samples)
    pred,q,c=apply_policy(samples,ask,accept,ta,tb)
    base=baseline_outputs(samples)
    result={'name':name,'model':evaluate(samples,pred,q,c),
            'baselines':{'do_nothing':evaluate(samples,[r['observed'] for r in samples]),
                **{key:evaluate(samples,value) for key,value in base.items()}},
            'proposals':sum(r['proposal'] is not None for r in samples),
            'actionable_correct_proposals':sum(r['help_correct'] for r in samples),
            'accidental_damaging_proposals':sum(r['proposal_damaging'] for r in samples),
            'natural_greedy_examples':sum(r['kind']=='greedy' for r in samples),
            'induced_examples':sum(r['kind']=='induced_one_token' for r in samples)}
    if save_cases:
        result['cases']=[{'gold':r['gold'],'observed':r['observed'],'kind':r['kind'],
                'candidate':r['candidate'],'proposal_conf':r['proposal']['confidence'] if r['proposal'] else None,
                'ask_p':round(pa,5),'accept_p':round(pb,5),'prediction':p,
                'old_correct':r['observed']==r['gold'],'new_correct':p==r['gold'],
                'changed':r['observed']!=p} for r,pa,pb,p in zip(samples,ask,accept,pred)]
    return result


def run(seed=1301,output_root=None,epochs=250):
    torch.set_num_threads(TORCH_THREADS)
    t0=time.perf_counter()
    parents,old_hashes,_,known=load_parents(seed)
    src,rec,pos,rev,router,cloze=parents
    src2,memory,bank=load_memory(seed)
    assert fingerprint(src)==fingerprint(src2)
    originals={name:fingerprint(m) for name,m in zip(('source','recognizer','pos','reverse','router','cloze'),parents)}|{'memory':fingerprint(memory)}
    snapshot=old_snapshot(parents,known)
    assert all(not p.requires_grad for m in (*parents,memory) for p in m.parameters())
    print(f"E114 seed {seed}: frozen parents loaded; preparing splits",flush=True)
    splits=choose_word_splits(bank)
    print(f"E114 seed {seed}: splits ready",flush=True)
    outcomes={};dataset_hashes={}
    bankset=set(bank)
    for offset,name in enumerate(('train','dev','test','confirmation')):
        print(f"E114 {seed} starting dataset {name}",flush=True)
        groups=splits[name]
        sample=[]
        for typ,words in groups.items():
            print(f"  E114 generating {name}/{typ} {len(words)} words",flush=True)
            # Heldout known word types differ from both TRAIN and DEV gate supervision.
            aug=5 if name!='confirmation' else 3
            ex=generated_decodes(words,src,rev,114130+seed*3+offset*100+(typ=='oov'),aug_known=aug,aug_oov=3,bank=bankset)
            print(f"  E114 proposing {name}/{typ} {len(ex)} samples",flush=True)
            add_memory_proposals(ex,src,memory,bank)
            print(f"  E114 done proposals {name}/{typ}",flush=True)
            sample.extend(ex)
        outcomes[name]=sample
        print(f"E114 {seed} dataset {name}: {len(sample)} samples; {sum(x['help_correct'] for x in sample)} actionable",flush=True)
        dataset_hashes[name]=sha_json([{'gold':r['gold'],'observed':r['observed'],'kind':r['kind']} for r in sample])
    assert set(r['gold'] for r in outcomes['train']).isdisjoint(set(r['gold'] for r in outcomes['dev']+outcomes['test']))
    assert set(r['gold'] for r in outcomes['dev']).isdisjoint(set(r['gold'] for r in outcomes['test']))
    assert set(r['gold'] for r in outcomes['test'] if r['gold'] in bankset).issubset(bankset)
    gate,train_info=train_gate(outcomes['train'],seed,epochs)
    print(f"E114 seed {seed}: trained new gate",flush=True)
    threshold_a,threshold_b,dev_metrics=tune_thresholds(gate,outcomes['dev'])
    results={'train':evaluate_group('train',outcomes['train'],gate,threshold_a,threshold_b,False),
             'development':evaluate_group('development',outcomes['dev'],gate,threshold_a,threshold_b,False)}
    for part in ('test','confirmation'):
        for typ in ('all','known','oov'):
            subset=[r for r in outcomes[part] if typ=='all' or (r['gold'] in bankset)==(typ=='known')]
            results[f'{part}_{typ}']=evaluate_group(f'{part}_{typ}',subset,gate,threshold_a,threshold_b,save_cases=True)
    # Genuine old E109 heldout greedy failures (no induced substitutions)
    old_e109,_=prepare_dataset(81109+seed-1301)
    original=generated_decodes(old_e109['heldout_real']+old_e109['heldout_nonce'],src,rev,seed,aug_known=0,aug_oov=0,bank=bankset)
    add_memory_proposals(original,src,memory,bank)
    results['historical_greedy']=evaluate_group('historical_greedy',original,gate,threshold_a,threshold_b,True)
    # No old neural weights may change from new gate training or inference.
    assert originals=={name:fingerprint(m) for name,m in zip(('source','recognizer','pos','reverse','router','cloze'),parents)}|{'memory':fingerprint(memory)}
    assert_equal_snapshots(snapshot,old_snapshot(parents,known))
    assert all(not p.requires_grad for m in (*parents,memory) for p in m.parameters())
    report={'experiment':'E114_learned_help_request_and_acceptance',
        'scope':'E106 SURROGATE lineage. Not official Mentra Academy or original E105.',
        'seed':seed,'fixed_existing_parameters':sum(p.numel() for m in (*parents,memory) for p in m.parameters()),
        'new_gate_parameters':sum(p.numel() for p in gate.parameters()),
        'frozen_fingerprints':originals,'fingerprints_unchanged':True,'previous_outputs_unchanged':True,
        'gate_fingerprint':fingerprint(gate),'word_splits':splits,
        'dataset_hashes':dataset_hashes,'train_meta':train_info,
        'selected_on_development_only':{'ask_threshold':threshold_a,'accept_threshold':threshold_b,'development_metrics':dev_metrics},
        'results':results,'seconds':round(time.perf_counter()-t0,2),
        'limitations':['Gate learned from deliberate one-position stochastic E109 token perturbations; these are not naturally occurring greedy model failures',
         'E112 memory head already trained on *all* 114 familiar words, including heldout gate identities',
         'Candidate generation and one-position consistency are hand-coded, not learned',
         'A deterministic reverse algorithm would be exact; this is a learning-science diagnostic',
         'No prospective independently prepared blind exam; final sets are held out from gate fitting',
         'Some OOV target words have no correct answer representable in the E112 closed bank']}
    dest=Path(output_root or HERE/'results')/f'seed_{seed}';dest.mkdir(exist_ok=True,parents=True)
    torch.save({'seed':seed,'gate_state':gate.state_dict(),'fingerprint':fingerprint(gate),'parents':originals,
                'help_threshold':threshold_a,'accept_threshold':threshold_b,'protocol':'E114 training only gate; parents frozen'},dest/'learned_help_gate.pt')
    reread=torch.load(dest/'learned_help_gate.pt',weights_only=True)
    reload=LearnedHelpRouter();reload.load_state_dict(reread['gate_state']);assert fingerprint(reload)==reread['fingerprint']
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=1301);p.add_argument('--epochs',type=int,default=250)
    a=p.parse_args();r=run(a.seed,epochs=a.epochs)
    for key in ('test_known','test_oov','confirmation_known','confirmation_oov','historical_greedy'):
        obj=r['results'][key]
        print(a.seed,key,'model',obj['model'],'fixed',obj['baselines']['e113_fixed_gate'],flush=True)
    print('took',r['seconds'],flush=True)