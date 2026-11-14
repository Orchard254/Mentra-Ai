"""E112: masked-letter spelling restoration, with every E111 parent frozen.

Research continuation of the E106 surrogate lineage, not E105/Academy.
Input is a fixed-length written word with '_' at each missing letter; positions
and total word length remain visible. Correct whole words supervise only holes.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, json, os, platform, random, re, sys, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mentra_e111'))
from e111_missing_word import load_e110_parent, MissingWordHead, fingerprint, sha_file, TRAIN, DEV, TEST, WORDS as E111_WORDS
from experiment import corpus, WORDS as E106_WORDS, MAX_LEN, ALPHABET
from e109_reverse_recovery import prepare_dataset as e109_data, snapshot_old
from e110_input_output import make_data as e110_data, use_router
from lesson_data import LESSONS

HARD_POS = ['blanket','kettle','crystal','brother','feather','bridge','capture','combine','calculate','escape','monitor','compare']
HARD_REV = ['exasperation','expensively']
HARD = sorted(set(HARD_POS+HARD_REV))
FAMILIAR = sorted(set(corpus(1301)[0])|set(HARD))
MASK=27
MAX_LEN=12


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_parents(seed=1301):
    parents,hashes,files,known=load_e110_parent(seed)
    cp=ROOT/'mentra_e111'/'results'/f'seed_{seed}'/'frozen_missing_word_head.pt'
    state=torch.load(cp,map_location='cpu',weights_only=True)
    if not state['scope'].startswith('E111 experimental closed-bank cloze') or state['seed']!=seed or state['parent_state_hashes']!=hashes:
        raise ValueError('E111 checkpoint ancestry or scope mismatch')
    head=MissingWordHead();head.load_state_dict(state['model_state_dict'],strict=True)
    if fingerprint(head)!=state['head_state_hash'] or tuple(state['candidate_words'])!=tuple(E111_WORDS):
        raise ValueError('E111 old cloze head corrupted')
    head.eval().requires_grad_(False)
    frozen=(*parents,head)
    baseline={k:fingerprint(m) for k,m in zip(('source','recognizer','pos','reverse','router','cloze'),frozen)}
    for name,hashvalue in hashes.items():
        if baseline[name]!=hashvalue:raise ValueError('Frozen parent hash changed')
    return frozen,baseline,{**files,'cloze':file_hash(cp)},known


def all_prior_word_forms():
    used=set(w.lower() for w in E106_WORDS)
    for seed in (81109,81110,81111):
        data,_=e109_data(seed)
        for arr in data.values():used.update(arr)
    for seed in (91010,91011,91012):
        data,_=e110_data(seed)
        for arr in data.values():used.update(arr)
    for sentence,_ in TRAIN+DEV+TEST:
        used.update(re.findall('[a-z]+',sentence.lower()))
    used.update(HARD)
    return used


def make_data(seed=112031):
    """Split *whole word types*; protect novel exams from ALL prior experiment words."""
    import cmudict
    previously=all_prior_word_forms()
    candidates=sorted({w.lower() for w in cmudict.words() if w.isascii() and w.isalpha() and
         4<=len(w)<=MAX_LEN and w.lower() not in previously})
    rng=random.Random(seed)
    by_len={n:[] for n in range(4,13)}
    for w in candidates:by_len[len(w)].append(w)
    new_train=[];new_dev=[];new_test=[]
    for n,arr in by_len.items():
        rng.shuffle(arr)
        assert len(arr)>210
        new_train.extend(arr[:100]);new_dev.extend(arr[100:114]);new_test.extend(arr[114:144])
    assert not (set(new_train)&set(new_dev) or set(new_train)&set(new_test) or set(new_dev)&set(new_test))
    assert not set(new_test)&previously
    assert not set(new_dev)&previously
    # Generated arbitrary spelling strings cannot be determined from masked
    # characters alone, but this is a useful negative control.
    nonce=[];exclusions=previously|set(new_train+new_dev+new_test)
    for n in range(4,13):
        chosen=set()
        while len(chosen)<30:
            s=''.join(rng.choices(ALPHABET,k=n))
            if s not in exclusions:chosen.add(s)
        nonce+=sorted(chosen);exclusions.update(chosen)
    return {'familiar':FAMILIAR,'hard':HARD,'new_train':sorted(new_train),'new_dev':sorted(new_dev),
            'new_test':sorted(new_test),'new_nonce':nonce}, {'data_seed':seed,'prior_word_types_excluded_from_new_exam':len(previously),'lexicon':'cmudict installed offline, not a pretrained LM'}


def mask_word(word,n,rng,contiguous=True):
    assert len(word)>=n
    if contiguous:
        start=rng.randint(0,len(word)-n)
        positions=list(range(start,start+n))
    else:positions=sorted(rng.sample(range(len(word)),n))
    xs=list(word)
    for i in positions:xs[i]='_'
    return ''.join(xs)


def reserved_patterns(data,seed):
    rng=random.Random(seed+1961)
    reserved={}
    for w in data['familiar']:
        reserved[w]={n:mask_word(w,n,rng,True) for n in (1,2,3)}
    return reserved


def tokenize_masked(words):
    arr=[]
    for w in words:
        w=w.lower()
        if not 4<=len(w)<=MAX_LEN or any(c not in ALPHABET+'_' for c in w):
            raise ValueError(f'Invalid word: {w}')
        arr.append([MASK if c=='_' else ALPHABET.index(c)+1 for c in w]+[0]*(MAX_LEN-len(w)))
    return torch.tensor(arr,dtype=torch.long)


def tokenize_targets(words):
    return torch.tensor([[ALPHABET.index(c)+1 for c in w]+[0]*(MAX_LEN-len(w)) for w in words],dtype=torch.long)


class MissingLetterHead(nn.Module):
    """A new bidirectional character predictor. Previously learned char weights fixed.

    Architectural bias: original word length and positions of '_' are supplied.
    Nonmissing letters are copied exactly at inference. Only holes score loss.
    """
    def __init__(self,hidden=48):
        super().__init__()
        self.mask_symbol=nn.Parameter(torch.zeros(16))
        self.positions=nn.Embedding(MAX_LEN,16)
        self.rnn=nn.GRU(16,hidden,batch_first=True,bidirectional=True)
        self.output=nn.Sequential(nn.LayerNorm(2*hidden),nn.Linear(2*hidden,64),nn.GELU(),nn.Linear(64,26))

    def forward(self,input_ids,frozen_chars):
        if input_ids.ndim!=2 or input_ids.shape[1]!=MAX_LEN:raise ValueError('Expected B x 12')
        with torch.no_grad():
            features=frozen_chars(input_ids.clamp(max=26))
        features=torch.where((input_ids==MASK).unsqueeze(-1),self.mask_symbol.view(1,1,-1),features)
        features=features+self.positions(torch.arange(MAX_LEN,device=input_ids.device)).unsqueeze(0)
        output,_=self.rnn(features)
        return self.output(output)


def reconstruct(model,source,words):
    x=tokenize_masked(words)
    with torch.no_grad():out=model(x,source.encoder.chars).argmax(-1)+1
    results=[]
    for i,w in enumerate(words):
        chars=list(w)
        for j,c in enumerate(chars):
            if c=='_':chars[j]=ALPHABET[int(out[i,j])-1]
        results.append(''.join(chars))
    return results


def exam(model,source,word_list,seed,name):
    rng=random.Random(seed+{1:313,2:519,3:771}[name])
    counts={};errors=[];samples=[]
    for n in (1,2,3):
        masked=[mask_word(w,n,rng,contiguous=(rng.random()<.75)) for w in word_list]
        predicted=[]
        for start in range(0,len(masked),256):predicted+=reconstruct(model,source,masked[start:start+256])
        correct=sum(a==b for a,b in zip(predicted,word_list))
        counts[str(n)]={'correct':correct,'total':len(word_list),'accuracy':round(correct/len(word_list),6)}
        for w,x,p in zip(word_list,masked,predicted):
            if len(samples)<18:samples.append({'masked':x,'target':w,'predicted':p,'correct':p==w})
            if p!=w and len(errors)<60:errors.append({'masked':x,'target':w,'predicted':p,'holes':n})
    total=len(word_list)*3;score=sum(v['correct'] for v in counts.values())
    return {'correct':score,'total':total,'accuracy':round(score/total,6),'by_missing_count':counts,'examples':samples,'failures':errors}


def exam_reserved(model,source,reserved,word_list):
    counts={};examples=[];failures=[]
    for n in (1,2,3):
        masked=[reserved[w][n] for w in word_list]
        predicted=[]
        for start in range(0,len(masked),256):predicted+=reconstruct(model,source,masked[start:start+256])
        correct=sum(a==b for a,b in zip(predicted,word_list))
        counts[str(n)]={'correct':correct,'total':len(word_list)}
        for w,m,p in zip(word_list,masked,predicted):
            obj={'masked':m,'expected':w,'predicted':p,'correct':p==w}
            if len(examples)<12:examples.append(obj)
            if p!=w and len(failures)<80:failures.append(obj)
    score=sum(v['correct'] for v in counts.values());total=3*len(word_list)
    return {'correct':score,'total':total,'accuracy':round(score/total,6),'by_missing_count':counts,'examples':examples,'failures':failures}


def model_cost(m):return sum(x.numel() for x in m.parameters())


def old_snapshot(parents,known):
    source,recognizer,pos,rev,router,cloze=parents
    from e108_novel_to_familiar import features as pos_features
    with torch.no_grad():
        seq=torch.tensor([[ALPHABET.index(c)+1 for c in w]+[0]*(MAX_LEN-len(w)) for w in known[:50]])
        z=source.encoder(seq)
        observed={'source':source(seq).detach().clone(),'word_recognition':recognizer(z).detach().clone(),
              'pos':pos(pos_features(source,recognizer,known[:50])).detach().clone()}
        from e109_reverse_recovery import predict_words
        observed['reverse_text']=predict_words(rev,source,known[:25])
        obs_router,_=use_router(router,source,rev,['COPY','REVERSE']*10,known[:20]);observed['routing']=obs_router
    return observed


def assert_equal_snapshots(a,b):
    for k in a:
        if isinstance(a[k],torch.Tensor):
            assert torch.equal(a[k],b[k]),f'Old output changed: {k}'
        else: assert a[k]==b[k],f'Old output changed: {k}'


def run(seed=1301,data_seed=112031,steps=700,output_root=None):
    torch.set_num_threads(1);t0=time.perf_counter()
    parents,hashes,files,known=load_parents(seed);source=parents[0]
    old=old_snapshot(parents,known)
    data,meta=make_data(data_seed)
    reserved=reserved_patterns(data,data_seed)
    train_words=data['new_train']+data['familiar']
    all_reserved={pattern for item in reserved.values() for pattern in item.values()}
    HARD_SET=set(data['hard']);known_set=set(data['familiar']);rng=random.Random(seed+230)
    x=[];y=[];target_count=0
    # Fixed training augmentation; reserved masked spellings NEVER appear here.
    for w in train_words:
        count=26 if w in HARD_SET else (12 if w in known_set else 3)
        for _ in range(count):
            for tries in range(25):
                n=rng.randint(1,3);masked=mask_word(w,n,rng,contiguous=rng.random()<.65)
                if masked not in all_reserved:break
            else:continue
            x.append(masked);y.append(w)
    assert not (all_reserved & set(x))
    xt=tokenize_masked(x);yt=tokenize_targets(y)
    torch.manual_seed(seed+112000)
    model=MissingLetterHead()
    before=fingerprint(model);opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.0001)
    best_dev=-1;best_step=0;best=None;updates=0
    dev=data['new_dev']
    for step in range(1,steps+1):
        idx=torch.randint(len(x),(128,))
        xx=xt[idx];yy=yt[idx]
        logits=model(xx,source.encoder.chars)
        at=xx==MASK
        labels=yy[at]-1
        loss=F.cross_entropy(logits[at],labels)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();updates+=1
        if step%35==0 or step==steps:
            model.eval()
            result=exam(model,source,dev,data_seed,1)
            if result['correct']>best_dev:
                best_dev=result['correct'];best_step=step;best={k:v.detach().clone() for k,v in model.state_dict().items()}
            model.train()
    model.load_state_dict(best,strict=True);model.eval().requires_grad_(False)
    assert before!=fingerprint(model) and updates==steps
    ret=exam_reserved(model,source,reserved,data['familiar'])
    hard=exam_reserved(model,source,reserved,data['hard'])
    new=exam(model,source,data['new_test'],data_seed,2)
    nonce=exam(model,source,data['new_nonce'],data_seed,3)
    dev_exam=exam(model,source,data['new_dev'],data_seed,1)
    after=old_snapshot(parents,known);assert_equal_snapshots(old,after)
    post={k:fingerprint(v) for k,v in zip(('source','recognizer','pos','reverse','router','cloze'),parents)}
    assert post==hashes and all(not p.requires_grad for m in parents for p in m.parameters())
    assert all(sha_file(ROOT/'mentra_e111'/'results'/f'seed_{seed}'/f)==file_hash(ROOT/'mentra_e111'/'results'/f'seed_{seed}'/f) for f in ['frozen_missing_word_head.pt','lexical_only.pt','lexical_plus_frozen_e106.pt'])
    dest=Path(output_root or HERE/'results')/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    checkpoint={'scope':'E112 masked letter spelling correction; E111 surrogate frozen, NOT Academy',
        'seed':seed,'data_seed':data_seed,'parent_hashes':hashes,'parent_files':files,
        'model_hash':fingerprint(model),'new_params':model_cost(model),'state_dict':model.state_dict()}
    torch.save(checkpoint,dest/'masked_letter_head.pt')
    # Verify persisted checkpoint and exact fingerprint.
    ck=torch.load(dest/'masked_letter_head.pt',weights_only=True,map_location='cpu');reload=MissingLetterHead()
    reload.load_state_dict(ck['state_dict'],strict=True);assert fingerprint(reload)==ck['model_hash']
    assert reconstruct(reload,source,[reserved[w][1] for w in data['hard']])==reconstruct(model,source,[reserved[w][1] for w in data['hard']])
    report={'experiment':'E112','parent':'E111 research surrogate, NOT E105 / official Academy',
        'seed':seed,'data':{k:len(v) for k,v in data.items()},'provenance':meta,
        'failed_word_priority':data['hard'],'hard_prior_pos':HARD_POS,'hard_prior_reverse':HARD_REV,
        'training_examples':len(x),'steps':steps,'best_dev_step':best_step,'best_dev_correct':best_dev,
        'params_new':model_cost(model),'params_frozen':sum(model_cost(m) for m in parents),
        'parents_frozen_and_retained':True,'hashes':hashes,'parent_files':files,'head_hash':fingerprint(model),
        'eval':{'familiar_reserved':ret,'failed_words_reserved':hard,'new_word_types':new,'nonce_strings':nonce,'development':dev_exam},
        'time_seconds':round(time.perf_counter()-t0,3),'torch':torch.__version__,'python':platform.python_version(),
        'limitations':['Known total word length and mask positions; no deletion-position inference',
                       'New word types have no unique spelling solution from masked input alone',
                       'Reversal/POS/cloze errors are different tasks from missing letters',
                       'No protected external blind exam or formal Academy promotion']}
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    return report


def load_head(seed=1301,root=None):
    parents,hashes,_,_=load_parents(seed)
    path=Path(root or HERE/'results')/f'seed_{seed}'/'masked_letter_head.pt'
    obj=torch.load(path,weights_only=True,map_location='cpu')
    if obj['seed']!=seed or obj['parent_hashes']!=hashes:raise ValueError('Parent lineage mismatch')
    m=MissingLetterHead();m.load_state_dict(obj['state_dict'],strict=True)
    if fingerprint(m)!=obj['model_hash']:raise ValueError('Tampered new head')
    return parents[0],m.eval().requires_grad_(False)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=1301)
    ap.add_argument('--data-seed',type=int,default=112031)
    ap.add_argument('--steps',type=int,default=700)
    ap.add_argument('--output-root',type=Path,default=HERE/'results')
    args=ap.parse_args();r=run(args.seed,args.data_seed,args.steps,args.output_root)
    print(json.dumps({k:v['correct'] for k,v in r['eval'].items()},indent=2));print('Head:',r['head_hash'],'time',r['time_seconds'])