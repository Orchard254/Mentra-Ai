"""E111: teach fixed-bank missing-word completion using E110 frozen surrogate.

This is a closed-choice lexical completion experiment, not unrestricted NLP or
qualified single-student Academy learning. Earlier E106/E108/E109/E110 weights
are restored exactly and never updated; only a new sentence-cloze module learns.
"""
from __future__ import annotations
import hashlib, json, random, re, sys, time, copy, platform
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from lesson_data import LESSONS,items

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mentra_e110'))
from e110_input_output import load_frozen, InputOutputRouter, use_router, fingerprint, sha_file
from e109_reverse_recovery import snapshot_old,predict_words
from experiment import LexicalStage
WORDS=tuple(sorted(LESSONS)); MAX_TOK=28
TRAIN=items('train'); DEV=items('dev'); TEST=items('test')
N=len(WORDS)


def load_e110_parent(seed=1301):
    models,hashes,files,known=load_frozen(seed)
    folder=ROOT/'mentra_e110'/'results'/f'seed_{seed}'
    payload=torch.load(folder/'frozen_input_output_router.pt',map_location='cpu',weights_only=True)
    if not payload['scope'].startswith('E110 conditional input/output router;') or payload['seed']!=seed:
        raise ValueError('Wrong E110 parent scope/seed')
    if payload['parent_hashes']!=hashes:
        raise ValueError('E110 parent mismatch')
    router=InputOutputRouter();router.load_state_dict(payload['state_dict'],strict=True)
    if fingerprint(router)!=payload['router_hash']:
        raise ValueError('Tampered E110 parent router')
    router.eval();router.requires_grad_(False)
    old=(*models,router)
    new_hashes={**hashes,'router':payload['router_hash']}
    new_files={**files,'router':sha_file(folder/'frozen_input_output_router.pt')}
    assert not any(p.requires_grad for m in old for p in m.parameters())
    return old,new_hashes,new_files,known


def tokenize_sentence(sentence):
    if sentence.count('[MASK]')!=1:raise ValueError('Sentence needs exactly one mask')
    raw=re.findall(r'\[MASK\]|[a-zA-Z]+',sentence)
    raw=[w.lower() if w!='[MASK]' else '[MASK]' for w in raw]
    if len(raw)>MAX_TOK:raise ValueError('Sentence too long')
    return raw


def tokenize_word(w):
    if not w.isalpha():raise ValueError('Bad token')
    s=w.lower()[:12]
    return [ord(c)-96 for c in s]+[0]*(12-len(s))


def make_features(source,sentences):
    """Each non-mask word becomes a *frozen previously learned* E106 vector.
    The target word itself is never present in the input. New layer has separate
    mask/position features and learns to use the preceding/following context.
    """
    toks=[tokenize_sentence(s) for s in sentences]
    flat=[];positions=[]
    for t in toks:
        positions.append(t.index('[MASK]'))
        flat.extend([x for x in t if x!='[MASK]'])
    with torch.no_grad():
        vectors=source.encoder(torch.tensor([tokenize_word(s) for s in flat],dtype=torch.long))
    tensor=torch.zeros(len(toks),MAX_TOK,64);lens=[];offset=0
    for i,words in enumerate(toks):
        lens.append(len(words));non=sum(w!='[MASK]' for w in words)
        for j,w in enumerate(words):
            if w!='[MASK]':tensor[i,j]=vectors[offset];offset+=1
    assert offset==len(flat)
    return tensor,torch.tensor(positions),torch.tensor(lens)


class MissingWordHead(nn.Module):
    def __init__(self,dim=64,hidden=48):
        super().__init__()
        self.mask=nn.Parameter(torch.randn(dim)*.02)
        self.pos=nn.Embedding(MAX_TOK,dim)
        self.rnn=nn.GRU(dim,hidden,bidirectional=True,batch_first=True)
        self.output=nn.Sequential(nn.LayerNorm(2*hidden),nn.Linear(2*hidden,64),nn.Tanh(),nn.Linear(64,N))
    def forward(self,x,mask,lens):
        if x.shape[1]!=MAX_TOK:raise ValueError('Wrong sentence length')
        seq=x+self.pos(torch.arange(MAX_TOK))[None,:,:]
        seq=seq.clone();seq[torch.arange(len(x)),mask,:]=self.mask+self.pos(mask)
        packed=nn.utils.rnn.pack_padded_sequence(seq,lens.cpu(),batch_first=True,enforce_sorted=False)
        packed_out,_=self.rnn(packed)
        out,_=nn.utils.rnn.pad_packed_sequence(packed_out,batch_first=True,total_length=MAX_TOK)
        # The task is to choose the exact word for this blank using full bidirectional context.
        return self.output(out[torch.arange(len(x)),mask])


def feature_sets(source):return {name:make_features(source,[s for s,_ in arr]) for name,arr in [('train',TRAIN),('dev',DEV),('test',TEST)]}

def targets(rows):return torch.tensor([WORDS.index(w) for _,w in rows],dtype=torch.long)

def evaluate(model,features,data,save_examples=True):
    model.eval()
    with torch.no_grad():logits=model(*features); pred=logits.argmax(-1).tolist()
    rows=[]
    for (sentence,gold),idx in zip(data,pred):rows.append({'sentence':sentence,'expected':gold,'predicted':WORDS[idx], 'correct':WORDS[idx]==gold})
    correct=sum(e['correct'] for e in rows)
    groups={w:{'correct':sum(e['correct'] for e in rows if e['expected']==w),
               'total':sum(e['expected']==w for e in rows)} for w in WORDS}
    return {'correct':correct,'total':len(data),'accuracy':round(correct/len(data),5),'per_word':groups,
            'mistakes':[e for e in rows if not e['correct']], 'predictions':rows if save_examples else rows[:5]}


def train_head(features,seed,steps=950,dev_every=25):
    torch.manual_seed(seed+11000);rng=random.Random(seed+800)
    head=MissingWordHead();optim=torch.optim.AdamW(head.parameters(),lr=.007,weight_decay=.0005)
    train_x,train_mask,train_lens=features['train'];dev=features['dev']
    train_y=targets(TRAIN);dev_y=targets(DEV)
    before=fingerprint(head);best=0;best_state=None;best_step=0;updates=0
    for step in range(steps):
        idx=torch.tensor([rng.randrange(len(TRAIN)) for _ in range(48)])
        head.train();pred=head(train_x[idx],train_mask[idx],train_lens[idx]);loss=F.cross_entropy(pred,train_y[idx])
        optim.zero_grad(set_to_none=True);loss.backward();optim.step();updates+=1
        if (step+1)%dev_every==0:
            head.eval()
            with torch.no_grad():correct=(head(*dev).argmax(-1)==dev_y).sum().item()
            if best_state is None or correct>best:
                best=correct;best_step=step+1;best_state=copy.deepcopy(head.state_dict())
    assert fingerprint(head)!=before and updates==steps
    head.load_state_dict(best_state,strict=True);head.eval();head.requires_grad_(False)
    return head,{'updates':updates,'selected_step':best_step,'dev_best_correct':best,'trainable_parameters':sum(p.numel() for p in head.parameters())}


def tfidf_baseline():
    train_text=[s.replace('[MASK]','') for s,_ in TRAIN];test_text=[s.replace('[MASK]','') for s,_ in TEST]
    vec=TfidfVectorizer(ngram_range=(1,2),lowercase=True,sublinear_tf=True)
    x=vec.fit_transform(train_text);z=vec.transform(test_text)
    model=LogisticRegression(max_iter=2000,C=30)
    model.fit(x,[w for _,w in TRAIN]);pred=model.predict(z).tolist()
    return {'correct':sum(x==gold for x,(_,gold) in zip(pred,TEST)),'total':len(TEST),
            'accuracy':round(sum(x==gold for x,(_,gold) in zip(pred,TEST))/len(TEST),5),
            'wrong':[{'sentence':s,'expected':w,'predicted':p} for p,(s,w) in zip(pred,TEST) if p!=w]}


def check_data():
    assert N==12 and len(TRAIN)==96 and len(DEV)==24 and len(TEST)==48
    all_sentences=[s.lower() for data in (TRAIN,DEV,TEST) for s,_ in data]
    assert len(set(all_sentences))==len(all_sentences)
    for sentence,word in TRAIN+DEV+TEST:
        assert sentence.count('[MASK]')==1 and word not in tokenize_sentence(sentence)
    return True


def run(seed=1301,output_dir=None,steps=950):
    check_data();torch.set_num_threads(1);start=time.perf_counter()
    parents,parent_hashes,parent_files,known=load_e110_parent(seed)
    source,recognizer,pos,reverse,router=parents
    initial_old=snapshot_old(source,recognizer,pos,known)
    commands=['COPY','REVERSE','KEEP SAME','READ BACKWARDS']
    probe=['pencil','garden','banana','capture']
    old_io=use_router(router,source,reverse,commands,probe)
    old_reverse=predict_words(reverse,source,['licnep','nedrag','elppa'])
    feat=feature_sets(source)
    head,train_stats=train_head(feat,seed,steps)
    exams={part:evaluate(head,feat[part],data) for part,data in [('train',TRAIN),('dev',DEV),('test',TEST)]}
    after=snapshot_old(source,recognizer,pos,known)
    assert all(torch.equal(initial_old[k],after[k]) for k in initial_old)
    assert old_io==use_router(router,source,reverse,commands,probe)
    assert old_reverse==predict_words(reverse,source,['licnep','nedrag','elppa'])
    assert all(fingerprint(model)==parent_hashes[k] for model,k in zip(parents,['source','recognizer','pos','reverse','router']))
    assert all(not p.requires_grad for model in (*parents,head) for p in model.parameters())
    folder=Path(output_dir or HERE/'results')/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    checkpoint=folder/'frozen_missing_word_head.pt'
    dataset_hash=hashlib.sha256(json.dumps(LESSONS,sort_keys=True).encode()).hexdigest()
    payload={'scope':'E111 experimental closed-bank cloze; actual E110 surrogate parents retained','seed':seed,
             'parent_state_hashes':parent_hashes,'parent_file_sha256':parent_files,'head_state_hash':fingerprint(head),
             'dataset_sha256':dataset_hash,'candidate_words':list(WORDS),'model_state_dict':head.state_dict()}
    torch.save(payload,checkpoint)
    restored=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert restored['parent_state_hashes']==parent_hashes and restored['dataset_sha256']==dataset_hash
    copy_head=MissingWordHead();copy_head.load_state_dict(restored['model_state_dict'],strict=True);copy_head.eval()
    assert fingerprint(copy_head)==restored['head_state_hash']
    assert evaluate(copy_head,feat['test'],TEST)['correct']==exams['test']['correct']
    report={'name':'E111','seed':seed,'words':list(WORDS),'source':'E110 frozen surrogate, not accepted Mentra Academy/E105',
      'frozen_parameters':sum(p.numel() for model in parents for p in model.parameters()),
      'new_parameters':sum(p.numel() for p in head.parameters()), 'freeze_verified':True,
      'old_predictions_unchanged':True,'old_hashes':parent_hashes,'parent_file_sha256':parent_files,
      'dataset_sha256':dataset_hash,'head_hash':fingerprint(head),'head_checkpoint_sha256':sha_file(checkpoint),
      'training':train_stats,'examinations':exams,'elapsed_seconds':round(time.perf_counter()-start,3),
      'python':platform.python_version(),'torch':torch.__version__,
      'limitations':['Closed 12-word answer vocabulary. Cannot generate arbitrary missing words.',
                     'Held-out templates share words/cues with training examples; no external independent sealed test.',
                     'Each word appears as a training target; held-out evaluation tests *sentence* generalization only.',
                     'E106/E108/E109/E110 are exploratory surrogate weights, not accepted Academy single-student lineage.',
                     'Some natural-language blanks admit multiple plausible answers; scoring uses exact authored target.',
                     'No demonstrated sentence semantics, missing-token discovery in open text or broad NLP.']}
    (folder/'report.json').write_text(json.dumps(report,indent=2,default=str))
    return report

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=1301);p.add_argument('--steps',type=int,default=950);p.add_argument('--output',type=Path,default=HERE/'results')
 args=p.parse_args();r=run(args.seed,args.output,args.steps)
 print(json.dumps({'seed':r['seed'],'train':r['examinations']['train']['accuracy'],'dev':r['examinations']['dev']['accuracy'],
                   'test':r['examinations']['test']['accuracy'],'new_parameters':r['new_parameters'],
                   'frozen':r['frozen_parameters'],'seconds':r['elapsed_seconds'],'selected':r['training']['selected_step']}))