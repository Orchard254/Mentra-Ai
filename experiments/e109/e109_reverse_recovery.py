"""E109 research: supervised reversal correction on a frozen E106/E108 surrogate.

Input: reversed word spelling (e.g. 'licnep'); target: the correct spelling
('pencil'). We supply *only word-level pairs*, not position/pointer labels.

The neural head learns alignment among input positions; copying a character
from an attended input position is an explicitly supplied architectural bias.
No hard-coded str[::-1] is used by the model during inference. This is NOT
proof of generic reversal outside observed length families or semantics.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,random,sys,time,platform
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
E106=ROOT/'mentra_e106'
E108=ROOT/'mentra_e108'
# The downloadable bundle preserves the previous local folder names. When run
# from GitHub's experiments tree, the sibling directories are e106 and e108.
if not (E106/'experiment.py').exists():E106=ROOT/'e106'
if not (E108/'e108_novel_to_familiar.py').exists():E108=ROOT/'e108'
if not (E106/'experiment.py').exists() or not (E108/'e108_novel_to_familiar.py').exists():
    raise FileNotFoundError('Need exact E106 and E108 experiment sources/checkpoints; never initialize replacements')
sys.path.insert(0,str(E106));sys.path.insert(0,str(E108))
from experiment import LexicalStage, RecognitionHead, tokenize, tensors, corpus, WORDS, MAX_LEN, fingerprint # noqa
from e108_novel_to_familiar import POSHead, features as prior_pos_features # noqa
LENGTHS=range(4,13)


def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_parent(seed,split_seed=17,parent_root=None,role_root=None):
    p=(Path(parent_root) if parent_root else E106/'results')/f'seed_{seed}'
    rp=(Path(role_root) if role_root else E108/'results')/f'source_{seed}_split_{split_seed}'
    a=torch.load(p/'frozen_source.pt',weights_only=True,map_location='cpu')
    b=torch.load(p/'frozen_head.pt',weights_only=True,map_location='cpu')
    c=torch.load(rp/'pos_head.pt',weights_only=True,map_location='cpu')
    if (a['scope'],b['scope'],c['scope'])!=('surrogate NOT E105','surrogate NOT E105','E108 research: E106 surrogate, not E105'):
        raise ValueError('Unexpected model lineage: NOT E105 and only E108 stage-A')
    if a['seed']!=b['seed'] or a['seed']!=seed or c['source_seed']!=seed or c['split_seed']!=split_seed:
        raise ValueError('Mixed checkpoint seeds')
    source=LexicalStage(len(a['vocab']));source.load_state_dict(a['state_dict'],strict=True)
    recognizer=RecognitionHead(len(a['vocab']));recognizer.load_state_dict(b['state_dict'],strict=True)
    pos=POSHead();pos.load_state_dict(c['state_dict'],strict=True)
    expected={'source':a['frozen_source_sha256'],'recognizer':c['parent_head_state_sha'],'pos':c['stage_a_state_sha']}
    measured={'source':fingerprint(source),'recognizer':fingerprint(recognizer),'pos':fingerprint(pos)}
    if measured!=expected or b['source_sha256']!=expected['source'] or c['parent_source_state_sha']!=expected['source']:
        raise ValueError('Parent-state checksum mismatch')
    for module in (source,recognizer,pos):
        module.eval()
        for param in module.parameters():param.requires_grad_(False)
    return (source,recognizer,pos),expected,{'source':sha_file(p/'frozen_source.pt'), 'recognizer':sha_file(p/'frozen_head.pt'), 'pos':sha_file(rp/'pos_head.pt')},list(a['vocab'])


class ReversalPointer(nn.Module):
    """Trainable length-conditioned alignment; no target character/position at inference.

    Uses *frozen* E106 character embeddings as input features, no changes to
    original E106 or E108 weights. Explicit copy-pointer inductive bias is
    disclosed; learns the alignment from word-level correct-spelling targets.
    """
    def __init__(self,hidden=48):
        super().__init__()
        self.target_position=nn.Embedding(MAX_LEN,hidden)
        self.source_position=nn.Embedding(MAX_LEN,hidden)
        self.query_length=nn.Embedding(MAX_LEN+1,hidden)
        self.key_chars=nn.Linear(16,hidden,bias=False)
        self.query_norm=nn.LayerNorm(hidden)
        self.key_norm=nn.LayerNorm(hidden)
        self.scale=hidden**-.5

    def forward(self,x,frozen_char_embedding):
        if x.ndim!=2 or x.shape[1]!=MAX_LEN:raise ValueError('Expected token IDs [batch,12]')
        B,L=x.shape;device=x.device
        lens=(x!=0).sum(dim=1)
        pos=torch.arange(L,device=device)
        with torch.no_grad():embedded=frozen_char_embedding(x)
        keys=self.key_norm(self.source_position(pos)[None,:,:]+self.key_chars(embedded))
        queries=self.query_norm(self.target_position(pos)[None,:,:]+self.query_length(lens)[:,None,:])
        scores=torch.bmm(queries,keys.transpose(1,2))*self.scale
        srcmask=(pos[None,:]>=lens[:,None])
        scores=scores.masked_fill(srcmask[:,None,:],-1e6)
        weights=scores.softmax(dim=-1)
        # Trainable attention, but letters are copied from source positions.
        classes=torch.zeros(B,L,27,device=device,dtype=weights.dtype)
        classes.scatter_add_(2,x[:,None,:].expand(-1,L,-1),weights)
        return classes,lens,weights


def loss_from_pairs(model,source,inputs,targets):
    probs,lens,_=model(inputs,source.encoder.chars)
    gold=probs.gather(-1,targets.unsqueeze(-1)).squeeze(-1).clamp_min(1e-9)
    valid=(targets!=0)
    return -(gold.log()[valid]).mean()


def tokenize_words(words):return torch.tensor([tokenize(w) for w in words],dtype=torch.long)


def decode_ids(token_row):
    chars='abcdefghijklmnopqrstuvwxyz'
    return ''.join(chars[int(x)-1] for x in token_row if int(x)>0)


def predict_words(model,source,reversed_words):
    x=tokenize_words(reversed_words)
    with torch.no_grad():probs,lens,_=model(x,source.encoder.chars)
    pred=probs.argmax(-1)
    return [decode_ids(pred[i,:int(lens[i])]) for i in range(len(reversed_words))]


def prepare_dataset(seed=81109,limit_extra_train=450):
    import cmudict
    # Data are selected and split by lexical word type before the reversal pairs
    # are generated. OOV source and earlier E108 study items are excluded from
    # new dev and final test material, eliminating those exact previous labels.
    known=list(corpus(1301)[0]);all_source={x.lower() for x in WORDS}
    external=set()
    for fn in ('novel_labeled_words.csv','familiar_evaluation_only.csv'):
        with (E108/fn).open() as f:
            reader=csv.DictReader(f)
            external.update(row['word'].lower() for row in reader)
    other=sorted({w.lower() for w in cmudict.words() if w.isascii() and w.isalpha() and
                4<=len(w)<=MAX_LEN and w.lower() not in all_source and w.lower() not in external})
    rnd=random.Random(seed)
    grouped={n:[] for n in LENGTHS}
    for w in other:grouped[len(w)].append(w)
    tr=list(known);dev=[];test=[]
    # Balanced lengths in novel words, fixed across source seeds.
    for n in LENGTHS:
        arr=grouped[n];rnd.shuffle(arr)
        tr.extend(arr[:limit_extra_train//9])
        dev.extend(arr[limit_extra_train//9:limit_extra_train//9+10])
        test.extend(arr[limit_extra_train//9+10:limit_extra_train//9+25])
    assert len(set(tr+dev+test))==len(tr+dev+test)
    # Novel strings, not in training or held-out real word lists; no linguistic
    # meaning is attached to nonce words. They test copying/ordering patterns.
    excluded=set(tr+dev+test);nonce=[]
    for n in LENGTHS:
        chosen=set()
        while len(chosen)<15:
            w=''.join(rnd.choices('abcdefghijklmnopqrstuvwxyz',k=n))
            if w not in excluded and w not in chosen and w!=w[::-1]:chosen.add(w)
        nonce.extend(sorted(chosen));excluded|=chosen
    # Alternative reversed strings (not just training word equality) also disjoint.
    for s in (tr,dev,test,nonce):
        assert len(s)==len(set(s))
    tr,dev,test,nonce=map(sorted,(tr,dev,test,nonce))
    return {'train':tr,'development':dev,'heldout_real':test,'heldout_nonce':nonce}, {'cmudict_source':'installed offline cmudict package','dataset_seed':seed,'known_prior_words':len(known)}


def exam(model,source,words,show=8):
    inputs=[w[::-1] for w in words]
    predictions=predict_words(model,source,inputs)
    good=sum(a==b for a,b in zip(predictions,words))
    failures=[{'reversed':s,'gold':w,'prediction':p} for s,w,p in zip(inputs,words,predictions) if w!=p]
    return {'correct':good,'total':len(words),'accuracy':round(good/len(words),5),'examples':[
        {'reversed':inputs[i],'gold':words[i],'prediction':predictions[i]} for i in range(min(show,len(words)))],
        'failures':failures}


def snapshot_old(source,old,pos,known):
    # Audit previously learned labels as well as original E106 word identities.
    with torch.no_grad():
        x=tokenize_words(known)
        latent=source.encoder(x)
        return {'source_logits':source(x).clone(),'recognition':old(latent).clone(),
                'pos':pos(prior_pos_features(source,old,known)).clone()}


def run(seed=1301,steps=450,output_dir='results',data_seed=81109):
    torch.set_num_threads(1);start=time.perf_counter()
    parent,original_hash,parent_files,known=load_parent(seed)
    source,old,pos=parent
    extra=[]
    for fn in ('novel_labeled_words.csv','familiar_evaluation_only.csv'):
        with (E108/fn).open(newline='',encoding='utf8') as f:
            extra.extend(row['word'] for row in csv.DictReader(f))
    retention_words=list(dict.fromkeys(known+extra))
    reference=snapshot_old(source,old,pos,retention_words)
    data,meta=prepare_dataset(data_seed)
    torch.manual_seed(seed+6109)
    model=ReversalPointer();opt=torch.optim.Adam(model.parameters(),lr=.008)
    train=data['train'];rng=random.Random(seed+99)
    # deterministic train ordering, no replacement leakage into development/test
    X=tokenize_words([w[::-1] for w in train]);Y=tokenize_words(train)
    dev_x=data['development'];best=None;best_dev=-1
    for step in range(1,steps+1):
        batch=torch.tensor([rng.randrange(len(train)) for _ in range(96)])
        loss=loss_from_pairs(model,source,X[batch],Y[batch]);opt.zero_grad();loss.backward()
        opt.step()
        if step%25==0 or step==steps:
            dev_accuracy=exam(model,source,dev_x,show=0)['accuracy']
            if dev_accuracy>best_dev:best_dev=dev_accuracy;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best,strict=True)
    for param in model.parameters():param.requires_grad_(False)
    model.eval()
    final={k:exam(model,source,data[k]) for k in ('train','development','heldout_real','heldout_nonce')}
    after=snapshot_old(source,old,pos,retention_words)
    assert all(torch.equal(reference[k],after[k]) for k in reference),'Older predictions changed'
    assert original_hash=={'source':fingerprint(source),'recognizer':fingerprint(old),'pos':fingerprint(pos)}
    assert all(not p.requires_grad for parent in (source,old,pos,model) for p in parent.parameters())
    output=Path(output_dir)/f'seed_{seed}';output.mkdir(parents=True,exist_ok=True)
    file=output/'frozen_reverse_head.pt'
    torch.save({'scope':'E109 reversal correction ONLY on E106 surrogate; no official Mentra promotion',
                'state_dict':model.state_dict(),'seed':seed,'data_seed':data_seed,'parent_state_hashes':original_hash,
                'source_checkpoint_file_hashes':parent_files,'train_word_digest':hashlib.sha256('\n'.join(train).encode()).hexdigest(),
                'dev_word_digest':hashlib.sha256('\n'.join(dev_x).encode()).hexdigest(),
                'heldout_real_word_digest':hashlib.sha256('\n'.join(data['heldout_real']).encode()).hexdigest(),
                'learned_head_hash':fingerprint(model),'selected_by':'development accuracy only'},file)
    stored=torch.load(file,weights_only=True,map_location='cpu');restored=ReversalPointer();restored.load_state_dict(stored['state_dict'],strict=True);restored.eval()
    for p in restored.parameters():p.requires_grad_(False)
    assert fingerprint(restored)==fingerprint(model)
    assert predict_words(restored,source,['licnep','nedrag','elppa'])==predict_words(model,source,['licnep','nedrag','elppa'])
    report={'seed':seed,'steps_budget':steps,'batch_size':96,'best_dev_accuracy':best_dev,'train_size':len(train),'new_trainable_params':sum(p.numel() for p in model.parameters()),
            'frozen_parent_params':sum(p.numel() for parent in (source,old,pos) for p in parent.parameters()),
            'parents_unchanged':True,'older_predictions_exactly_unchanged':True,'older_probe_words':len(retention_words),'parent_states':original_hash,'parent_files':parent_files,
            'new_head_sha':fingerprint(model),'checkpoint_file_sha256':sha_file(file),'dataset':meta,'evaluation':final,
            'training_seconds':round(time.perf_counter()-start,3),'torch':torch.__version__,'python':platform.python_version(),
            'limits':['E106 frozen SURROGATE, not E105 nor official Mentra student','Explicit pointer copying architecture; only alignment learned','Word-level labels only; no pointer/position gold labels','Exact word-type disjoint splits for novel tests','Lengths 4-12 represented in train; no extrapolation to unseen lengths','Prior E106 and E108 POS preserved, prior E108 failed adapter excluded','Python direct reversal is a perfect symbolic baseline','Development set used for checkpoint selection, not an independently sealed exam']}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=1301)
    parser.add_argument('--steps',type=int,default=450)
    parser.add_argument('--output-dir',default=str(HERE/'results'))
    args=parser.parse_args()
    report=run(args.seed,args.steps,args.output_dir)
    print(json.dumps({key:report['evaluation'][key]['accuracy'] for key in report['evaluation']}|{'seed':args.seed,'training_seconds':report['training_seconds']},indent=2))

if __name__=='__main__':main()