"""E108: teach grammar labels to words unseen by E106, adapt on familiar unlabeled words.

Research only: uses the genuine saved E106 surrogate parent weights, NOT missing E105
weights or an officially accepted Mentra Academy checkpoint. No parent is changed.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, random, sys, time, platform
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
E106=HERE.parent/'mentra_e106'
if not (E106/'experiment.py').exists(): E106=HERE.parent/'e106'
if not (E106/'experiment.py').exists(): raise FileNotFoundError('Need original E106 experiment.py, not retraining surrogate')
sys.path.insert(0,str(E106))
from experiment import LexicalStage, RecognitionHead, tokenize, corpus, fingerprint, corrupt, ALPHABET  # noqa: E402
LABELS=('NOUN','VERB')

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def rows(p):
    with Path(p).open(encoding='utf8', newline='') as f:
        rdr=csv.DictReader(f)
        if rdr.fieldnames != ['word','label']: raise ValueError('Expected word,label only')
        out=[(r['word'].lower().strip(),r['label'].upper().strip()) for r in rdr]
    if len(set(x for x,_ in out))!=len(out) or any(y not in LABELS for _,y in out):
        raise ValueError('Duplicate word or invalid label')
    return out

class POSHead(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(175,32),nn.Tanh(),nn.Linear(32,2))
    def forward(self,x):return self.net(x)

class UnlabeledAdapter(nn.Module):
    """New, isolated adapter on top of a frozen supervised head."""
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(175,24),nn.Tanh(),nn.Linear(24,2))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x)

def load_e106(path):
    p=Path(path)
    source_data=torch.load(p/'frozen_source.pt',map_location='cpu',weights_only=True)
    head_data=torch.load(p/'frozen_head.pt',map_location='cpu',weights_only=True)
    if source_data['scope']!='surrogate NOT E105' or head_data['scope']!='surrogate NOT E105':
        raise ValueError('Wrong provenance')
    if source_data['seed'] != head_data['seed']: raise ValueError('Mixed seeds')
    vocab=source_data['vocab']
    src=LexicalStage(len(vocab));src.load_state_dict(source_data['state_dict'],strict=True)
    old=RecognitionHead(len(vocab));old.load_state_dict(head_data['state_dict'],strict=True)
    if fingerprint(src)!=source_data['frozen_source_sha256'] or fingerprint(src)!=head_data['source_sha256']:
        raise ValueError('Source fingerprint mismatch')
    for net in [src,old]:
        for param in net.parameters():param.requires_grad_(False)
        net.eval()
    return src,old,vocab,source_data['seed']

def features(src,old,words):
    if not all(isinstance(w,str) for w in words):
        raise TypeError('Unlabeled input must be bare words (strings), never (word,label) pairs')
    x=torch.tensor([tokenize(w) for w in words],dtype=torch.long)
    with torch.no_grad():
        z=src.encoder(x)
        return torch.cat([z, F.softmax(old(z),dim=-1)],dim=-1)

def splits(novel,familiar,seed):
    rng=random.Random(seed)
    tr=[];external_eval=[];fam_adapt=[];fam_inductive=[]
    for label in LABELS:
        n=[(w,y) for w,y in novel if y==label];f=[(w,y) for w,y in familiar if y==label]
        rng.shuffle(n);rng.shuffle(f)
        tr+=n[:8];external_eval+=n[8:]
        fam_adapt+=f[:12];fam_inductive+=f[12:]
    for lst in [tr,external_eval,fam_adapt,fam_inductive]:rng.shuffle(lst)
    assert [len(z) for z in (tr,external_eval,fam_adapt,fam_inductive)]==[16,4,24,12]
    assert len({w for coll in (tr,external_eval,fam_adapt,fam_inductive) for w,_ in coll})==56
    return tr,external_eval,fam_adapt,fam_inductive

def teach_pos(src,old,labeled,seed,steps=600):
    if len(labeled)!=16: raise ValueError('Expected 16 labeled new words')
    x=features(src,old,[w for w,_ in labeled])
    y=torch.tensor([LABELS.index(c) for _,c in labeled])
    torch.manual_seed(seed)
    head=POSHead();opt=torch.optim.Adam(head.parameters(),lr=.015)
    for _ in range(steps):
        loss=F.cross_entropy(head(x),y)
        opt.zero_grad();loss.backward();opt.step()
    for p in head.parameters():p.requires_grad_(False)
    head.eval()
    return head

def predict(src,old,head,labeled,adapter=None):
    x=features(src,old,[w for w,_ in labeled]);y=[LABELS.index(c) for _,c in labeled]
    with torch.no_grad():
        logits=head(x)+(adapter(x) if adapter is not None else 0)
        scores=logits.softmax(-1);pred=scores.argmax(-1).tolist();conf=scores.max(-1).values.tolist()
    return {'correct':sum(a==b for a,b in zip(pred,y)),'total':len(y),
            'predictions':[{'word':w,'gold':label,'predicted':LABELS[p],
                            'confidence':round(float(c),5)} for (w,label),p,c in zip(labeled,pred,conf)]}

def adapt_without_pos_labels(src,old,teacher,unlabeled_words,seed,steps=200):
    """Stage B sees ONLY words; teacher is frozen and gives pseudo-probabilities.

    The consistency objective is deliberately limited. It cannot inject grammar
    ground truth. No gold POS label, category vocabulary or labeled replay appears.
    """
    if len(unlabeled_words)!=24 or len(set(unlabeled_words))!=24:
        raise ValueError('Expected 24 unique unlabeled words')
    x=features(src,old,unlabeled_words)
    with torch.no_grad():
        teach_probs=teacher(x).softmax(-1)
        pseudo=teach_probs.argmax(-1)
        conf=teach_probs.max(-1).values
        eligible=conf>=.70
    torch.manual_seed(seed+347)
    adapter=UnlabeledAdapter(); opt=torch.optim.Adam(adapter.parameters(),lr=.004)
    rng=random.Random(seed*79+31)
    for step in range(steps):
        # Unlabeled consistency across a perturbed spelling; never reveal gold.
        kinds=['missing','swap','wrong']
        aug=[corrupt(w,kinds[rng.randrange(len(kinds))],rng) for w in unlabeled_words]
        xx=features(src,old,aug)
        clean_logits=teacher(x)+adapter(x)
        aug_logits=teacher(xx)+adapter(xx)
        # Pseudo labels only from the frozen Stage-A teacher; regularization
        # makes branch auditable without modifying old source or Stage-A model.
        if eligible.any():
            loss=F.cross_entropy(aug_logits[eligible], pseudo[eligible])
        else:
            loss=F.kl_div(F.log_softmax(aug_logits,-1),teach_probs,reduction='batchmean')
        kl=F.kl_div(F.log_softmax(clean_logits,-1),teach_probs,reduction='batchmean')
        loss=loss + .4*kl + .1*F.mse_loss(F.softmax(clean_logits,-1),F.softmax(aug_logits,-1))
        opt.zero_grad();loss.backward();opt.step()
    for p in adapter.parameters():p.requires_grad_(False)
    adapter.eval()
    return adapter,{'pseudo_labels_confident':int(eligible.sum()),'unlabeled_input_count':len(unlabeled_words),
                    'pseudo_noun':int((pseudo==0).sum()),'pseudo_verb':int((pseudo==1).sum()),
                    'steps':steps,'gold_pos_labels_seen':0}

def edit_baseline(labeled,test):
    def distance(s,t):
        a=list(range(len(t)+1))
        for i,x in enumerate(s,1):
            b=[i]+[0]*len(t)
            for j,y in enumerate(t,1):b[j]=min(b[j-1]+1,a[j]+1,a[j-1]+(x!=y))
            a=b
        return a[-1]
    preds=[]
    for w,_ in test:
        d=[distance(w,z) for z,_ in labeled];preds.append(LABELS.index(labeled[d.index(min(d))][1]))
    return {'correct':sum(i==LABELS.index(l) for i,(_,l) in zip(preds,test)),'total':len(test)}

def random_frozen_baseline(labeled,test,seed):
    torch.manual_seed(seed+700)
    src=LexicalStage(110);old=RecognitionHead(110)
    for net in [src,old]:
        for p in net.parameters():p.requires_grad_(False)
        net.eval()
    h=teach_pos(src,old,labeled,seed+700)
    return predict(src,old,h,test)

def run_one(parent_path,split_seed,output,teach_steps=600,adapt_steps=200):
    t0=time.time();src,old,known,source_seed=load_e106(parent_path)
    orig=corpus(source_seed)
    assert known==orig[0]
    novel=rows(HERE/'novel_labeled_words.csv');familiar=rows(HERE/'familiar_evaluation_only.csv')
    novel_vocab=set(orig[3]);familiar_vocab=set(known)
    if len(novel)!=20 or len(familiar)!=36:raise ValueError('Unexpected fixed cohort size')
    if not {w for w,_ in novel}<=novel_vocab:raise ValueError('Novel word had E106 training exposure')
    if not {w for w,_ in familiar}<=familiar_vocab:raise ValueError('Unlabeled word unknown to E106 model')
    if {w for w,_ in novel}&{w for w,_ in familiar}:raise ValueError('Novel/familiar leakage')
    tr,novel_exam,unlabeled,inductive=splits(novel,familiar,split_seed)
    old_before=(fingerprint(src),fingerprint(old))
    with torch.no_grad():old_preds=old(src.encoder(torch.tensor([tokenize(w) for w in known]))).argmax(-1).clone()
    teacher=teach_pos(src,old,tr,source_seed+split_seed,teach_steps)
    stage_a_hash=fingerprint(teacher)
    original={'teach_recall':predict(src,old,teacher,tr),'novel_exam':predict(src,old,teacher,novel_exam),
              'familiar_unlabeled_pool':predict(src,old,teacher,unlabeled),
              'familiar_inductive':predict(src,old,teacher,inductive)}
    # This is the only payload to Stage B: raw familiar spellings. Gold is
    # withheld in the evaluator and never supplied to the adaptation function.
    bare_words=[w for w,_ in unlabeled]
    adaptor,stage_b=adapt_without_pos_labels(src,old,teacher,bare_words,source_seed+split_seed,adapt_steps)
    adapted={'teach_recall':predict(src,old,teacher,tr,adaptor),'novel_exam':predict(src,old,teacher,novel_exam,adaptor),
             'familiar_unlabeled_pool':predict(src,old,teacher,unlabeled,adaptor),
             'familiar_inductive':predict(src,old,teacher,inductive,adaptor)}
    with torch.no_grad():post=old(src.encoder(torch.tensor([tokenize(w) for w in known]))).argmax(-1)
    assert old_before==(fingerprint(src),fingerprint(old))
    assert fingerprint(teacher)==stage_a_hash
    assert torch.equal(old_preds,post)
    assert all(not p.requires_grad for net in [src,old,teacher,adaptor] for p in net.parameters())
    od=Path(output)/f'source_{source_seed}_split_{split_seed}';od.mkdir(parents=True,exist_ok=True)
    data={'source_seed':source_seed,'split_seed':split_seed,'parent_source_file_sha':digest(Path(parent_path)/'frozen_source.pt'),
          'parent_head_file_sha':digest(Path(parent_path)/'frozen_head.pt'),'parent_source_state_sha':old_before[0],
          'parent_head_state_sha':old_before[1],'new_pos_head_state_sha':stage_a_hash,
          'new_adapter_state_sha':fingerprint(adaptor),'source_frozen':True,'stage_a_frozen_during_stage_b':True,
          'old_word_predictions_unchanged':True,'input_labeled_novel':tr,'novel_exam':novel_exam,
          'unlabeled_words_supplied_to_stage_b':bare_words,'familiar_inductive_exam':inductive,
          'stage_b_info':stage_b,'pre_adaptation':original,'post_adaptation':adapted,
          'controls':{'random_frozen_source_inductive':random_frozen_baseline(tr,inductive,source_seed+split_seed),
                      'edit_distance_inductive':edit_baseline(tr,inductive),
                      'random_frozen_source_novel_exam':random_frozen_baseline(tr,novel_exam,source_seed+split_seed),
                      'edit_distance_novel_exam':edit_baseline(tr,novel_exam)},
          'source_train_steps':0,'stage_a_steps':teach_steps,'stage_b_steps':adapt_steps,
          'frozen_parent_params':sum(p.numel() for m in [src,old] for p in m.parameters()),
          'stage_a_new_params':sum(p.numel() for p in teacher.parameters()),
          'stage_b_new_params':sum(p.numel() for p in adaptor.parameters()),
          'elapsed_seconds':round(time.time()-t0,2)}
    for name,model in [('pos_head',teacher),('unlabeled_adapter',adaptor)]:
        torch.save({'state_dict':model.state_dict(),'source_seed':source_seed,'split_seed':split_seed,
                    'parent_source_state_sha':old_before[0],'parent_head_state_sha':old_before[1],
                    'stage_a_state_sha':stage_a_hash,'scope':'E108 research: E106 surrogate, not E105'},od/(name+'.pt'))
        pl=torch.load(od/(name+'.pt'),weights_only=True,map_location='cpu')
        back=POSHead() if name=='pos_head' else UnlabeledAdapter()
        back.load_state_dict(pl['state_dict'],strict=True)
        assert fingerprint(back)==fingerprint(model)
        for p in back.parameters():p.requires_grad_(False)
        assert predict(src,old,teacher,inductive,back if name=='unlabeled_adapter' else None)==(adapted if name=='unlabeled_adapter' else original)['familiar_inductive']
    (od/'report.json').write_text(json.dumps(data,indent=2))
    return data

def count(records,source,part):
    xs=[r[source][part] for r in records];k=sum(z['correct'] for z in xs);n=sum(z['total'] for z in xs)
    return {'correct':k,'total':n,'accuracy':round(k/n,4)}

def main():
    pa=argparse.ArgumentParser();pa.add_argument('--source-root',type=Path,required=True)
    pa.add_argument('--output',type=Path,default=HERE/'results')
    pa.add_argument('--teach-steps',type=int,default=600);pa.add_argument('--adapt-steps',type=int,default=200)
    a=pa.parse_args();torch.set_num_threads(1)
    out=[]
    for parent in [1301,1302,1303]:
        for split in [17,29]:
            r=run_one(a.source_root/f'seed_{parent}',split,a.output,a.teach_steps,a.adapt_steps)
            out.append(r)
            print(f"seed={parent} split={split} labeled={r['pre_adaptation']['teach_recall']['correct']}/16 "
                  f"heldout_familiar={r['pre_adaptation']['familiar_inductive']['correct']}/12 -> "
                  f"{r['post_adaptation']['familiar_inductive']['correct']}/12 stageB_no_gold={r['stage_b_info']['gold_pos_labels_seen']} "
                  f"freeze={r['source_frozen'] and r['stage_a_frozen_during_stage_b']}",flush=True)
    metrics={}
    for part in ['teach_recall','novel_exam','familiar_unlabeled_pool','familiar_inductive']:
        metrics[part]={'stage_a':count(out,'pre_adaptation',part),'stage_b':count(out,'post_adaptation',part)}
    for kind in ['random_frozen_source_inductive','edit_distance_inductive',
                 'random_frozen_source_novel_exam','edit_distance_novel_exam']:
        correct=sum(r['controls'][kind]['correct'] for r in out);total=sum(r['controls'][kind]['total'] for r in out)
        metrics[kind]={'correct':correct,'total':total,'accuracy':round(correct/total,4)}
    summary={'name':'E108_novel_labeled_to_familiar_unlabeled','date':'2026-11-14','source':'E106 surrogate NOT E105',
             'python':platform.python_version(),'torch':torch.__version__,'seeds':[1301,1302,1303],
             'split_seeds':[17,29],'metrics':metrics,
             'all_old_frozen':all(r['source_frozen'] and r['stage_a_frozen_during_stage_b'] and r['old_word_predictions_unchanged'] for r in out),
             'novel_train_labeled_per_run':16,'familiar_unlabeled_train_per_run':24,
             'familiar_inductive_test_per_run':12,'novel_exam_per_run':4,'max_new_labelled_words_used':20,
             'stage_b_training_gold_labels_count':0,
             'limitations':['Stage B pseudolabels originate from Stage A; apparent changes cannot establish noun/verb semantics without trusted external test labels',
                            'Some words can be nouns or verbs; only isolated conventionally selected roles tested',
                            'The same words recur across six seeds/splits; aggregated counts are repeated measurements, not independent vocabulary items',
                            'E106 is a surrogate unrelated to missing E105 checkpoints or official student lineage',
                            'Novel training words were previously part of E106 OOV exam; E106 historical test is not sealed here',
                            'No independently protected sealed test or full-repository CI in this local experiment']}
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({'metrics':metrics,'all_old_frozen':summary['all_old_frozen']},indent=2))

if __name__=='__main__': main()