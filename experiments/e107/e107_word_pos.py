"""E107: frozen already-trained E106 word recognizer -> noun/verb learning.

Trains NEW category parameters only, from a small word,label table.
All E106 weights are loaded from the actual prior archive, fingerprinted,
and left frozen. This is NOT a genuine E105 continuation or an Academy gate.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, random, sys, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
E106=(HERE.parent/'e106' if (HERE.parent/'e106'/'experiment.py').exists()
      else HERE.parent/'mentra_e106') # local archive extraction or repository experiments/e106
sys.path.insert(0, str(E106))
from experiment import LexicalStage, RecognitionHead, tokenize, corpus, fingerprint  # noqa: E402
LABELS=('NOUN','VERB')

def csv_rows(p):
    with Path(p).open(newline='', encoding='utf-8') as f:
        rdr=csv.DictReader(f)
        assert rdr.fieldnames==['word','label'], 'Data MUST be two columns: word,label'
        rows=[(x['word'].strip().lower(),x['label'].strip().upper()) for x in rdr]
    assert rows and all(w.isalpha() and lab in LABELS for w,lab in rows)
    assert len({w for w,_ in rows})==len(rows)
    return rows

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_dataset(known_rows, external_rows, recognized_vocab, oov_vocab):
    assert len(known_rows)==36 and sorted([x[1] for x in known_rows]).count('NOUN')==18
    assert sum(label=='VERB' for _,label in known_rows)==18
    assert len(external_rows)==20 and sum(l=='NOUN' for _,l in external_rows)==10
    assert set(w for w,_ in known_rows)<=set(recognized_vocab)
    assert set(w for w,_ in external_rows)<=set(oov_vocab)
    assert not (set(w for w,_ in known_rows)&set(w for w,_ in external_rows))

class POSHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(64+111,32),nn.Tanh(),nn.Linear(32,2))
    def forward(self,x):return self.net(x)

def load_frozen_e106(folder):
    base=Path(folder)
    src_payload=torch.load(base/'frozen_source.pt',weights_only=True,map_location='cpu')
    head_payload=torch.load(base/'frozen_head.pt',weights_only=True,map_location='cpu')
    assert src_payload['scope']=='surrogate NOT E105'
    assert head_payload['scope']=='surrogate NOT E105'
    assert src_payload['seed']==head_payload['seed']
    vocab=src_payload['vocab']
    src=LexicalStage(len(vocab));src.load_state_dict(src_payload['state_dict'],strict=True)
    old=RecognitionHead(len(vocab));old.load_state_dict(head_payload['state_dict'],strict=True)
    assert fingerprint(src)==src_payload['frozen_source_sha256']==head_payload['source_sha256']
    for model in (src,old):
        for p in model.parameters():p.requires_grad_(False)
        model.eval()
    assert all(not p.requires_grad for m in (src,old) for p in m.parameters())
    return src,old,vocab,src_payload['seed']

def encode_features(src,old,words):
    ids=torch.tensor([tokenize(x) for x in words],dtype=torch.long)
    with torch.no_grad():
        f=src.encoder(ids)
        out=torch.cat((f,F.softmax(old(f),dim=-1)),dim=-1)
    assert not out.requires_grad
    return out

def split_label_rows(rows,split_seed):
    rng=random.Random(split_seed)
    tr=[]; dev=[]; exam=[]
    for label in LABELS:
        a=[x for x in rows if x[1]==label];rng.shuffle(a)
        tr+=a[:9];dev+=a[9:12];exam+=a[12:]
    for col in (tr,dev,exam):rng.shuffle(col)
    assert [len(x) for x in (tr,dev,exam)]==[18,6,12]
    assert len(set(tr)&set(exam))==0
    assert {w for w,_ in tr}.isdisjoint({w for w,_ in dev+exam})
    return tr,dev,exam

def xy(src,old,rows):
    x=encode_features(src,old,[w for w,_ in rows]);y=torch.tensor([LABELS.index(l) for _,l in rows])
    return x,y

def train_head(x,y,seed,steps=650,labels_override=None):
    assert x.shape[1]==175 and x.shape[0]==18 and y.shape[0]==18
    torch.manual_seed(seed);h=POSHead();optimizer=torch.optim.Adam(h.parameters(),lr=.015)
    yt=labels_override if labels_override is not None else y
    for _ in range(steps):
        scores=h(x);loss=F.cross_entropy(scores,yt)
        optimizer.zero_grad();loss.backward();optimizer.step()
    for p in h.parameters():p.requires_grad_(False)
    h.eval();return h

def predictions(head, src, old, rows):
    x,y=xy(src,old,rows)
    with torch.no_grad():
        z=head(x);p=z.argmax(-1).tolist();confidence=z.softmax(-1).max(-1).values.tolist()
    return {'correct':sum(a==b for a,b in zip(p,y.tolist())),
            'total':len(rows),'accuracy':sum(a==b for a,b in zip(p,y.tolist()))/len(rows),
            'predictions':[{'word':w,'gold':lab,'predicted':LABELS[idx],'confidence':round(float(conf),4)} for (w,lab),idx,conf in zip(rows,p,confidence)]}

def edit_distance(s,t):
    prev=list(range(len(t)+1))
    for i,a in enumerate(s,1):
        curr=[i]+[0]*len(t)
        for j,b in enumerate(t,1):curr[j]=min(curr[j-1]+1,prev[j]+1,prev[j-1]+(a!=b))
        prev=curr
    return prev[-1]

def nearest_baseline(train,exam):
    preds=[]
    for word,_ in exam:
        distances=[edit_distance(word,w) for w,_ in train]
        i=distances.index(min(distances))
        preds.append(train[i][1])
    correct=sum(p==lab for p,(_,lab) in zip(preds,exam))
    return {'correct':correct,'total':len(exam),'accuracy':correct/len(exam)}

def random_frozen_baseline(train,exam,external,seed):
    # Same dimensions and label-head capacity, but both old representations untrained.
    torch.manual_seed(seed+9876)
    random_source=LexicalStage(110);random_old=RecognitionHead(110)
    for m in (random_source,random_old):
        for p in m.parameters():p.requires_grad_(False)
        m.eval()
    x,y=xy(random_source,random_old,train)
    h=train_head(x,y,seed+202)
    return (predictions(h,random_source,random_old,exam),
            predictions(h,random_source,random_old,external))

def run_one(source_dir,split_seed,output,steps=650):
    t=time.time()
    src,old,recognized,source_seed=load_frozen_e106(source_dir)
    known,unused1,unused2,unknown_test=corpus(source_seed)
    assert recognized==known,'E106 word identity order changed'
    known_rows=csv_rows(HERE/'labeled_words.csv');external=csv_rows(HERE/'external_words.csv')
    verify_dataset(known_rows,external,recognized,unknown_test)
    train,dev,exam=split_label_rows(known_rows,split_seed)
    # Integrity snapshots prior to new POS lesson; source/head never enter an optimizer.
    src_before=fingerprint(src);old_before=fingerprint(old)
    pre_old_predictions=old(src.encoder(torch.tensor([tokenize(w) for w in recognized]))).argmax(-1)
    x,y=xy(src,old,train)
    trained=train_head(x,y,source_seed+split_seed,steps)
    assert fingerprint(src)==src_before and fingerprint(old)==old_before
    post_old_predictions=old(src.encoder(torch.tensor([tokenize(w) for w in recognized]))).argmax(-1)
    assert torch.equal(pre_old_predictions,post_old_predictions)
    learned={"train":predictions(trained,src,old,train),"development":predictions(trained,src,old,dev),
             "word_type_holdout":predictions(trained,src,old,exam),"genuine_e106_oov":predictions(trained,src,old,external)}
    random_eval,random_external=random_frozen_baseline(train,exam,external,source_seed+split_seed)
    edit_eval=nearest_baseline(train,exam)
    edit_external=nearest_baseline(train,external)
    # Freeze and persist new POS head separately. Byte-identical prior weights/checkpoints are untouched.
    od=Path(output)/f'source_{source_seed}_split_{split_seed}';od.mkdir(parents=True,exist_ok=True)
    checkpoint={'state_dict':trained.state_dict(),'source_seed':source_seed,'split_seed':split_seed,
                'source_sha256':src_before,'old_head_sha256':old_before,'labels':LABELS,
                'train_words':[x[0] for x in train], 'status':'research only: not an E105 or Academy continuation'}
    torch.save(checkpoint,od/'pos_head.pt')
    restored_payload=torch.load(od/'pos_head.pt',weights_only=True,map_location='cpu')
    restored=POSHead();restored.load_state_dict(restored_payload['state_dict'],strict=True)
    assert restored_payload['source_sha256']==src_before
    assert fingerprint(restored)==fingerprint(trained)
    assert predictions(restored,src,old,exam)==learned['word_type_holdout']
    report={'source_seed':source_seed,'split_seed':split_seed,'source_path':str(source_dir),'source_fingerprint':src_before,
            'old_recognition_head_fingerprint':old_before, 'new_pos_head_fingerprint':fingerprint(trained),
            'source_weights_unchanged':True,'recognition_weights_unchanged':True,'old_word_predictions_unchanged':True,
            'frozen_parameters':sum(p.numel() for p in src.parameters())+sum(p.numel() for p in old.parameters()),
            'new_trainable_parameters':sum(p.numel() for p in trained.parameters()),
            'source_file_sha256':digest(Path(source_dir)/'frozen_source.pt'),
            'recognition_file_sha256':digest(Path(source_dir)/'frozen_head.pt'),
            'data_sha256':{'known_labels':digest(HERE/'labeled_words.csv'),'external_labels':digest(HERE/'external_words.csv')},
            'steps':steps,'split':{'train':train,'development':dev,'holdout':exam},
            'metrics':learned,'controls':{'random_frozen_holdout':random_eval,'edit_distance_holdout':edit_eval,
                        'random_frozen_external':random_external,
                        'edit_distance_external':edit_external,'chance_on_balanced_exam':.5},
            'elapsed_seconds':round(time.time()-t,2)}
    (od/'report.json').write_text(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True,
                   help='Directory holding authentic E106 seed_1301..1303 frozen-source/checkpoint pairs')
    p.add_argument('--output',type=Path,default=HERE/'results');p.add_argument('--steps',type=int,default=650)
    a=p.parse_args();torch.set_num_threads(1)
    records=[]
    for seed in (1301,1302,1303):
        for split in (17,29):
            rec=run_one(Path(a.source_root)/f'seed_{seed}',split,a.output,a.steps)
            records.append(rec)
            print(f"seed={seed} split={split} train={rec['metrics']['train']['correct']}/18 dev={rec['metrics']['development']['correct']}/6 heldout={rec['metrics']['word_type_holdout']['correct']}/12 external={rec['metrics']['genuine_e106_oov']['correct']}/20 random={rec['controls']['random_frozen_holdout']['correct']}/12 edit={rec['controls']['edit_distance_holdout']['correct']}/12 freeze=PASS elapsed={rec['elapsed_seconds']}s",flush=True)
    def combine(get):
        c=sum(get(r)['correct'] for r in records);n=sum(get(r)['total'] for r in records)
        return {'correct':c,'total':n,'accuracy':round(c/n,4)}
    summary={'experiment':'E107_FROZEN_LEXICAL_NOUN_VERB_LABELS',
            'scientific_scope':'only E106 synthetic surrogate; exact E105 weights unavailable; all E106 parent weights frozen',
            'distinct_parent_checkpoints':3,'independent_label_splits_per_parent':2,
            'training_pairs_per_run':18,'development_pairs_per_run':6,'pos_holdout_pairs_per_run':12,'genuine_e106_oov_pairs_per_run':20,
            'previous_training_words_only_in_pos_training':True,
            'pos_train_recall':combine(lambda r:r['metrics']['train']),
            'pos_development':combine(lambda r:r['metrics']['development']),
            'pos_frozen_vocab_label_holdout':combine(lambda r:r['metrics']['word_type_holdout']),
            'pos_e106_unseen_vocabulary':combine(lambda r:r['metrics']['genuine_e106_oov']),
            'random_frozen_baseline_holdout':combine(lambda r:r['controls']['random_frozen_holdout']),
            'edit_distance_baseline_holdout':combine(lambda r:r['controls']['edit_distance_holdout']),
            'random_frozen_baseline_e106_oov':combine(lambda r:r['controls']['random_frozen_external']),
            'edit_distance_baseline_e106_oov':combine(lambda r:r['controls']['edit_distance_external']),
            'source_frozen_all_runs':all(r['source_weights_unchanged'] and r['recognition_weights_unchanged'] and r['old_word_predictions_unchanged'] for r in records),
            'raw_run_reports':[str(Path(a.output)/f"source_{r['source_seed']}_split_{r['split_seed']}"/'report.json') for r in records],
            'limitations':['Word labels specify a selected POS, but some English words are genuinely multi-class.',
                           'A context-free word recognizer cannot determine role in an actual sentence.',
                           'POS exam words have prelearned E106 identity but no POS labels; independent E106-OOV tested separately.',
                           'Same curated words and overlapping exams across different seeds; aggregate observations not independent heldout dictionary items.',
                           'No sealed independent final set, no full repository CI, no accepted Academy checkpoint updates.']}
    Path(a.output).mkdir(parents=True,exist_ok=True)
    (Path(a.output)/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k.endswith(('recall','holdout','vocabulary','development')) or 'baseline' in k or k=='source_frozen_all_runs'},indent=2))

if __name__=='__main__':main()