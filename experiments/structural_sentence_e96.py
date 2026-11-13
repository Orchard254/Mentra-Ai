"""E96 exploratory: Does decomposing SAME labeled sentences improve known-word noun/verb transfer?

All models receive identical training sentences and target noun/verb labels. Models
use the same frozen, previously learned E94 alphabet representation. Structured
models receive MORE ANNOTATIONS per sentence (token tags, actor/action/object,
sentence frame). This is additional supervision, not unsupervised emergence.
Heldout tests use previously taught ambiguous target words but new templates.
No official Mentra checkpoint or learning-core file is changed.
"""
from __future__ import annotations
import argparse, hashlib, json, random, re, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ABC='ABCDEFGHIJKLMNOPQRSTUVWXYZ'
STEMS=('paint','water','run','walk','work','play','book','plant','test','design',
       'record','train','brush','call','dream','fish','cook','rest','shop','dance',
       'smile','help','change','visit','look','watch','drink','answer','report','light')
POS=('DET','NOUN','VERB','PRON','AUX','ADJ','ADV','ADP')
ROLES=('OTHER','SUBJECT','ACTION','OBJECT','ATTRIBUTE')
FRAMES=('SV','SVO','SVC','IMP')
MAX_WORDS=8;MAX_CHARS=12;PAD_CHAR=26;PAD_TAG=-100

# Each example is one source sentence and a fully annotated decomposition:
# target role, token roles, grammatical actor/action/object, sentence structure.
# All 28 structures are bounded toy English templates (some semantic oddities).
# The target is the single {x} and functions as NOUN or VERB in every template.
# format: sentence, POS-per-token, token semantic-role, sentence pattern.
NOUN_TEMPLATES=(
 ('the {x} moves', 'DET NOUN VERB','OTHER SUBJECT ACTION','SV'),
 ('a {x} can move', 'DET NOUN AUX VERB','OTHER SUBJECT OTHER ACTION','SV'),
 ('we see the {x}', 'PRON VERB DET NOUN','SUBJECT ACTION OTHER OBJECT','SVO'),
 ('they like the {x}', 'PRON VERB DET NOUN','SUBJECT ACTION OTHER OBJECT','SVO'),
 ('the {x} looks good', 'DET NOUN VERB ADJ','OTHER SUBJECT ACTION ATTRIBUTE','SVC'),
 ('the {x} helps us', 'DET NOUN VERB PRON','OTHER SUBJECT ACTION OBJECT','SVO'),
 ('we need a {x}', 'PRON VERB DET NOUN','SUBJECT ACTION OTHER OBJECT','SVO'),
 ('the {x} works', 'DET NOUN VERB','OTHER SUBJECT ACTION','SV'),
 ('my {x} feels good', 'DET NOUN VERB ADJ','OTHER SUBJECT ACTION ATTRIBUTE','SVC'),
 ('you found the {x}', 'PRON VERB DET NOUN','SUBJECT ACTION OTHER OBJECT','SVO'),
 ('the {x} can work', 'DET NOUN AUX VERB','OTHER SUBJECT OTHER ACTION','SV'),
 ('we watch the {x}', 'PRON VERB DET NOUN','SUBJECT ACTION OTHER OBJECT','SVO'),
 ('a {x} looks good', 'DET NOUN VERB ADJ','OTHER SUBJECT ACTION ATTRIBUTE','SVC'),
 ('they see the {x}', 'PRON VERB DET NOUN','SUBJECT ACTION OTHER OBJECT','SVO'),
)
VERB_TEMPLATES=(
 ('we {x} the thing', 'PRON VERB DET NOUN','SUBJECT ACTION OTHER OBJECT','SVO'),
 ('they {x} every day', 'PRON VERB DET NOUN','SUBJECT ACTION OTHER OTHER','SV'),
 ('i can {x} now', 'PRON AUX VERB ADV','SUBJECT OTHER ACTION OTHER','SV'),
 ('you should {x} the thing', 'PRON AUX VERB DET NOUN','SUBJECT OTHER ACTION OTHER OBJECT','SVO'),
 ('we {x} now', 'PRON VERB ADV','SUBJECT ACTION OTHER','SV'),
 ('they will {x} the thing', 'PRON AUX VERB DET NOUN','SUBJECT OTHER ACTION OTHER OBJECT','SVO'),
 ('i {x} every day', 'PRON VERB DET NOUN','SUBJECT ACTION OTHER OTHER','SV'),
 ('people {x} here', 'NOUN VERB ADV','SUBJECT ACTION OTHER','SV'),
 ('we should {x} now', 'PRON AUX VERB ADV','SUBJECT OTHER ACTION OTHER','SV'),
 ('they {x} the thing', 'PRON VERB DET NOUN','SUBJECT ACTION OTHER OBJECT','SVO'),
 ('you can {x} the thing', 'PRON AUX VERB DET NOUN','SUBJECT OTHER ACTION OTHER OBJECT','SVO'),
 ('we will {x} here', 'PRON AUX VERB ADV','SUBJECT OTHER ACTION OTHER','SV'),
 ('i will {x} now', 'PRON AUX VERB ADV','SUBJECT OTHER ACTION OTHER','SV'),
 ('people can {x} here', 'NOUN AUX VERB ADV','SUBJECT OTHER ACTION OTHER','SV'),
)


def make_rows(stems,templates,task):
    rs=[]
    for stem in stems:
        for index,(tmpl,tags,roles,frame) in enumerate(templates):
            words=tmpl.format(x=stem).split()
            tags=tags.split();roles=roles.split()
            assert len(words)==len(tags)==len(roles), (tmpl,tags,roles)
            assert tmpl.split().count('{x}')==1
            j=tmpl.split().index('{x}')
            assert words[j]==stem
            assert tags[j]==task
            rs.append({'tokens':words,'target':j,'label':0 if task=='NOUN' else 1,
                       'pos':[POS.index(t) for t in tags],
                       'roles':[ROLES.index(t) for t in roles],
                       'frame':FRAMES.index(frame),'template_id':index,'target_stem':stem,
                       'template':tmpl})
    return rs


def datasets(seed,template_split="rotated"):
    # Equal number of target stems and examples in train, dev, test.
    # Primary test uses ALL seen words but UNSEEN sentence templates and
    # unseen (word,template) pairs; never calls it unseen vocabulary.
    stems=list(STEMS)
    rng=random.Random(seed+74);rng.shuffle(stems)
    if template_split=='fixed':
        noun_idx=list(range(14));verb_idx=list(range(14))
    elif template_split=='rotated':
        noun_idx=list(range(14));verb_idx=list(range(14))
        rng.shuffle(noun_idx);rng.shuffle(verb_idx)
    else: raise ValueError(template_split)
    build=lambda which,words:make_rows(words,[NOUN_TEMPLATES[i] for i in which[0]],'NOUN')+make_rows(words,[VERB_TEMPLATES[i] for i in which[1]],'VERB')
    train=build((noun_idx[:8],verb_idx[:8]),stems)
    dev=build((noun_idx[8:10],verb_idx[8:10]),stems)
    test=build((noun_idx[10:],verb_idx[10:]),stems)
    assert not {(r['target_stem'],r['template']) for r in train} & {(r['target_stem'],r['template']) for r in test}
    assert not {(r['target_stem'],r['template']) for r in dev} & {(r['target_stem'],r['template']) for r in test}
    assert len(train)==len(stems)*16 and len(dev)==len(stems)*4 and len(test)==len(stems)*8
    # All target stems are ambiguous: they appear with BOTH noun/verb labels in train.
    labels_by_word={s:set(r['label'] for r in train if r['target_stem']==s) for s in stems}
    assert all(v=={0,1} for v in labels_by_word.values())
    seen_context_words={w for r in train for w in r['tokens'] if w!=r['target_stem']}
    novel_context_words=sorted({w for r in test for w in r['tokens'] if w!=r['target_stem']} - seen_context_words)
    return {'train':train,'dev':dev,'test':test,'novel_non_target_words':novel_context_words}


def encode(rows):
    n=len(rows)
    chars=torch.full((n,MAX_WORDS,MAX_CHARS),PAD_CHAR,dtype=torch.long)
    lens=torch.zeros(n,MAX_WORDS,dtype=torch.float32)
    pos=torch.full((n,MAX_WORDS),PAD_TAG,dtype=torch.long)
    roles=torch.full_like(pos,PAD_TAG)
    targets=torch.tensor([r['target'] for r in rows],dtype=torch.long)
    labels=torch.tensor([r['label'] for r in rows],dtype=torch.long)
    frames=torch.tensor([r['frame'] for r in rows],dtype=torch.long)
    for i,r in enumerate(rows):
        assert len(r['tokens'])<=MAX_WORDS
        for j,w in enumerate(r['tokens']):
            assert w.isalpha() and len(w)<=MAX_CHARS
            vals=[ABC.index(c) for c in w.upper()]
            chars[i,j,:len(vals)]=torch.tensor(vals)
            lens[i,j]=len(vals)
            pos[i,j]=r['pos'][j];roles[i,j]=r['roles'][j]
    return {'characters':chars,'lengths':lens,'targets':targets,'labels':labels,
            'tags':pos,'roles':roles,'frames':frames}

class SentenceModel(nn.Module):
    def __init__(self,frozen_letters,seed):
        super().__init__()
        torch.manual_seed(seed)
        self.letters=nn.Embedding.from_pretrained(frozen_letters.detach().clone(),freeze=True)
        d=self.letters.embedding_dim
        self.word_encoder=nn.Sequential(nn.Linear(d+1,48),nn.Tanh())
        self.context=nn.GRU(48,32,batch_first=True,bidirectional=True)
        self.primary=nn.Sequential(nn.Linear(64,48),nn.ReLU(),nn.Linear(48,2))
        self.token_tags=nn.Linear(64,len(POS))
        self.token_roles=nn.Linear(64,len(ROLES))
        self.sentence_frame=nn.Linear(64,len(FRAMES))

    def forward(self, b):
        ch=b['characters'];length=b['lengths'];target=b['targets']
        mask=ch!=PAD_CHAR
        em=self.letters(ch.clamp(max=25))
        words=(em*mask.unsqueeze(-1)).sum(2)/length.clamp(min=1).unsqueeze(-1)
        features=self.word_encoder(torch.cat([words,length.unsqueeze(-1)/MAX_CHARS],dim=-1))
        seq,_=self.context(features)
        picked=seq[torch.arange(seq.shape[0]),target]
        sentence=(seq*(length>0).unsqueeze(-1)).sum(1)/(length>0).sum(1).clamp(min=1).unsqueeze(-1)
        return self.primary(picked),self.token_tags(seq),self.token_roles(seq),self.sentence_frame(sentence)


def train_one(model,btr,bdv,condition,seed,steps=150):
    assert condition in ('target_only','all_word_tags','full_breakdown')
    optim=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.014)
    rng=torch.Generator().manual_seed(seed+82)
    best=float('inf');beststep=0;weights=None
    for step in range(steps):
        ix=torch.randperm(len(btr['labels']),generator=rng)[:96]
        data={k:v[ix] for k,v in btr.items()}
        pred,tags,roles,frame=model(data)
        loss=F.cross_entropy(pred,data['labels'])
        if condition in ('all_word_tags','full_breakdown'):
            loss=loss+0.28*F.cross_entropy(tags.reshape(-1,len(POS)),data['tags'].reshape(-1),ignore_index=PAD_TAG)
        if condition=='full_breakdown':
            loss=loss+0.28*F.cross_entropy(roles.reshape(-1,len(ROLES)),data['roles'].reshape(-1),ignore_index=PAD_TAG)
            loss=loss+0.20*F.cross_entropy(frame,data['frames'])
        optim.zero_grad();loss.backward();optim.step()
        if (step+1)%10==0:
            with torch.no_grad():
                logits, dtags, droles, dframe=model(bdv)
                # Development model selection uses the SAME declared objective
                # as training. Otherwise target-only loss can hit zero after
                # 10 updates and silently stop structural learning early.
                dev_loss=F.cross_entropy(logits,bdv['labels'])
                if condition in ('all_word_tags','full_breakdown'):
                    dev_loss=dev_loss+0.28*F.cross_entropy(dtags.reshape(-1,len(POS)),bdv['tags'].reshape(-1),ignore_index=PAD_TAG)
                if condition=='full_breakdown':
                    dev_loss=dev_loss+0.28*F.cross_entropy(droles.reshape(-1,len(ROLES)),bdv['roles'].reshape(-1),ignore_index=PAD_TAG)
                    dev_loss=dev_loss+0.20*F.cross_entropy(dframe,bdv['frames'])
                selected_dev_loss=float(dev_loss)
            if selected_dev_loss<best:
                best=selected_dev_loss;beststep=step+1
                weights={key:p.detach().clone() for key,p in model.state_dict().items()}
    model.load_state_dict(weights)
    return {'selected_update':beststep,'dev_target_loss':best}


def eval_one(model,b):
    with torch.no_grad():
        raw,tags,roles,frame=model(b)
        pred=raw.argmax(-1)
        total=len(pred)
        correct=int((pred==b['labels']).sum())
        mask=b['tags']!=PAD_TAG
        tagcorrect=int((tags.argmax(-1)[mask]==b['tags'][mask]).sum())
        rolecorrect=int((roles.argmax(-1)[mask]==b['roles'][mask]).sum())
        return {'target_accuracy':correct/total,'correct':correct,'cases':total,
                'noun_accuracy':float(((pred==b['labels'])&(b['labels']==0)).sum()/ (b['labels']==0).sum()),
                'verb_accuracy':float(((pred==b['labels'])&(b['labels']==1)).sum()/ (b['labels']==1).sum()),
                'token_pos_accuracy':tagcorrect/int(mask.sum()),
                'semantic_role_accuracy':rolecorrect/int(mask.sum()),
                'sentence_frame_accuracy':float((frame.argmax(-1)==b['frames']).float().mean())}


def fingerprint(module):
    h=hashlib.sha256()
    for key,p in sorted(module.state_dict().items()):
        h.update(key.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def frozen_foundation():
    # A freshly trained E94 alphabet, rather than pretending to load an official checkpoint.
    from emergent_recursive_composition_e94 import learn_alphabet
    return learn_alphabet(20261113).embedding.weight.detach().clone()


def simple_baselines(splits):
    # Controls: majority categories and the target's absolute position only.
    from collections import Counter
    train=splits['train'];test=splits['test']
    labels_by_position={i:Counter(r['label'] for r in train if r['target']==i) for i in range(MAX_WORDS)}
    def majority(counts): return min(counts, key=lambda category:(-counts[category],category))
    position_predictions=[majority(labels_by_position[r['target']]) for r in test]
    position_accuracy=sum(int(p==r['label']) for p,r in zip(position_predictions,test))/len(test)
    def token_baseline(field):
        train_counts=Counter(label for row in train for label in row[field])
        common=majority(train_counts)
        outcomes=[int(v==common) for row in test for v in row[field]]
        return sum(outcomes)/len(outcomes)
    frame_majority=majority(Counter(row['frame'] for row in train))
    frame_acc=sum(int(row['frame']==frame_majority) for row in test)/len(test)
    return {'position_only_target_accuracy':position_accuracy,
            'majority_token_pos_accuracy':token_baseline('pos'),
            'majority_role_accuracy':token_baseline('roles'),
            'majority_frame_accuracy':frame_acc}


def run(seed,foundation,steps=150,template_split="rotated"):
    torch.set_num_threads(1)
    t0=time.perf_counter()
    split=datasets(seed,template_split=template_split)
    data={k:encode(split[k]) for k in ('train','dev','test')}
    initial=fingerprint(nn.Embedding.from_pretrained(foundation,freeze=True))
    conditions=('target_only','all_word_tags','full_breakdown')
    results={}
    for condition in conditions:
        model=SentenceModel(foundation,seed+2001)
        info=train_one(model,data['train'],data['dev'],condition,seed,steps)
        results[condition]={**info,'train':eval_one(model,data['train']),
                            'dev':eval_one(model,data['dev']),
                            'test':eval_one(model,data['test']),
                            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}
        assert fingerprint(model.letters)==initial and not any(p.requires_grad for p in model.letters.parameters())
        if condition=='full_breakdown':
            with torch.no_grad():
                pred=model(data['test'])[0].argmax(-1)
            errors=[]
            for ix in range(len(pred)):
                if int(pred[ix])!=int(data['test']['labels'][ix]) and len(errors)<6:
                    r=split['test'][ix]
                    errors.append({'sentence':' '.join(r['tokens']),'target':r['target_stem'],
                                   'expected':('NOUN' if r['label']==0 else 'VERB'),
                                   'predicted':('NOUN' if int(pred[ix])==0 else 'VERB')})
            results[condition]['sample_errors']=errors
    return {'seed':seed,'train_sentences':len(split['train']),
            'dev_sentences':len(split['dev']),
            'test_sentences':len(split['test']),
            'novel_context_words_in_test':split['novel_non_target_words'],
            'control_baselines':simple_baselines(split),
            'previous_alphabet_weights_unchanged':True,
            'results':results,'seconds':round(time.perf_counter()-t0,2)}


def experiment(seeds,steps=150,template_split="rotated"):
    torch.set_num_threads(1)
    foundation=frozen_foundation()
    records=[]
    for seed in seeds:
        r=run(seed,foundation,steps,template_split)
        print(f"seed={seed} "+' '.join(f"{k}={v['test']['target_accuracy']:.3f}" for k,v in r['results'].items())+f" time={r['seconds']}s",flush=True)
        records.append(r)
    keys=('target_only','all_word_tags','full_breakdown')
    averages={k:{measure:sum(r['results'][k]['test'][measure] for r in records)/len(records)
                 for measure in ('target_accuracy','token_pos_accuracy','semantic_role_accuracy','sentence_frame_accuracy')}
              for k in keys}
    return {'experiment':'E96_same_sentences_decomposed_supervision','seeds':seeds,
            'results':records,'means':averages,'template_split':template_split,
            'protocol':{'training_sentences_each_seed':len(records[0]['results']['target_only']['train']) if False else records[0]['train_sentences'],
                        'test_sentences_each_seed':records[0]['test_sentences'],
                        'same_examples_all_conditions':True,'identical_model_initial_weights':True,
                        'target_only_label_data':'NOUN/VERB target token only',
                        'additional_supervision':['per-token part of speech','per-token subject/action/object/attribute','sentence-level pattern'],
                        'novel_target_vocabulary_in_test':False,
                        'compositional_test':'same taught ambiguous stems, heldout sentence templates',
                        'template_split':template_split,
                        'frozen_previous_knowledge':'E94 alphabet (freshly learned toy weights, not official checkpoint)',
                        'frozen_join_reuse_tested':False,
                        'same_sentence_count_but_more_supervised_labels':True,
                        'final_test_has_only_eight_distinct_sentence_templates':True,
                        'training_updates':steps,
                        'independent_natural_language_evaluation':False},
            'criteria':{'target_accuracy_all_seeds_at_least':.95,
                        'full_breakdown_exceeds_target_only_all_seeds':True,
                        'old_weights_exactly_unchanged':True}}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[20261113,20261114,20261115,20261116,20261117]);p.add_argument('--steps',type=int,default=150);p.add_argument('--template-split',choices=('rotated','fixed'),default='rotated');p.add_argument('--output',default='e96_results.json')
    args=p.parse_args();report=experiment(args.seeds,args.steps,args.template_split)
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('MEANS:',json.dumps(report['means'],indent=2))
