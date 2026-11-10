"""V33 exploratory: sequential syntax/semantic-slot skills in a miniature language.

Every sentence is assembled compositionally from two different participant noun
symbols, one verb, one voice marker, polarity, and tense. The learner must
answer five distinct questions: WHO acted, WHO was acted upon, WHICH action,
WHETHER negated, WHEN. Active and passive reorder the participants. Evaluation
holds out complete directed participant pairs (not individual vocabulary items).

Unlike previous six-bit EWC studies, a *native MentraLM Transformer* and its
shared tied token-output head are trained on successive skills. It is still an
engineered synthetic grammar and the task/question is explicitly supplied.

No previous skill's labeled examples enter a later optimizer. EWC retains a
parameter importance vector and weighted anchors only. Earlier heldout examples
are used solely to assess retention after each stage, never as gradients.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import random
import time
from typing import Literal
import torch
from torch.nn import functional as F
from .model import MentraLM, ModelConfig

# IDs encode a synthetic vocabulary. No natural-language data or pretrained LLM.
BOS=1
ACTIVE=2
PASSIVE=3
POSITIVE=4
NEGATIVE=5
PRESENT=6
PAST=7
Q_AGENT=8
Q_PATIENT=9
Q_ACTION=10
Q_POLARITY=11
Q_TENSE=12
NOUN_BASE=16
VERB_BASE=24
N_NOUNS=8
N_VERBS=4
SKILLS=('AGENT','PATIENT','ACTION','POLARITY','TENSE')
QUERIES=(Q_AGENT,Q_PATIENT,Q_ACTION,Q_POLARITY,Q_TENSE)
CFG=ModelConfig(vocab_size=32,context_size=8,n_layers=1,n_heads=2,d_model=24,dropout=0.0)
DEV_SEEDS=(56101,56102,56103)
FRESH_SEEDS=(56201,56202,56203,56204,56205)
ARMS=('naive','online_consolidation','scratch')
STEPS=160
BATCH=32
LR=0.012
VALIDATE_EVERY=10
MASTERY_THRESHOLD=0.90
CONSOLIDATION_EXAMPLES=8
EWC_STRENGTH=25.0
TRAIN_SENTENCES=256
VAL_SENTENCES=96
TEST_SENTENCES=128

@dataclass(frozen=True)
class Sentence:
    agent:int
    patient:int
    verb:int
    voice:int
    negative:int
    past:int

    def __post_init__(self):
        if (self.agent not in range(N_NOUNS) or self.patient not in range(N_NOUNS)
                or self.agent==self.patient or self.verb not in range(N_VERBS)
                or self.voice not in (0,1) or self.negative not in (0,1)
                or self.past not in (0,1)):
            raise ValueError('BAD_SENTENCE')

    def tokens(self,skill:int):
        if type(skill) is not int or skill not in range(5):
            raise ValueError('BAD_SKILL')
        first,second=(self.agent,self.patient) if self.voice==0 else (self.patient,self.agent)
        return (BOS,ACTIVE if self.voice==0 else PASSIVE,
                NOUN_BASE+first,VERB_BASE+self.verb,NOUN_BASE+second,
                NEGATIVE if self.negative else POSITIVE, PAST if self.past else PRESENT,
                QUERIES[skill])

    def answer(self,skill:int):
        if type(skill) is not int or skill not in range(5):raise ValueError('BAD_SKILL')
        return (NOUN_BASE+self.agent,NOUN_BASE+self.patient,VERB_BASE+self.verb,
                NEGATIVE if self.negative else POSITIVE,PAST if self.past else PRESENT)[skill]


def _hash_pairs(pairs):
    return sha256(bytes(sum(([a,b] for a,b in pairs),[]))).hexdigest()


def split(seed:int):
    """Lock noun pair partitions before label generation: 32/8/16 pairs.

    All nouns appear individually in each split, but **ordered pairs** from
    the validation/test partitions never appear in training. Across skills,
    the same inputs can occur with different answer questions, by design.
    """
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    # A latin/cyclic split: every noun appears equally often as both actor
    # and patient in each split. Prevents accidental noun-frequency shortcuts.
    offsets=list(range(1,N_NOUNS))
    random.Random(f'MENTRA_V33_OFFSETS|{seed}').shuffle(offsets)
    train_offsets=offsets[:4];val_offsets=offsets[4:5];test_offsets=offsets[5:]
    make=lambda ds:tuple((a,(a+d)%N_NOUNS) for d in ds for a in range(N_NOUNS))
    train=make(train_offsets);val=make(val_offsets);test=make(test_offsets)
    return {'train_pairs':train,'val_pairs':val,'test_pairs':test,
            'train_pair_digest':_hash_pairs(train),'val_pair_digest':_hash_pairs(val),
            'test_pair_digest':_hash_pairs(test),
            'depends_on_teacher_labels':False,'balanced_actor_and_patient':True}


def generate_examples(seed:int,part:Literal['train','val','test'],count:int):
    if part not in ('train','val','test') or type(count) is not int or count<1:
        raise ValueError('BAD_GENERATION_REQUEST')
    pairs=split(seed)[f'{part}_pairs']
    if count%len(pairs):raise ValueError('MUST_BALANCE_ALL_PAIR_GROUPS')
    per_pair=count//len(pairs)
    rng=random.Random(f'MENTRA_V33_SENTENCES|{seed}|{part}')
    samples=[]
    for a,b in pairs:
        choices=[Sentence(a,b,v,voice,neg,past)
                 for v,voice,neg,past in product(range(N_VERBS),range(2),range(2),range(2))]
        rng.shuffle(choices)
        if per_pair>len(choices):raise ValueError('EXCEEDS_UNIQUE_SENTENCES')
        samples.extend(choices[:per_pair])
    rng.shuffle(samples)
    return tuple(samples)


def encode(examples,skill):
    if not examples:raise ValueError('EMPTY_EXAMPLES')
    xs=torch.tensor([v.tokens(skill) for v in examples],dtype=torch.long)
    ys=torch.tensor([v.answer(skill) for v in examples],dtype=torch.long)
    return xs,ys


def fingerprint(model):
    d=sha256()
    for name,p in sorted(model.state_dict().items()):
        d.update(name.encode());d.update(p.detach().cpu().contiguous().numpy().tobytes())
    return d.hexdigest()


def flatten(model,detach=False):
    parts=[p.flatten() for p in model.parameters()]
    if detach: parts=[p.detach() for p in parts]
    return torch.cat(parts)


class OnlineImportance:
    """Constant O(P) memory, no earlier labeled rows carried between skills."""
    def __init__(self,params):
        self.importance=torch.zeros(params)
        self.weighted_anchor=torch.zeros(params)
        self.count=0

    def penalty(self,model):
        params=flatten(model)
        center=self.weighted_anchor/self.importance.clamp_min(1e-8)
        return (self.importance*(params-center).square()).sum()

    def update(self,model,inputs,answers):
        if inputs.shape[0]!=CONSOLIDATION_EXAMPLES:raise ValueError('WRONG_IMPORTANCE_SAMPLE')
        ps=tuple(model.parameters())
        # Output-logit sensitivities for the actual teacher answer, computed
        # using this just-finished skill's OWN observed training examples.
        importances=[]
        for x,label in zip(inputs,answers):
            logits,_=model(x.unsqueeze(0))
            target_logit=logits[0,-1,label]
            g=torch.autograd.grad(target_logit,ps)
            importances.append(torch.cat([v.detach().flatten().square() for v in g]))
        fisher=torch.stack(importances).mean(dim=0)
        current=flatten(model,detach=True)
        self.importance+=fisher
        self.weighted_anchor+=fisher*current
        self.count+=1

    @property
    def stored_floats(self):return self.importance.numel()*2


@torch.no_grad()
def accuracy(model,examples,skill):
    xs,ys=encode(examples,skill)
    model.eval()
    logits,_=model(xs)
    return int((logits[:,-1,:].argmax(-1)==ys).sum())


def baseline_model(seed):
    torch.manual_seed(seed+209)
    return MentraLM(CFG)


def train_arm(seed,arm,train,val,test,*,steps=STEPS,ewc_strength=EWC_STRENGTH):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or arm not in ARMS:
        raise ValueError('UNKNOWN_SEED_OR_ARM')
    if steps<1 or type(steps) is not int:raise ValueError('BAD_STEPS')
    torch.set_num_threads(2)
    template=baseline_model(seed)
    base_params=template.parameter_count()
    model=template if arm!='scratch' else None
    importance=OnlineImportance(base_params) if arm=='online_consolidation' else None
    stages=[]
    spent=0
    training_labels=0
    for task in range(len(SKILLS)):
        if arm=='scratch':model=baseline_model(seed)
        trainx,trainy=encode(train,task)
        valx,valy=encode(val,task)
        generator=torch.Generator().manual_seed(seed*100+task)
        optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.0)
        t0=time.process_time()
        first_mastery=None
        streak=0
        before=fingerprint(model)
        for step in range(1,steps+1):
            model.train()
            ids=torch.randint(len(train),(BATCH,),generator=generator)
            logits,_=model(trainx[ids])
            loss=F.cross_entropy(logits[:,-1,:],trainy[ids])
            if importance is not None and importance.count:
                loss=loss+ewc_strength*importance.penalty(model)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step%VALIDATE_EVERY==0:
                v=accuracy(model,val,task)
                streak=streak+1 if v>=int(len(val)*MASTERY_THRESHOLD+0.9999) else 0
                if streak>=2 and first_mastery is None:first_mastery=step
        elapsed=time.process_time()-t0
        current_train=accuracy(model,train,task)
        current_val=accuracy(model,val,task)
        if importance is not None:
            # Only currently observed training examples, no past examples.
            importance.update(model,trainx[:CONSOLIDATION_EXAMPLES],trainy[:CONSOLIDATION_EXAMPLES])
        current_digest=fingerprint(model)
        stage={'skill':SKILLS[task],'optimizer_steps':steps,
               'current_labels_per_step':BATCH,'label_presentations':steps*BATCH,
               'new_skill_train_correct':current_train,'new_skill_val_correct':current_val,
               'first_two_checkpoint_val_mastery':first_mastery,
               'cpu_process_seconds':elapsed,'model_parameters':base_params,
               'model_changed':before!=current_digest,
               'old_labeled_examples_replayed':0,'retained_old_label_rows':0,
               'cumulative_label_presentations':(task+1)*steps*BATCH,
               'test_per_skill':[], 'model_digest':current_digest}
        if arm!='scratch':
            for old in range(task+1):
                stage['test_per_skill'].append({'skill':SKILLS[old],
                                                'correct':accuracy(model,test,old),
                                                'possible':len(test)})
        else:
            # Scratch models never share parameters, old model is not available;
            # only current-task acquisition is measured here.
            stage['test_per_skill'].append({'skill':SKILLS[task],
                                            'correct':accuracy(model,test,task),
                                            'possible':len(test)})
        stages.append(stage)
        spent+=steps
        training_labels+=steps*BATCH
    final=stages[-1]['test_per_skill'] if arm!='scratch' else [s['test_per_skill'][-1] for s in stages]
    acquired=[s['test_per_skill'][-1]['correct'] for s in stages]
    final_counts=[d['correct'] for d in final]
    return {'seed':seed,'arm':arm,'native_transformer_trainable_parameters':base_params,
            'neural_params_instantiated':base_params*(5 if arm=='scratch' else 1),
            'persistent_importance_floats':importance.stored_floats if importance is not None else 0,
            'optimizer_steps':spent,'training_label_presentations':training_labels,
            'acquisition_correct':sum(acquired),'final_correct':sum(final_counts),
            'net_retention_loss':sum(acquired)-sum(final_counts),
            'final_possible':5*len(test),'stages':stages,
            'final_per_skill':final_counts,
            'mastery_steps':[s['first_two_checkpoint_val_mastery'] for s in stages],
            'total_train_cpu_seconds':sum(s['cpu_process_seconds'] for s in stages),
            'no_old_label_rehearsal':True}


def run_study(seeds,*,steps=STEPS,ewc_strength=EWC_STRENGTH,arms=ARMS):
    if type(seeds) not in (tuple,list) or not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEED_SET')
    rows=[]
    for seed in seeds:
        train=generate_examples(seed,'train',TRAIN_SENTENCES)
        val=generate_examples(seed,'val',VAL_SENTENCES)
        test=generate_examples(seed,'test',TEST_SENTENCES)
        for arm in arms:
            rows.append(train_arm(seed,arm,train,val,test,steps=steps,ewc_strength=ewc_strength))
    summary={}
    for arm in arms:
        rr=[r for r in rows if r['arm']==arm]
        summary[arm]={k:sum(r[k] for r in rr) for k in
                      ('acquisition_correct','final_correct','net_retention_loss','optimizer_steps',
                       'training_label_presentations','total_train_cpu_seconds')}
        summary[arm]['per_seed_final']=[r['final_correct'] for r in rr]
    return {'study':'MENTRA_V33_NATIVE_SYNTHETIC_LANGUAGE_CONTINUAL',
            'seeds':list(seeds),'arms':list(arms),'skills':list(SKILLS),
            'examples_by_partition':{'train':TRAIN_SENTENCES,'val':VAL_SENTENCES,'test':TEST_SENTENCES},
            'pair_partitions':{'train':32,'val':8,'test':16},
            'steps_per_skill':steps,'batch_size':BATCH,'strength':ewc_strength,
            'rows':rows,'summary':summary,
            'limitations':['Synthetic miniature language with only 8 nouns, 4 verbs, active/passive, polarity and tense',
                'Heldout directed noun pairs, but nouns/verbs and voice markers are seen during training',
                'Explicit query ID and answer vocabulary; no free-form language production',
                'Transformer trained directly on all five tasks; no pretrained natural-language model',
                'Online diagonal sensitivity is parameter-only memory, not retained old example rows',
                'Heldout tests are evaluated after each stage but never used in gradients',
                'Training steps held constant; falling marginal cost must use validation-mastery comparisons'],
            'environment':{'torch':torch.__version__,'cpu_threads':torch.get_num_threads()}}
