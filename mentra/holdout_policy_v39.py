"""V39 development: budgeted holdout evidence chooses adaptation after sensor drift.

Synthetic seven-variable intervention worlds; action-controlled state labels,
known variables/topological order and restricted causal grammar remain supplied.
No heldout causal labels or true equations enter source training, policy selection,
or neural recalibration. V39 is NOT autonomous concept formation or AGI.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import argparse
import json
import random
import time
import torch
from torch.nn import functional as F
from . import sensor_causal_bridge_v37 as v37
from . import causal_world_v36 as c
from . import action_calibration_v38 as v38

DEV_SEEDS=(56201,56202,56203,56204,56205)
SEALED_SEEDS=(56301,56302,56303,56304,56305)
DOMAINS=('related','intermediate','remap')
POLICIES=('noadapt','fixed_tune24','fixed_scratch24','fixed_tune32','fixed_scratch32','anchor_heuristic32',
          'race_12_28','paired_full40','race_guard')
SOURCE_LABELS=48;SOURCE_STEPS=220;ACTION_BUDGET=32;PROBES=4;SELECT_HOLDOUT=8
PILOT_STEPS=12;TOPUP_STEPS=28;FULL_STEPS=40
UNCERTAINTY_GAP=0.03


def check_seed(seed:int):
    if type(seed) is not int or seed not in DEV_SEEDS or seed in SEALED_SEEDS or seed in v38.SEALED_SEEDS or seed in v37.SEALED_SEEDS or seed in c.SEALED_SEEDS:
        raise ValueError('V39_PROTECTED_OR_UNKNOWN_SEED')


class Codec(v38.Codec):
    """Preserve the V38 28-channel generator on a disjoint V39 seed cohort."""
    def __init__(self,seed:int,domain:int=0):
        check_seed(seed)
        if domain not in (0,1,2,3):raise ValueError('BAD_DOMAIN')
        g=torch.Generator().manual_seed(seed+101+(domain==1)*980003)
        self.mix=torch.randn(c.N_NODES,v37.SENSOR_CHANNELS,generator=g)*.65
        self.bias=torch.randn(v37.SENSOR_CHANNELS,generator=g)*.15
        if domain in (2,3):
            drift=torch.Generator().manual_seed(seed+13107)
            self.mix+=torch.randn(self.mix.shape,generator=drift)*(.30 if domain==2 else .55)
            self.bias+=torch.randn(self.bias.shape,generator=drift)*(.15 if domain==2 else .22)
        self.seed=seed


def worlds_for(seed:int):
    check_seed(seed)
    rng=random.Random(f'V39_NEW_WORLDS|{seed}')
    templates=tuple(rng.sample(c.TRUE_BINARY_MASKS,3))
    worlds=[]
    for i in range(c.N_WORLDS):
        eqs=tuple(c.Equation(tuple(sorted(rng.sample(range(j),2))),rng.choice(templates))
                  for j in range(c.N_ROOTS,c.N_NODES))
        worlds.append(c.World(seed,i,eqs,tuple(eq.truth_mask for eq in eqs)))
    return tuple(worlds)


def source_plan(seed):
    check_seed(seed)
    ids=list(range(128));random.Random(f'V39_SOURCE|{seed}').shuffle(ids)
    return tuple(ids[:SOURCE_LABELS]),tuple(ids[SOURCE_LABELS:])


def train_source(seed):
    check_seed(seed);torch.set_num_threads(2)
    codec=Codec(seed,0)
    torch.manual_seed(seed+300)
    model=v37.Decoder()
    ids,other=source_plan(seed)
    y=v37.bit_matrix(torch.tensor(ids,dtype=torch.long))
    x=codec.sense(y,nonce=7)
    val=codec.sense(v37.bit_matrix(torch.tensor(other[:16],dtype=torch.long)),nonce=37)
    novel=float(torch.cdist(val,x).min(1).values.max()*1.05)
    repeat=codec.sense(y[:PROBES],nonce=734)
    anchor_threshold=3*float(torch.linalg.vector_norm(repeat-x[:PROBES],dim=1).max())
    model.register_buffer('source_sensor_bank',x.detach().clone())
    model.register_buffer('source_novelty_threshold',torch.tensor(novel))
    model.register_buffer('source_anchor_ids',torch.tensor(ids[:PROBES],dtype=torch.long))
    model.register_buffer('source_anchor_threshold',torch.tensor(anchor_threshold))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=1e-4)
    g=torch.Generator().manual_seed(seed*13+5)
    for _ in range(SOURCE_STEPS):
        idx=torch.randint(len(ids),(32,),generator=g)
        loss=F.binary_cross_entropy_with_logits(model(x[idx]),y[idx]);optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    for p in model.parameters():p.requires_grad_(False)
    model.eval()
    assert sum(p.numel() for p in model.parameters())==1735
    return model,{'source_labeled_states':SOURCE_LABELS,'source_labeled_bits':SOURCE_LABELS*c.N_NODES,
                  'source_steps':SOURCE_STEPS,'source_presentations':SOURCE_STEPS*32*c.N_NODES,
                  'source_repeat_probe_frames':PROBES,'source_fingerprint':v37.decoder_fingerprint(model),
                  'source_labels_hash':sha256(bytes(ids)).hexdigest(),
                  'source_threshold':anchor_threshold}


def action_plan(seed):
    check_seed(seed)
    anchors=list(source_plan(seed)[0][:PROBES])
    candidates=list(range(128));random.Random(f'V39_ACTIONS|{seed}').shuffle(candidates)
    pool=[x for x in candidates if x not in anchors]
    chosen=list(anchors)
    while len(chosen)<ACTION_BUDGET:
        def score(x):
            return (min((x^y).bit_count() for y in chosen),
                    sum(min(sum((z>>k)&1 for z in chosen)+((x>>k)&1),
                            len(chosen)+1-sum((z>>k)&1 for z in chosen)-((x>>k)&1))
                        for k in range(c.N_NODES)),-x)
        nxt=max(pool,key=score)
        chosen.append(nxt);pool.remove(nxt)
    return tuple(chosen)


class Actuator:
    def __init__(self,world,codec):
        check_seed(world.seed)
        self.world=world;self.codec=codec;self.n=0;self.transcript=[]
    def force(self,state_id):
        if type(state_id) is not int or not 0<=state_id<128:raise ValueError('INVALID_CLAMP')
        roots=state_id&7
        forced={j:(state_id>>j)&1 for j in range(c.N_ROOTS,c.N_NODES)}
        state=self.world.do(roots,forced)
        expected=tuple((state_id>>j)&1 for j in range(c.N_NODES))
        if state!=expected:raise AssertionError('INTERVENTION_STATE_MISMATCH')
        x=self.codec.sense(torch.tensor([expected],dtype=torch.float32),nonce=700000+self.n*17)
        self.n+=1;self.transcript.append(state_id)
        return x[0],torch.tensor(expected,dtype=torch.float32)


def action_dataset(seed,world,codec,*,count=ACTION_BUDGET):
    if count not in (PROBES,ACTION_BUDGET-SELECT_HOLDOUT,ACTION_BUDGET):raise ValueError('INVALID_ACTION_COUNT')
    ids=action_plan(seed)[:count]
    a=Actuator(world,codec);xx=[];yy=[]
    for sid in ids:
        x,y=a.force(sid);xx.append(x);yy.append(y)
    return torch.stack(xx),torch.stack(yy),{'forced_actions':a.n,'forced_known_bits':a.n*c.N_NODES,
                                           'action_plan_sha256':sha256(bytes(ids)).hexdigest(),
                                           'train_state_ids':ids[:-SELECT_HOLDOUT] if count==ACTION_BUDGET else ids,
                                           'selector_holdout_state_ids':ids[-SELECT_HOLDOUT:] if count==ACTION_BUDGET else ()}


def create_adapter(seed,source,mode):
    if mode not in ('tune','scratch'):raise ValueError('INVALID_ADAPTER_MODE')
    if mode=='tune':model=deepcopy(source)
    else:
        torch.manual_seed(seed+33011);model=v37.Decoder()
    for p in model.parameters():p.requires_grad_(True)
    return model


def optim_steps(model,optimizer,x,y,seed,n_steps,*,offset=0):
    g=torch.Generator().manual_seed(seed+300001)
    # Advancing RNG by offset makes the 12+28 experiment a genuine 40-step
    # continuation rather than a newly sampled training history.
    if offset:torch.randint(len(x),(32*offset,),generator=g)
    for _ in range(n_steps):
        draw=torch.randint(len(x),(32,),generator=g)
        loss=F.binary_cross_entropy_with_logits(model(x[draw]),y[draw])
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()


def fit_single(seed,source,x,y,mode,steps=FULL_STEPS):
    model=create_adapter(seed,source,mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=1e-4)
    optim_steps(model,opt,x,y,seed,steps)
    for p in model.parameters():p.requires_grad_(False)
    model.eval()
    return model


@torch.no_grad()
def validation_loss(model,x,y):
    # No training, no causal predictions, no hidden simulator outcome access.
    return float(F.binary_cross_entropy_with_logits(model(x),y))


def adapt_policy(seed,source,x,y,policy,anchor_distances):
    """Choose from sensor-only data. Holdout examples are never used in gradients.

    Counts TWO candidate SGD paths in race arms, including the discarded one.
    Fixed arms receive all 32 states for their 40 SGD steps. Races spend
    24 training +8 never-trained selection states, with the SAME action budget.
    """
    check_seed(seed)
    if policy not in POLICIES:raise ValueError('INVALID_POLICY')
    expected=ACTION_BUDGET-SELECT_HOLDOUT if policy in ('fixed_tune24','fixed_scratch24') else ACTION_BUDGET
    if tuple(x.shape)!=(expected,28) or tuple(y.shape)!=(expected,7):raise ValueError('INVALID_ACTION_DATA')
    if len(anchor_distances)!=PROBES:raise ValueError('INVALID_ANCHOR_DATA')
    if policy=='noadapt':return source,{'choice':'none','fit_states':0,'holdout_states':0,'total_update_steps':0,'abstain':False}
    if policy in ('fixed_tune24','fixed_scratch24','fixed_tune32','fixed_scratch32','anchor_heuristic32'):
        mode=('tune' if policy in ('fixed_tune24','fixed_tune32') else 'scratch' if policy in ('fixed_scratch24','fixed_scratch32')
              else v38.select_adapter_from_anchor(anchor_distances))
        chosen=fit_single(seed,source,x,y,mode)
        return chosen,{'choice':mode,'fit_states':len(x),'holdout_states':0,
                       'total_update_steps':FULL_STEPS,'abstain':False,'selection_kind':'fixed_or_heuristic'}
    xfit,yfit=x[:-SELECT_HOLDOUT],y[:-SELECT_HOLDOUT]
    xval,yval=x[-SELECT_HOLDOUT:],y[-SELECT_HOLDOUT:]
    train_steps=FULL_STEPS if policy=='paired_full40' else PILOT_STEPS
    candidates={};optimizer={};score={}
    for mode in ('tune','scratch'):
        model=create_adapter(seed,source,mode)
        opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=1e-4)
        optim_steps(model,opt,xfit,yfit,seed,train_steps)
        candidates[mode]=model;optimizer[mode]=opt
        score[mode]=validation_loss(model,xval,yval)
    difference=abs(score['tune']-score['scratch'])
    mode=min(('tune','scratch'),key=lambda key:(score[key],key!='tune'))
    abstain=(policy=='race_guard' and difference<UNCERTAINTY_GAP)
    if policy!='paired_full40' and not abstain:
        optim_steps(candidates[mode],optimizer[mode],xfit,yfit,seed,TOPUP_STEPS,offset=PILOT_STEPS)
    model=candidates[mode]
    for p in model.parameters():p.requires_grad_(False)
    model.eval()
    steps=2*train_steps+(TOPUP_STEPS if policy!='paired_full40' and not abstain else 0)
    return model,{'choice':mode,'fit_states':len(xfit),'holdout_states':len(xval),
                  'val_loss_tune':score['tune'],'val_loss_scratch':score['scratch'],
                  'val_gap':difference,'total_update_steps':steps,'abstain':abstain,
                  'selection_kind':'paired_heldout_sensor_bce'}


def assess_worlds(seed,domain,policy,source,source_meta,worlds):
    check_seed(seed)
    if domain not in DOMAINS or policy not in POLICIES:raise ValueError('BAD_EVALUATION_DIMENSION')
    codec_id={'related':2,'intermediate':3,'remap':1}[domain]
    shift_codec=Codec(seed,codec_id)
    raw,labels,action_meta=action_dataset(seed,worlds[2],shift_codec,
                                           count=(PROBES if policy=='noadapt' else
                                                  ACTION_BUDGET-SELECT_HOLDOUT if policy in ('fixed_tune24','fixed_scratch24')
                                                  else ACTION_BUDGET))
    with torch.no_grad():
        alarm,*_,anchors=v38.shift_alarm(source,raw,labels)
    # Each policy physically collects only interventions it pays for.
    # No-adapt gathers 4, fixed24 gathers 24, fixed32/race gathers 32.
    if policy=='noadapt':
        selected=source
        meta={'choice':'none','fit_states':0,'holdout_states':0,'total_update_steps':0,'abstain':False}
        charged_clamps=PROBES
    else:
        if not alarm:raise AssertionError('SHIFT_ALARM_MISSED_DEVELOPMENT_DOMAIN')
        selected,meta=adapt_policy(seed,source,raw,labels,policy,anchors)
        charged_clamps=len(raw)
    history=[];history_hash=[];stages=[];inventory=Counter()
    for w in worlds:
        decoder=source if w.index<2 else selected
        codec=Codec(seed,0) if w.index<2 else shift_codec
        skip=(meta['abstain'] and w.index>=2)
        chosen=[];records=[]
        oracle=v37.NeuralOracle(w,codec,decoder,'neural')
        if not skip:
            for node in range(c.N_ROOTS,c.N_NODES):
                predicted=v37.infer_node_blind(oracle,node,inventory)
                chosen.append(predicted['selected'])
                records.append(predicted)
        abstain=skip or len(chosen)!=4 or any(eq is None for eq in chosen)
        candidate=tuple(chosen) if not abstain else (None,)*4
        score=0 if abstain else c.intervention_accuracy(w,candidate)[0]
        exact=sum(eq is not None and eq.signature(node)==w.equations[node-c.N_ROOTS].signature(node)
                  for node,eq in enumerate(chosen,start=c.N_ROOTS))
        if not abstain:
            for eq in candidate:
                if len(eq.parents)==2:inventory[eq.truth_mask]+=1
        frozen=all(h==sha256(repr(old).encode()).hexdigest() for (_,old),h in zip(history,history_hash))
        old_scores=[None if any(eq is None for eq in old) else c.intervention_accuracy(old_world,old)[0]
                    for old_world,old in history]  # strictly posthoc, read-only
        history.append((w,candidate));history_hash.append(sha256(repr(candidate).encode()).hexdigest())
        stages.append({'world':w.index,'correct':score,'possible':64,'exact_mechanisms':exact,
                       'retention_matrix':old_scores+[None if abstain else score],
                       'world_abstained':abstain,'teacher_queries':oracle.teacher_queries,
                       'sensor_frames':oracle.sensor_frames,'sensor_errors_scoring_only':oracle.prediction_errors,
                       'old_world_rehearsal':0,'old_models_unchanged':frozen})
    return {'seed':seed,'domain':domain,'policy':policy,'adapter':meta,'source':source_meta,
            'detection':{'alarm':alarm,'anchor_distance_mean':sum(anchors)/len(anchors),
                         'anchor_distances':anchors},'actions':{'forced_clamps':charged_clamps,
                         'known_action_bits':charged_clamps*7,'recorded_plan_sha256':action_meta['action_plan_sha256'],
                         'holdout_state_sha256':sha256(bytes(action_meta['selector_holdout_state_ids'])).hexdigest()},
            'stages':stages,'correct':sum(s['correct'] for s in stages),
            'possible':5*64,'exact_mechanisms':sum(s['exact_mechanisms'] for s in stages),
            'worlds_accepted':sum(not s['world_abstained'] for s in stages),
            'worlds_abstained':sum(s['world_abstained'] for s in stages),
            'teacher_queries':sum(s['teacher_queries'] for s in stages),
            'total_optimizer_steps':SOURCE_STEPS+meta['total_update_steps'],
            'source_decoder_unchanged':source_meta['source_fingerprint']==v37.decoder_fingerprint(source),
            'old_world_models_unchanged':all(s['old_models_unchanged'] for s in stages),
            'old_world_teacher_examples_rehearsed':0}


def strict_chain_gate(record):
    """Reject false claims of mastery/retention/economy from a malformed record."""
    stages=record.get('stages',())
    if len(stages)!=c.N_WORLDS or any(len(s.get('retention_matrix',()))!=i+1
         for i,s in enumerate(stages)):
        raise ValueError('INVALID_V39_RETENTION_MATRIX')
    retention=record['source_decoder_unchanged'] and record['old_world_models_unchanged']
    for i,stage in enumerate(stages):
        observed=stage['retention_matrix'][i]
        for later in stages[i+1:]:
            if later['retention_matrix'][i]!=observed:retention=False
    mastered=all(not s['world_abstained'] and s['exact_mechanisms']==4 and s['correct']==64
                 for s in stages)
    no_rehearsal=record['old_world_teacher_examples_rehearsed']==0 and all(
        s['old_world_rehearsal']==0 for s in stages)
    costs=[s['teacher_queries']+(record['actions']['forced_clamps'] if i==2 else 0)
           for i,s in enumerate(stages)]
    declining=all(x>y for x,y in zip(costs,costs[1:]))
    return {'old_models_and_predictions_retained':retention,'full_five_world_mastery':mastered,
            'zero_old_teacher_rehearsal':no_rehearsal,'strictly_declining_interventions':declining,
            'original_joint_goal':retention and mastered and no_rehearsal and declining}


def run_development(seeds=DEV_SEEDS,domains=DOMAINS,policies=POLICIES):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS for s in seeds):
        raise ValueError('BAD_OR_PROTECTED_DEVELOPMENT_SEEDS')
    if not domains or any(x not in DOMAINS for x in domains):raise ValueError('BAD_DOMAINS')
    if not policies or any(x not in POLICIES for x in policies):raise ValueError('BAD_POLICIES')
    started=time.process_time();records=[]
    for s in seeds:
        source,meta=train_source(s);worlds=worlds_for(s)
        for d in domains:
            for arm in policies:
                records.append(assess_worlds(s,d,arm,source,meta,worlds))
        print('completed seed',s,'elapsed CPU',round(time.process_time()-started,2),flush=True)
    summary={d:{arm:{'correct':sum(r['correct'] for r in records if r['domain']==d and r['policy']==arm),
                     'possible':sum(r['possible'] for r in records if r['domain']==d and r['policy']==arm),
                     'worlds_accepted':sum(r['worlds_accepted'] for r in records if r['domain']==d and r['policy']==arm),
                     'actions':sum(r['actions']['forced_clamps'] for r in records if r['domain']==d and r['policy']==arm),
                     'total_optimizer_steps':sum(r['total_optimizer_steps'] for r in records if r['domain']==d and r['policy']==arm),
                     'shifted_correct':sum(sum(s['correct'] for s in r['stages'][2:]) for r in records if r['domain']==d and r['policy']==arm),
                     'adapter_choices':[r['adapter']['choice'] for r in records if r['domain']==d and r['policy']==arm],
                     'adapter_abstentions':sum(r['adapter']['abstain'] for r in records if r['domain']==d and r['policy']==arm)}
                   for arm in policies} for d in domains}
    return {'phase':'development_only','version':'V39','seeds':list(seeds),'domains':list(domains),
            'policies':list(policies),'summary':summary,'records':records,
            'source_labeled_states_per_seed':SOURCE_LABELS,'per_source_optimizer_steps':SOURCE_STEPS,
            'protected_unused_seeds':list(SEALED_SEEDS),
            'cpu_process_seconds':time.process_time()-started,
            'limitations':['bounded synthetic 7-variable worlds, known DAG and fully clamped actions',
             'pretrained original MentraLM stays frozen: only 1735-param sensor MLP fitted/copies',
             'reused world equations protected by immutable snapshots, not neural retention',
             'holdout selector uses action-known bits; causal heldout answers only read after inference',
             'candidate comparison costs two optimizer paths and reserves 8 action states from fitting',
             'all five worlds fixed 4 target equations; no autonomous rule-family discovery']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--seeds',nargs='*',type=int,default=list(DEV_SEEDS));p.add_argument('--domains',nargs='*',default=list(DOMAINS));p.add_argument('--policies',nargs='*',default=list(POLICIES));args=p.parse_args()
    result=run_development(tuple(args.seeds),tuple(args.domains),tuple(args.policies))
    with open(args.output,'w',encoding='utf-8') as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps(result['summary'],sort_keys=True))
