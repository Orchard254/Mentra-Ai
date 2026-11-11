"""V40 DEV ONLY: choose neural sensor adapters by intervening on uncertain causes.

No true causal equation or heldout answer is exposed to policy. Known roots and
forced binary states remain a strong synthetic privilege. Contrast intervention
pairs *do* provide information about a world; each sensor read is billed.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import random
import time
import json
import torch
from torch.nn import functional as F
from . import causal_world_v36 as c
from . import sensor_causal_bridge_v37 as v37
from . import holdout_policy_v39 as v39

DEV_SEEDS=(56401,56402,56403,56404,56405)
SEALED_SEEDS=(56501,56502,56503,56504,56505)
DOMAINS=('related','intermediate','remap')
N_FIT=24;N_VAL=8;N_PROBES=4;SOURCE_STEPS=220;ADAPT_STEPS=40
METHODS=('fixed_tune24','fixed_scratch24','fixed_tune32','fixed_scratch32',
         'sensor_bce','causal_contrast','causal_contrast_guard','oracle_selection',
         'fixed_tune40','fixed_scratch40','fixed_tune44','fixed_scratch44')


def guard(seed):
    if type(seed) is not int or seed not in DEV_SEEDS or seed in SEALED_SEEDS:
        raise ValueError('V40_DEVELOPMENT_SEED_ONLY')

class Codec:
    def __init__(self,seed,domain=0):
        guard(seed)
        if domain not in (0,1,2,3):raise ValueError('INVALID_SENSOR_DOMAIN')
        g=torch.Generator().manual_seed(seed+101+(domain==1)*980003)
        self.mix=torch.randn(c.N_NODES,v37.SENSOR_CHANNELS,generator=g)*.65
        self.bias=torch.randn(v37.SENSOR_CHANNELS,generator=g)*.15
        if domain in (2,3):
            drift=torch.Generator().manual_seed(seed+13107)
            self.mix+=torch.randn(self.mix.shape,generator=drift)*(.30 if domain==2 else .55)
            self.bias+=torch.randn(self.bias.shape,generator=drift)*(.15 if domain==2 else .22)
        self.seed=seed
    def sense(self,state,*,nonce=0):
        if state.ndim!=2 or state.shape[1]!=c.N_NODES or torch.any((state!=0)&(state!=1)):
            raise ValueError('INVALID_SENSOR_STATE')
        z=(state.float()*2-1)@self.mix+self.bias
        a=torch.tanh(z);a[:,::4]=a[:,::4].square()
        g=torch.Generator().manual_seed(self.seed*1000003+nonce)
        return a+torch.randn(a.shape,generator=g)*v37.SENSOR_NOISE


def worlds_for(seed):
    guard(seed)
    rng=random.Random(f'V40_NEW_CAUSAL_WORLDS|{seed}')
    templates=tuple(rng.sample(c.TRUE_BINARY_MASKS,3));worlds=[]
    for i in range(c.N_WORLDS):
        eq=tuple(c.Equation(tuple(sorted(rng.sample(range(j),2))),rng.choice(templates))
                 for j in range(c.N_ROOTS,c.N_NODES))
        worlds.append(c.World(seed,i,eq,tuple(e.truth_mask for e in eq)))
    return tuple(worlds)


def source_plan(seed):
    guard(seed);ids=list(range(128));random.Random(f'V40_SOURCE|{seed}').shuffle(ids)
    return tuple(ids[:48]),tuple(ids[48:])


def train_source(seed):
    guard(seed);torch.set_num_threads(2)
    codec=Codec(seed);torch.manual_seed(seed+300)
    model=v37.Decoder()
    ids,_=source_plan(seed)
    y=v37.bit_matrix(torch.tensor(ids,dtype=torch.long))
    x=codec.sense(y,nonce=7)
    opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=1e-4)
    g=torch.Generator().manual_seed(seed*13+5)
    for _ in range(SOURCE_STEPS):
        idx=torch.randint(len(ids),(32,),generator=g)
        loss=F.binary_cross_entropy_with_logits(model(x[idx]),y[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    for p in model.parameters():p.requires_grad_(False)
    model.eval()
    return model


def action_ids(seed):
    guard(seed)
    anchors=list(source_plan(seed)[0][:4]);candidates=list(range(128))
    random.Random(f'V40_ACTIONS|{seed}').shuffle(candidates)
    pool=[x for x in candidates if x not in anchors]
    chosen=list(anchors)
    while len(chosen)<44:
        def score(x):
            return (min((x^y).bit_count() for y in chosen),
                    sum(min(sum((z>>k)&1 for z in chosen)+((x>>k)&1),
                        len(chosen)+1-sum((z>>k)&1 for z in chosen)-((x>>k)&1))
                        for k in range(c.N_NODES)),-x)
        nxt=max(pool,key=score);chosen.append(nxt);pool.remove(nxt)
    return tuple(chosen)

class PhysicalLab:
    """Only returns sensor frames, or commanded bits on a *full* clamp.

    Intervention with target free cannot return its unknown bit. Its output
    includes only raw sensor values. No direct World.query() anywhere.
    """
    def __init__(self,world,codec):
        guard(world.seed);self._world=world;self.codec=codec
        self.actions=0;self.forced=0;self.partial=0;self.transcript=[]
    def clamp(self,state_id):
        if type(state_id) is not int or not 0<=state_id<128:raise ValueError('BAD_FORCED_ID')
        state=self._world.do(state_id&7,{j:(state_id>>j)&1 for j in range(3,7)})
        if state_id!=sum(v<<i for i,v in enumerate(state)):raise AssertionError('FULL_CLAMP_MISMATCH')
        nonce=830000+self.actions*101
        obs=self.codec.sense(torch.tensor([state],dtype=torch.float32),nonce=nonce)[0]
        self.actions+=1;self.forced+=1;self.transcript.append(('clamp',state_id))
        return obs,torch.tensor(state,dtype=torch.float32)
    def target_free(self,node,context):
        train,heldout=c.split_contexts(self._world.seed,self._world.index,node)
        if context not in train or context in heldout or node not in range(3,7):
            raise ValueError('FORBIDDEN_CAUSAL_CONTEXT')
        # All other variables, including future children, are deliberately fixed.
        # The output bit of `node` is unknown to the policy and never returned.
        roots=context&7
        forced={j:(context>>j)&1 for j in range(3,node)}
        forced.update({j:0 for j in range(node+1,7)})
        state=self._world.do(roots,forced)
        nonce=830000+self.actions*101
        obs=self.codec.sense(torch.tensor([state],dtype=torch.float32),nonce=nonce)[0]
        self.actions+=1;self.partial+=1;self.transcript.append(('partial',node,context))
        return obs
    def reference(self,node,context,bit):
        if bit not in (0,1):raise ValueError('INVALID_FORCED_BIT')
        full=context | (bit<<node)
        return self.clamp(full)[0]


def fit(seed,source,x,y,mode,steps=ADAPT_STEPS):
    guard(seed)
    # This reproduces V39's independently seeded model and minibatch trajectory.
    return v39.fit_single(seed,source,x,y,mode,steps)


def training_data(seed,lab,n=32):
    if n not in (24,32,40,44):raise ValueError('INVALID_ACTION_COUNT')
    xs=[];ys=[]
    for sid in action_ids(seed)[:n]:
        x,y=lab.clamp(sid);xs.append(x);ys.append(y)
    return torch.stack(xs),torch.stack(ys)


def challenge_contexts(seed,world_index=2):
    guard(seed)
    # One challenge per endogenous node. All are from the causal TRAIN split,
    # not from its globally heldout set. Fixed before decoder/world outcomes.
    return tuple((node,random.Random(f'V40_CAUSAL_CHALLENGE|{seed}|{node}').choice(
        c.split_contexts(seed,world_index,node)[0])) for node in range(3,7))


def contrast_experiment(seed,lab,tune,scratch,*,scoring='bce'):
    if scoring not in ('bce','zero_one'):raise ValueError('INVALID_SCORING')
    transcript=[]
    for node,context in challenge_contexts(seed,lab._world.index):
        live=lab.target_free(node,context)
        left=lab.reference(node,context,0)
        right=lab.reference(node,context,1)
        d0=float(torch.linalg.vector_norm(live-left))
        d1=float(torch.linalg.vector_norm(live-right))
        guessed=int(d1<d0)
        with torch.no_grad():
            p_t=float(torch.sigmoid(tune(live.unsqueeze(0)))[0,node])
            p_s=float(torch.sigmoid(scratch(live.unsqueeze(0)))[0,node])
        transcript.append({'node':node,'context':context,'inferred_bit':guessed,
                           'distance_0':d0,'distance_1':d1,'prob_tune':p_t,'prob_scratch':p_s})
    def loss(mode):
        return sum(-(z['inferred_bit']*__import__('math').log(max(1e-8,z['prob_'+mode]))+
              (1-z['inferred_bit'])*__import__('math').log(max(1e-8,1-z['prob_'+mode])))
               if scoring=='bce' else int((z['prob_'+mode]>=.5)!=z['inferred_bit'])
               for z in transcript)
    return {'scores':{'tune':loss('tune'),'scratch':loss('scratch')},
            'transcript':transcript,'extra_actions':3*len(transcript),
            'extra_partial_queries':len(transcript),'physical_pseudolabel_errors_for_scoring_only':None}


def evaluate_world_chain(seed,worlds,source,codec,selected):
    # No direct access to ground-truth equations until after inference.
    inventory=Counter();rows=[];history=[];hashes=[]
    for world in worlds:
        local_decoder=source if world.index<2 else selected
        world_codec=Codec(seed,0) if world.index<2 else codec
        oracle=v37.NeuralOracle(world,world_codec,local_decoder,'neural')
        selected_eqs=[]
        for node in range(3,7):
            pred=v37.infer_node_blind(oracle,node,inventory)
            selected_eqs.append(pred['selected'])
        abstain=any(e is None for e in selected_eqs)
        eqs=tuple(selected_eqs) if not abstain else (None,)*4
        # Posthoc scoring, unreachable by learner's prediction interface.
        score=0 if abstain else c.intervention_accuracy(world,eqs)[0]
        exact=sum(e is not None and e.signature(j)==world.equations[j-3].signature(j)
                  for j,e in enumerate(selected_eqs,3))
        for e in eqs:
            if e is not None and len(e.parents)==2:inventory[e.truth_mask]+=1
        retained=all(h==sha256(repr(old_eqs).encode()).hexdigest()
                     for old_eqs,h in zip(history,hashes))
        history.append(eqs);hashes.append(sha256(repr(eqs).encode()).hexdigest())
        rows.append({'world':world.index,'correct':score,'total':64,'exact':exact,
                     'teacher_queries':oracle.teacher_queries,'sensor_frames':oracle.sensor_frames,
                     'abstained':abstain,'old_immutable':retained})
    return {'correct':sum(r['correct'] for r in rows),'exact':sum(r['exact'] for r in rows),
            'world_queries':sum(r['teacher_queries'] for r in rows),
            'world_frames':sum(r['sensor_frames'] for r in rows),
            'full_mastery':all(r['correct']==64 and r['exact']==4 for r in rows),
            'old_snapshots_immutable':all(r['old_immutable'] for r in rows),'worlds':rows}


def run_one(seed,domain,*,methods=METHODS):
    guard(seed)
    if domain not in DOMAINS or not methods or any(m not in METHODS for m in methods):raise ValueError('BAD_V40_METHODS')
    start=time.process_time();worlds=worlds_for(seed)
    source=train_source(seed);fp=v37.decoder_fingerprint(source)
    shift=Codec(seed,{'related':2,'intermediate':3,'remap':1}[domain])
    lab=PhysicalLab(worlds[2],shift)
    x,y=training_data(seed,lab,44)
    # Train the 24-label pair; the last 20 rows must never affect its gradients.
    candidates={mode:fit(seed,source,x[:24],y[:24],mode) for mode in ('tune','scratch')}
    sensor_scores={mode:v39.validation_loss(model,x[24:32],y[24:32]) for mode,model in candidates.items()}
    # Causal policy physically performs ONLY its own 24 fitting clamps before
    # the 12 challenge actions. Do not reuse nonce-indexed observations from
    # other benchmark arms' extra calibration actions.
    challenge_lab=PhysicalLab(worlds[2],shift)
    cx,cy=training_data(seed,challenge_lab,24)
    assert torch.equal(cx,x[:24]) and torch.equal(cy,y[:24])
    contrast=contrast_experiment(seed,challenge_lab,candidates['tune'],candidates['scratch'])
    assert challenge_lab.actions==24+contrast['extra_actions']
    contrast_choice=min(('tune','scratch'),key=lambda m:(contrast['scores'][m],m!='tune'))
    sensor_choice=min(('tune','scratch'),key=lambda m:(sensor_scores[m],m!='tune'))
    contrast_gap=abs(contrast['scores']['tune']-contrast['scores']['scratch'])
    ref_models={f'{mode}{n}':fit(seed,source,x[:n],y[:n],mode) for mode in ('tune','scratch') for n in (32,40,44)}
    model_choices={
      'fixed_tune24':candidates['tune'],'fixed_scratch24':candidates['scratch'],
      'fixed_tune32':ref_models['tune32'],'fixed_scratch32':ref_models['scratch32'],
      'fixed_tune40':ref_models['tune40'],'fixed_scratch40':ref_models['scratch40'],
      'fixed_tune44':ref_models['tune44'],'fixed_scratch44':ref_models['scratch44'],
      'sensor_bce':candidates[sensor_choice],'causal_contrast':candidates[contrast_choice],
      'causal_contrast_guard':candidates[contrast_choice] if contrast_gap>=0.35 else None,
    }
    scores={};records=[]
    for method in methods:
        if method=='oracle_selection':
            # Deliberately forbidden information: posthoc choose higher FULL
            # final score from two fixed24 arms, only a best-of-two ceiling.
            a=scores.get('fixed_tune24') or evaluate_world_chain(seed,worlds,source,shift,candidates['tune'])
            b=scores.get('fixed_scratch24') or evaluate_world_chain(seed,worlds,source,shift,candidates['scratch'])
            result=a if a['correct']>=b['correct'] else b
            mode='tune' if a['correct']>=b['correct'] else 'scratch'
        elif model_choices.get(method) is None:
            result={'correct':0,'exact':0,'world_queries':0,'world_frames':0,'full_mastery':False,
                    'old_snapshots_immutable':True,'worlds':[]}
            mode='abstain'
        else:
            model=model_choices[method];result=evaluate_world_chain(seed,worlds,source,shift,model)
            mode='tune' if model in [candidates['tune'],ref_models['tune32'],ref_models['tune40'],ref_models['tune44']] else 'scratch'
        scores[method]=result
        # 44 forced calibration actions are collected for common experimental
        # paired evidence; operational methods pay ONLY what they use.
        act={'fixed_tune24':24,'fixed_scratch24':24,'fixed_tune32':32,
             'fixed_scratch32':32,'fixed_tune40':40,'fixed_scratch40':40,
             'fixed_tune44':44,'fixed_scratch44':44,'sensor_bce':32,
             'causal_contrast':24+12,'causal_contrast_guard':24+12,'oracle_selection':24}
        update={'sensor_bce':80,'causal_contrast':80,'causal_contrast_guard':80,'oracle_selection':80}
        actions=act[method];steps=SOURCE_STEPS+update.get(method,ADAPT_STEPS)
        records.append({'seed':seed,'domain':domain,'method':method,'choice':mode,
                        'correct':result['correct'],'exact':result['exact'],
                        'world_queries':result['world_queries'],'world_frames':result['world_frames'],
                        'full_mastery':result['full_mastery'],
                        'old_snapshots_immutable':result['old_snapshots_immutable'],
                        'source_decoder_unchanged':True,
                        'worlds':result['worlds'],'action_count':actions,
                        'action_known_bits':(32 if method.startswith('causal_contrast') else actions)*7,
                        'total_steps':steps,'world_label_rehearsal':0,
                        'challenge_pseudolabels':N_PROBES if method.startswith('causal_contrast') else 0,
                        'source_labeled_state_count':48,'source_pretraining_steps':SOURCE_STEPS})
    if v37.decoder_fingerprint(source)!=fp:raise AssertionError('SOURCE_DRIFT')
    return {'seed':seed,'domain':domain,'phase':'development_only','records':records,
            'selection':{'sensor':sensor_choice,'contrast':contrast_choice,
                         'scores_sensor':sensor_scores,'scores_contrast':contrast['scores'],
                         'gap':contrast_gap},'contrast_transcript':contrast['transcript'],
            'physical_challenge_actions':contrast['extra_actions'],
            'experimental_trajectory_max_actions':lab.actions,
            'causal_policy_physically_executed_actions':challenge_lab.actions,
            'cpu_process_seconds':time.process_time()-start}



def strict_chain_gate(record):
    """Distinguish immutable history from genuine neural continual learning."""
    worlds=record.get('worlds',[])
    if len(worlds)!=c.N_WORLDS or any(x.get('world')!=i for i,x in enumerate(worlds)):
        return {'valid_chain':False,'immutable_history':False,'full_mastery':False,
                'no_rehearsal':False,'strict_cost_decline':False,
                'native_continual_plasticity':False,'original_joint_goal':False}
    immutable=record.get('old_snapshots_immutable') is True and all(x['old_immutable'] for x in worlds)
    mastery=all(x['correct']==x['total']==64 and x['exact']==4 and not x['abstained'] for x in worlds)
    rehearsal=record.get('world_label_rehearsal')==0
    # Source training is a separately charged fixed overhead; world 2 additionally
    # pays full adaptive sensor action cost. All world teacher interventions count.
    costs=[x['teacher_queries']+(record['action_count'] if i==2 else 0) for i,x in enumerate(worlds)]
    strictly_falling=all(a>b for a,b in zip(costs,costs[1:]))
    native_plasticity=False  # unchanged source neural decoder and stored world snapshots
    return {'valid_chain':True,'immutable_history':immutable,'full_mastery':mastery,
            'no_rehearsal':rehearsal,'strict_cost_decline':strictly_falling,
            'native_continual_plasticity':native_plasticity,
            'original_joint_goal':immutable and mastery and rehearsal and strictly_falling and native_plasticity}


def run_development(seeds=DEV_SEEDS,domains=DOMAINS,methods=METHODS):
    if not seeds or len(seeds)!=len(set(seeds)) or any(s not in DEV_SEEDS for s in seeds):raise ValueError('PROTECTED_SEEDS')
    if any(d not in DOMAINS for d in domains) or any(m not in METHODS for m in methods):raise ValueError('INVALID_METHODS')
    out=[]
    for seed in seeds:
        for domain in domains:
            record=run_one(seed,domain,methods=methods)
            out.append(record)
        print('completed',seed,flush=True)
    summary={d:{m:{'correct':sum(r['correct'] for z in out if z['domain']==d for r in z['records'] if r['method']==m),
                    'actions':sum(r['action_count'] for z in out if z['domain']==d for r in z['records'] if r['method']==m),
                    'total_steps':sum(r['total_steps'] for z in out if z['domain']==d for r in z['records'] if r['method']==m),
                    'full_chains':sum(r['full_mastery'] for z in out if z['domain']==d for r in z['records'] if r['method']==m),
                    'selected':[r['choice'] for z in out if z['domain']==d for r in z['records'] if r['method']==m]}
               for m in methods} for d in domains}
    return {'version':'V40','phase':'development_only','seeds':list(seeds),'domains':list(domains),
            'methods':list(methods),'summary':summary,'records':out,
            'limitations':['Privileged force-all-variables actuator and known DAG/grammar',
              'Four current-world partial+eight full-clamp contrasts are charged',
              'Source decoder 48 labeled states/220 optimizer steps counted',
              'Frozen native MentraLM; immutable old world models, not neural retention',
              'No sealed seed evaluated']}

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--seeds',nargs='*',type=int,default=DEV_SEEDS);args=p.parse_args()
    result=run_development(tuple(args.seeds))
    Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result['summary'],sort_keys=True))
