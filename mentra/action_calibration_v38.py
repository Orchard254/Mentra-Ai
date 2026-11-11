"""V38 development: intervention-grounded perceptual recalibration after unknown sensor shift.

The learner does not receive latent outcome bits or causal rules. A deliberately
powerful controller can force ALL seven variables to known 0/1 values, then
observe its sensor readings. Such forced values are self-supervised labels
from its OWN ACTUATOR commands, and every clamp/query/gradient step is counted.
This is not an unrestricted causal self-correction or a general intelligence.

V38 is a separate development cohort; no V36/V37 protected seeds used.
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
from torch import nn
from torch.nn import functional as F
from . import causal_world_v36 as c
from . import sensor_causal_bridge_v37 as v37

DEV_SEEDS = (56001, 56002, 56003, 56004, 56005)
SEALED_SEEDS = (56101, 56102, 56103, 56104, 56105)
SHARED_BAD_SEEDS = set(c.SEALED_SEEDS) | set(v37.SEALED_SEEDS) | set(SEALED_SEEDS)
SOURCE_TRAIN_STATES = 48
SOURCE_STEPS = 220
ADAPT_STEPS = 220
FAST_ADAPT_STEPS = 40
PROBE_COUNT = 4
ARMS = ('stable', 'stable_probe', 'shift_noadapt', 'shift_probe_only', 'shift_guard',
        'shift_tune_16','shift_tune_32','shift_tune_48',
        'shift_scratch_32','shift_wrong_32','shift_random_32',
        'shift_tune_linear_32','shift_fast_tune_32','shift_fast_scratch_32',
        'drift_noadapt','drift_guard','drift_tune_16','drift_tune_32',
        'drift_scratch_16','drift_scratch_32','drift_random_16',
        'drift_fast_tune_16','drift_fast_scratch_16',
        'drift_fast_tune_32','drift_fast_scratch_32',
        'adaptive_drift_32','adaptive_remap_32','adaptive_mid_32',
        'mid_tune_32','mid_scratch_32')


def check_seed(seed):
    if type(seed) is not int or seed not in DEV_SEEDS or seed in SHARED_BAD_SEEDS:
        raise ValueError('V38_DEVELOPMENT_SEEDS_ONLY')


class Codec:
    """Same 28-channel nonlinear V37 observation process; new seed guard."""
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
    def sense(self,state:torch.Tensor,*,nonce:int=0):
        if state.ndim!=2 or state.shape[1]!=c.N_NODES or torch.any((state!=0)&(state!=1)):
            raise ValueError('BAD_SENSOR_STATE')
        z=(state.float()*2-1)@self.mix+self.bias
        a=torch.tanh(z)
        a[:,::4]=a[:,::4].square()
        g=torch.Generator().manual_seed(self.seed*1000003+nonce)
        return a+torch.randn(a.shape,generator=g)*v37.SENSOR_NOISE


def generated_worlds(seed:int):
    check_seed(seed)
    rng=random.Random(f'V38_NEW_CAUSAL_WORLDS|{seed}')
    repertoire=tuple(rng.sample(c.TRUE_BINARY_MASKS,3))
    worlds=[]
    for i in range(c.N_WORLDS):
        rules=[]
        for node in range(c.N_ROOTS,c.N_NODES):
            parents=tuple(sorted(rng.sample(range(node),2)))
            rules.append(c.Equation(parents,rng.choice(repertoire)))
        worlds.append(c.World(seed,i,tuple(rules),tuple(eq.truth_mask for eq in rules)))
    return tuple(worlds)


def init_source(seed:int, codec:Codec, *,linear=False):
    check_seed(seed);torch.set_num_threads(2)
    torch.manual_seed(seed+300)
    decoder=v37.Decoder(linear=linear)
    ids=list(range(128));random.Random(f'V38_SOURCE_CALIBRATION|{seed}').shuffle(ids)
    train_ids=torch.tensor(ids[:SOURCE_TRAIN_STATES],dtype=torch.long)
    heldout_ids=torch.tensor(ids[SOURCE_TRAIN_STATES:],dtype=torch.long)
    train=v37.bit_matrix(train_ids)
    obs=codec.sense(train,nonce=7)
    val=codec.sense(v37.bit_matrix(heldout_ids[:16]),nonce=37)
    threshold=float(torch.cdist(val,obs).min(1).values.max()*1.05)
    decoder.register_buffer('source_sensor_bank',obs.detach().clone())
    decoder.register_buffer('source_novelty_threshold',torch.tensor(threshold))
    # Store four *unlabeled* reference signatures for known source-action IDs.
    # Repeated source observations determine a sensor-noise tolerance without
    # consulting any new-domain response or heldout causal answer.
    repeat=codec.sense(train[:PROBE_COUNT],nonce=734)
    source_anchor_threshold=3.0*float(torch.linalg.vector_norm(repeat-obs[:PROBE_COUNT],dim=1).max())
    decoder.register_buffer('source_anchor_ids',train_ids[:PROBE_COUNT].clone())
    decoder.register_buffer('source_anchor_threshold',torch.tensor(source_anchor_threshold))
    opt=torch.optim.AdamW(decoder.parameters(),lr=.012,weight_decay=1e-4)
    g=torch.Generator().manual_seed(seed*13+5)
    for _ in range(SOURCE_STEPS):
        idx=torch.randint(SOURCE_TRAIN_STATES,(32,),generator=g)
        loss=F.binary_cross_entropy_with_logits(decoder(obs[idx]),train[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    for p in decoder.parameters():p.requires_grad_(False)
    decoder.eval()
    with torch.no_grad():
        x=codec.sense(v37.bit_matrix(heldout_ids[16:]),nonce=73)
        b=v37.bit_matrix(heldout_ids[16:])
        decoded=(decoder(x).sigmoid()>=.5).float()
        exact_vectors=int((decoded==b).all(1).sum())
        correct_bits=int((decoded==b).sum())
    return decoder,dict(source_labeled_episodes=SOURCE_TRAIN_STATES,
                        source_labeled_bits=SOURCE_TRAIN_STATES*c.N_NODES,
                        source_optimizer_steps=SOURCE_STEPS,
                        source_label_presentations=SOURCE_STEPS*32*c.N_NODES,
                        unlabeled_source_validation_episodes=16,
                        source_repeat_anchor_frames=PROBE_COUNT,
                        source_training_sensor_frames=SOURCE_TRAIN_STATES,
                        source_heldout_scoring_frames=len(heldout_ids[16:]),
                        source_anchor_threshold=source_anchor_threshold,
                        source_heldout_correct_bits=correct_bits,
                        source_heldout_possible_bits=int(b.numel()),
                        source_heldout_exact_vectors=exact_vectors,
                        source_state_sha256=sha256(bytes(train_ids.tolist())).hexdigest(),
                        source_threshold=threshold,
                        source_params=sum(p.numel() for p in decoder.parameters()),
                        source_reference_floats=int(obs.numel()))


def state_plan(seed:int,budget:int,policy:str):
    check_seed(seed)
    if budget not in (4,16,32,48) or policy not in ('diverse','random'):
        raise ValueError('BAD_CALIBRATION_PLAN')
    source_ids=list(range(128))
    random.Random(f'V38_SOURCE_CALIBRATION|{seed}').shuffle(source_ids)
    probes=source_ids[:PROBE_COUNT]
    ids=list(range(128));random.Random(f'V38_PROBES|{seed}').shuffle(ids)
    pool=[x for x in ids if x not in probes]
    if policy=='random':return tuple(probes+pool[:budget-PROBE_COUNT])
    chosen=list(probes)
    def dist(x,y):return (x^y).bit_count()
    while len(chosen)<budget:
        def score(x):
            # Known action-state design only; no hidden truth, heldout outcome,
            # or future sensor frame is consulted for experimental selection.
            coverage=sum(min(sum((v>>k)&1 for v in chosen)+((x>>k)&1),
                             len(chosen)+1-sum((v>>k)&1 for v in chosen)-((x>>k)&1))
                         for k in range(c.N_NODES))
            return (min(dist(x,y) for y in chosen),coverage,-x)
        new=max(pool,key=score)
        pool.remove(new);chosen.append(new)
    return tuple(chosen)


class Actuator:
    """Interventional observation interface. Labels come from action commands.

    Does not expose world.query, causal equations, or naturally occurring target
    bits. The private simulator may calculate a full intervention response to
    render sensors; it MUST be all-clamped and match the commanded state.
    """
    def __init__(self,world:c.World,codec:Codec):
        check_seed(world.seed)
        self._world=world;self._codec=codec;self.actions=0;self.known_labels=0
        self.transcript=[]
    def full_clamp(self,state_id:int):
        if type(state_id) is not int or not 0<=state_id<128:raise ValueError('BAD_INTERVENTION')
        roots=state_id & ((1<<c.N_ROOTS)-1)
        forced={j:(state_id>>j)&1 for j in range(c.N_ROOTS,c.N_NODES)}
        # This is an intervention (not a teacher answer); all nodes are forced
        # and the expected state follows directly from the action command.
        state=self._world.do(roots,forced)
        commanded=tuple((state_id>>j)&1 for j in range(c.N_NODES))
        if state!=commanded:raise AssertionError('ACTUATOR_COMMAND_CONTRADICTION')
        obs=self._codec.sense(torch.tensor([state],dtype=torch.float32),nonce=700000+self.actions*17)
        self.actions+=1;self.known_labels+=c.N_NODES
        self.transcript.append(state_id)
        return obs.squeeze(0),torch.tensor(commanded,dtype=torch.float32)


def collect_action_data(seed:int,world:c.World,codec:Codec,budget:int,policy:str='diverse'):
    check_seed(seed)
    plan=state_plan(seed,budget,policy)
    actuator=Actuator(world,codec)
    xs=[];ys=[]
    for s in plan:
        x,y=actuator.full_clamp(s);xs.append(x);ys.append(y)
    return torch.stack(xs),torch.stack(ys),{'action_clamps':actuator.actions,
        'known_action_bits':actuator.known_labels,
        'action_plan_sha256':sha256(bytes(plan)).hexdigest(),
        'action_ids':plan,
        'world_hidden_teacher_labels_used':0}


def shift_alarm(decoder:v37.Decoder,x:torch.Tensor,y:torch.Tensor, *,n=PROBE_COUNT):
    if n!=PROBE_COUNT:raise ValueError('BAD_PROBE_COUNT')
    with torch.no_grad():
        d=torch.cdist(x[:n],decoder.source_sensor_bank).min(1).values
        alarms=int((d>decoder.source_novelty_threshold).sum())
        bit_mismatches=int(((decoder(x[:n]).sigmoid()>=.5)!=y[:n].bool()).sum())
        # Stronger action-conditioned novelty: compare an EXACT known forced
        # action with the source sensor reading for that same bit vector.
        # Neither the hidden causal equation nor its outcome is read here.
        anchor_distance=torch.linalg.vector_norm(x[:n]-decoder.source_sensor_bank[:n],dim=1)
        anchor_mismatches=int((anchor_distance>decoder.source_anchor_threshold).sum())
    return (anchor_mismatches>=2 or alarms>=2 or bit_mismatches>=2),alarms,bit_mismatches,anchor_mismatches,tuple(float(z) for z in anchor_distance)




def select_adapter_from_anchor(anchor_distances:tuple[float,...])->str:
    """Predeclared, development-only heuristic; sees sensor deltas, never truth.

    This threshold is NOT guaranteed to work between a small drift and a full
    remapping. The V38 intermediate-shift negative control probes that failure.
    """
    if len(anchor_distances)!=PROBE_COUNT or any(
        not (0<=d<10000) for d in anchor_distances):
        raise ValueError('BAD_ACTION_CONSISTENCY_EVIDENCE')
    return 'scratch' if sum(anchor_distances)/len(anchor_distances)>3.25 else 'tune'


def adapt_decoder(seed:int,source:v37.Decoder,x:torch.Tensor,y:torch.Tensor,arm:str, *, override_mode:str|None=None):
    check_seed(seed)
    if arm not in ARMS or x.shape[0]!=y.shape[0] or x.shape[1]!=v37.SENSOR_CHANNELS or y.shape[1]!=c.N_NODES:
        raise ValueError('BAD_UPDATE_PROTOCOL')
    if override_mode not in (None,'scratch','tune'):raise ValueError('BAD_ADAPT_MODE')
    torch.manual_seed(seed+300 if arm=='shift_scratch_32' else seed+33011)
    use_scratch=override_mode=='scratch' or (override_mode is None and arm in ('shift_scratch_32','drift_scratch_16','drift_scratch_32',
               'shift_fast_scratch_32','drift_fast_scratch_16','drift_fast_scratch_32','mid_scratch_32'))
    if use_scratch:
        model=v37.Decoder()
    else:
        model=deepcopy(source)
    # Regulated action-label corruption is deliberately a negative control.
    target=y.clone()
    if arm=='shift_wrong_32':
        for j in range(c.N_NODES):
            perm=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed*7+3+j))
            target[:,j]=y[perm,j]
    for p in model.parameters():p.requires_grad_(True)
    opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=1e-4)
    g=torch.Generator().manual_seed(seed+300001)
    steps=FAST_ADAPT_STEPS if 'fast_' in arm or arm.startswith(('adaptive_','mid_')) else ADAPT_STEPS
    start=time.process_time()
    for _ in range(steps):
        batch=torch.randint(len(x),(32,),generator=g)
        loss=F.binary_cross_entropy_with_logits(model(x[batch]),target[batch])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    for p in model.parameters():p.requires_grad_(False)
    model.eval()
    return model,{'adapt_optimizer_steps':steps,
                  'adapt_bit_label_presentations':steps*32*c.N_NODES,
                  'adapted_parameters':sum(p.numel() for p in model.parameters()),
                  'adapt_process_cpu_seconds':time.process_time()-start}


def evaluate_chain(seed:int,arm:str):
    check_seed(seed)
    if arm not in ARMS:raise ValueError('V38_UNSUPPORTED_ARM')
    stable_codec=Codec(seed,domain=0)
    source,meta=init_source(seed,stable_codec,linear=(arm=='shift_tune_linear_32'))
    source_hash=v37.decoder_fingerprint(source)
    worlds=generated_worlds(seed)
    active=source
    tuned=None
    probe_record={}
    inventory=Counter()
    stage=[];history=[];old_hashes=[]
    shifted=arm not in ('stable','stable_probe')
    for world in worlds:
        if shifted and world.index>=2:
            domain=2 if 'drift' in arm else 3 if 'mid' in arm else 1
            codec=Codec(seed,domain=domain)
        else:codec=stable_codec
        if world.index==2 and (shifted or arm=='stable_probe'):
            plan_policy='random' if arm in ('shift_random_32','drift_random_16') else 'diverse'
            budget={'shift_tune_16':16,'shift_tune_32':32,'shift_tune_48':48,
                    'shift_scratch_32':32,'shift_wrong_32':32,'shift_random_32':32,
                    'shift_tune_linear_32':32,
                    'shift_fast_tune_32':32,'shift_fast_scratch_32':32,
                    'drift_tune_16':16,'drift_tune_32':32,
                    'drift_scratch_16':16,'drift_scratch_32':32,'drift_random_16':16,
                    'drift_fast_tune_16':16,'drift_fast_scratch_16':16,
                    'drift_fast_tune_32':32,'drift_fast_scratch_32':32,
                    'adaptive_drift_32':32,'adaptive_remap_32':32,'adaptive_mid_32':32,
                    'mid_tune_32':32,'mid_scratch_32':32}.get(arm,PROBE_COUNT)
            x,y,action_meta=collect_action_data(seed,world,codec,budget,plan_policy)
            alarm,n_alarm,bit_mismatch,anchor_mismatch,anchor_deltas=shift_alarm(source,x,y)
            probe_record={'novelty_alarm':alarm,'novelty_alarms_out_of_four':n_alarm,
                          'anchor_distances':anchor_deltas,
                          'anchor_mismatches':anchor_mismatch,
                          'source_anchor_threshold':meta['source_anchor_threshold'],
                          'action_bit_mismatches':bit_mismatch,
                          'shift_probe_actions':PROBE_COUNT,'action':action_meta,
                          'new_sensor_training_labels_from_hidden_world':0}
            if arm.startswith(('shift_tune_','drift_tune_')) or arm in ('shift_scratch_32','shift_wrong_32','shift_random_32',
                    'shift_fast_tune_32','shift_fast_scratch_32','drift_scratch_16','drift_scratch_32','drift_random_16',
        'drift_fast_tune_16','drift_fast_scratch_16',
        'drift_fast_tune_32','drift_fast_scratch_32',
                    'adaptive_drift_32','adaptive_remap_32','adaptive_mid_32',
                    'mid_tune_32','mid_scratch_32'):
                if alarm:
                    if arm.startswith('adaptive_'):
                        mean_distance=sum(anchor_deltas)/len(anchor_deltas)
                        policy=select_adapter_from_anchor(anchor_deltas)
                        probe_record['adaptive_selected_policy']=policy
                        probe_record['adaptive_mean_anchor_distance']=mean_distance
                        tuned,adaptmeta=adapt_decoder(seed,source,x,y,arm,override_mode=policy)
                    else:tuned,adaptmeta=adapt_decoder(seed,source,x,y,arm)
                    active=tuned;probe_record['adaptation']=adaptmeta
                else:
                    probe_record['adaptation_skipped_due_to_novelty_gate']=True
            elif arm in ('shift_guard','drift_guard'):
                probe_record['post_shift_abstain']=alarm
        neural=v37.NeuralOracle(world,codec,active,'neural')
        skip=(arm in ('shift_guard','drift_guard') and world.index>=2 and probe_record.get('post_shift_abstain',False))
        chosen=[];record=[]
        if not skip:
            for node in range(c.N_ROOTS,c.N_NODES):
                pred=v37.infer_node_blind(neural,node,inventory)
                eq=pred['selected'];chosen.append(eq)
                record.append({'verdict':pred['verdict'],'queries':pred['teacher_query_count'],
                               'exact':eq is not None and eq.signature(node)==world.equations[node-c.N_ROOTS].signature(node)})
        abstain=skip or any(eq is None for eq in chosen) or len(chosen)!=c.N_NODES-c.N_ROOTS
        eqs=tuple(chosen) if not abstain else tuple([None]*(c.N_NODES-c.N_ROOTS))
        score=0 if abstain else c.intervention_accuracy(world,eqs)[0]
        unchanged=all(sha256(repr(eqs_old).encode()).hexdigest()==h for (_,eqs_old),h in zip(history,old_hashes))
        old_scores=[None if any(x is None for x in eqs_old) else c.intervention_accuracy(w,eqs_old)[0] for w,eqs_old in history]
        history.append((world,eqs));old_hashes.append(sha256(repr(eqs).encode()).hexdigest())
        if not abstain:
            for eq in eqs:
                if len(eq.parents)==2:inventory[eq.truth_mask]+=1
        stage.append({'world':world.index,'shifted_sensor':shifted and world.index>=2,
            'retention_matrix':old_scores+[None if abstain else score],
            'world_abstained':abstain,'causal_predictions_correct':score,
            'exact_equations':sum(r['exact'] for r in record),
            'sensor_bit_errors_scoring_only':neural.prediction_errors,
            'teacher_queries':neural.teacher_queries,'sensor_frames':neural.sensor_frames,
            'prior_world_retention_readonly':old_scores,
            'older_world_models_unchanged':unchanged,
            'old_labeled_world_rehearsal':0,'per_node':record})
    return {'seed':seed,'arm':arm,'calibration':meta,'probe':probe_record,'stages':stage,
        'causal_predictions_correct':sum(x['causal_predictions_correct'] for x in stage),
        'causal_predictions_possible':len(stage)*64,
        'exact_causal_equations':sum(x['exact_equations'] for x in stage),
        'worlds_accepted':sum(not x['world_abstained'] for x in stage),
        'shifted_worlds_accepted':sum(not x['world_abstained'] for x in stage[2:]),
        'sensor_errors':sum(x['sensor_bit_errors_scoring_only'] for x in stage),
        'causal_teacher_queries':sum(x['teacher_queries'] for x in stage),
        'sensor_frames_total':sum(x['sensor_frames'] for x in stage)+probe_record.get('action',{}).get('action_clamps',0),
        'calibration_action_clamps':probe_record.get('action',{}).get('action_clamps',0),
        'total_optimizer_steps':SOURCE_STEPS+probe_record.get('adaptation',{}).get('adapt_optimizer_steps',0),
        'source_calibration_sensor_frames':meta['source_training_sensor_frames']+meta['source_repeat_anchor_frames'],
        'total_source_and_world_training_sensor_frames':meta['source_training_sensor_frames']+meta['source_repeat_anchor_frames']+sum(x['sensor_frames'] for x in stage)+probe_record.get('action',{}).get('action_clamps',0),
        'old_source_decoder_unchanged':source_hash==v37.decoder_fingerprint(source),
        'old_world_models_unchanged':all(x['older_world_models_unchanged'] for x in stage),
        'old_world_labeled_examples_rehearsed':0}



def chain_integrity_gate(record:dict)->dict[str,bool]:
    """Explicit strict audit; no model should pass on mere stored immutability."""
    stages=record.get('stages',())
    if len(stages)!=c.N_WORLDS or any(len(s.get('retention_matrix',()))!=i+1
                                        for i,s in enumerate(stages)):
        raise ValueError('INVALID_V38_RETENTION_MATRIX')
    old_retained=record['old_world_models_unchanged'] and record['old_source_decoder_unchanged']
    for i,s in enumerate(stages):
        expected=s['retention_matrix'][i]
        for future in stages[i+1:]:
            if future['retention_matrix'][i]!=expected:old_retained=False
    mastered=all(not s['world_abstained'] and s['exact_equations']==4
                 and s['causal_predictions_correct']==64 for s in stages)
    no_rehearsal=record.get('old_world_labeled_examples_rehearsed',1)==0 and all(
        s.get('old_labeled_world_rehearsal',1)==0 for s in stages)
    cost=[s['teacher_queries'] for s in stages]
    # Charge the forced intervention actions to world 2, where they occurred.
    cost[2]+=record['calibration_action_clamps']
    decreasing=all(a>b for a,b in zip(cost,cost[1:]))
    return {'immutable_old_worlds_and_source':old_retained,
            'five_world_full_mastery':mastered,
            'no_past_world_labeled_rehearsal':no_rehearsal,
            'strictly_declining_new_world_interventions':decreasing,
            'joint_goal':old_retained and mastered and no_rehearsal and decreasing}


def run_development(seeds=DEV_SEEDS,arms=ARMS):
    if not seeds or len(set(seeds))!=len(seeds) or any(seed not in DEV_SEEDS for seed in seeds):
        raise ValueError('V38_PROTECTED_SEEDS')
    if not arms or any(arm not in ARMS for arm in arms):raise ValueError('V38_UNKNOWN_ARMS')
    start=time.process_time()
    records=[]
    for seed in seeds:
        for arm in arms:
            records.append(evaluate_chain(seed,arm))
    summary={arm:{'correct':sum(r['causal_predictions_correct'] for r in records if r['arm']==arm),
                  'possible':sum(r['causal_predictions_possible'] for r in records if r['arm']==arm),
                  'exact_equations':sum(r['exact_causal_equations'] for r in records if r['arm']==arm),
                  'worlds_accepted':sum(r['worlds_accepted'] for r in records if r['arm']==arm),
                  'shifted_worlds_accepted':sum(r['shifted_worlds_accepted'] for r in records if r['arm']==arm),
                  'causal_teacher_queries':sum(r['causal_teacher_queries'] for r in records if r['arm']==arm),
                  'forced_full_clamp_actions':sum(r['calibration_action_clamps'] for r in records if r['arm']==arm),
                  'sensor_frames_total':sum(r['sensor_frames_total'] for r in records if r['arm']==arm),
                  'source_supervised_episodes':sum(r['calibration']['source_labeled_episodes'] for r in records if r['arm']==arm),
                  'source_steps':len(seeds)*SOURCE_STEPS,
                  'adapt_optimizer_steps':sum(r['total_optimizer_steps']-SOURCE_STEPS for r in records if r['arm']==arm),
                  'older_decoders_unchanged':all(r['old_source_decoder_unchanged'] for r in records if r['arm']==arm),
                  'world_models_unchanged':all(r['old_world_models_unchanged'] for r in records if r['arm']==arm)} for arm in arms}
    return {'phase':'development_only','v38_seeds':list(seeds),'arms':list(arms),
            'summary':summary,'records':records,'elapsed_cpu_seconds':time.process_time()-start,
            'notes':['Forced seven-bit interventions give fully known action states; these are strong privileged *action labels*, not hidden world teacher outcomes.',
                     'Novelty probes and all recalibration actions are counted as interventions/sensor frames; they are distinct from causal-world teacher queries.',
                     'Original source decoder copied, not overwritten. Model-specific weights and both native/world causal hypotheses retained by storage, not learned gradient protection.',
                     'World structural equations, held-out answers and scoring-only sensor error counters never enter adaptation.',
                     'Sensor change occurs after world 1 under a new random observation mixing matrix; topology and variable identities stay supplied.',
                     'V38 development seeds never overlap V36/V37 sealed seeds. This is not original MentraLM plasticity, no general intelligence, no autonomous concept invention.']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seeds',nargs='*',type=int,default=list(DEV_SEEDS));p.add_argument('--arms',nargs='*',default=list(ARMS));args=p.parse_args()
    result=run_development(tuple(args.seeds),tuple(args.arms))
    with open(args.output,'w',encoding='utf-8') as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps(result['summary'],sort_keys=True))
