"""V37 development: supervised neural sensor decoding -> V36 causal inference.

This is a *bounded neuro-symbolic bridge*, not general intelligence or latent
concept discovery: source sensor labels, bit semantics, intervention target,
world ordering and <=2-parent hypothesis grammar remain supplied. Calibration
is charged independently of causal teacher queries. No past-world data replay.

No V28..V36 protected seeds are used. Do not run V37 sealed seeds here.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from collections import Counter
import random
import time
from typing import Any
import torch
from torch import nn
from torch.nn import functional as F
from . import causal_world_v36 as causal

DEV_SEEDS=(55801,55802,55803,55804,55805)
SEALED_SEEDS=(55901,55902,55903,55904,55905)
ARMS=('oracle','neural','neural_verify','neural_triplicate','neural_uncertainty_guard','linear','shuffled','untrained','sensor_shift','sensor_shift_guard')
SENSOR_CHANNELS=28
CALIBRATION_STATES=48
CALIBRATION_STEPS=220
CALIBRATION_BATCH=32
SENSOR_NOISE=0.025
CONFIRM_THRESHOLD=0.78
CONFIRM_EXTRA_FRAMES=2


def _validate_seed(seed: int)->None:
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('V37_DEVELOPMENT_SEED_ONLY')


def bit_matrix(ids:torch.Tensor)->torch.Tensor:
    if ids.dtype!=torch.long or ids.ndim!=1 or torch.any((ids<0)|(ids>=128)):
        raise ValueError('V37_INVALID_STATE_IDS')
    return ((ids[:,None] >> torch.arange(causal.N_NODES))&1).float()


class ObservationCodec:
    """A fixed unknown sensor generative process shared across worlds/contexts.

    The learner never gets the mixing matrix. 28 channels are nonlinearly mixed
    readings of 7 hidden physical variables, with independently seeded noise.
    This is deliberately easy enough for supervised calibration to work; do
    not interpret as unstructured vision or representation discovery.
    """
    def __init__(self,seed:int,*,domain:int=0):
        _validate_seed(seed)
        if domain not in (0,1):raise ValueError('V37_INVALID_SENSOR_DOMAIN')
        gen=torch.Generator().manual_seed(seed+101+domain*980003)
        self.mix=torch.randn(causal.N_NODES,SENSOR_CHANNELS,generator=gen)*0.65
        self.bias=torch.randn(SENSOR_CHANNELS,generator=gen)*0.15
        self.seed=seed
    def sense(self,states:torch.Tensor,*,nonce:int=0)->torch.Tensor:
        if states.ndim!=2 or tuple(states.shape[1:])!=(causal.N_NODES,) or torch.any((states!=0)&(states!=1)):
            raise ValueError('V37_BAD_SENSOR_STATES')
        z=(states.float()*2-1)@self.mix+self.bias
        # Even number channels emphasize nonlinear but deterministic interactions.
        a=torch.tanh(z)
        a[:,::4]=a[:,::4].square()
        gen=torch.Generator().manual_seed(self.seed*1000003+nonce)
        noise=torch.randn(a.shape,generator=gen)*SENSOR_NOISE
        return a+noise


class Decoder(nn.Module):
    def __init__(self,*,linear:bool=False):
        super().__init__()
        self.net=(nn.Linear(SENSOR_CHANNELS,causal.N_NODES) if linear else
                  nn.Sequential(nn.Linear(SENSOR_CHANNELS,48),nn.Tanh(),
                                nn.Linear(48,causal.N_NODES)))
    def forward(self,x):return self.net(x)


def calibrate(seed:int,codec:ObservationCodec,arm:str):
    _validate_seed(seed)
    if arm not in ARMS:raise ValueError('V37_UNKNOWN_ARM')
    torch.set_num_threads(2)
    torch.manual_seed(seed+300)
    model=Decoder(linear=arm=='linear')
    ids=list(range(128));random.Random(f'V37_CALIBRATION|{seed}').shuffle(ids)
    train_ids=torch.tensor(ids[:CALIBRATION_STATES],dtype=torch.long)
    test_ids=torch.tensor(ids[CALIBRATION_STATES:],dtype=torch.long)
    train_labels=bit_matrix(train_ids)
    x=codec.sense(train_labels,nonce=7)
    train_targets=train_labels.clone()
    if arm=='shuffled':
        # Same input rows and label marginal counts, wrong correspondences.
        for j in range(causal.N_NODES):
            perm=torch.randperm(len(x),generator=torch.Generator().manual_seed(seed*11+j))
            train_targets[:,j]=train_labels[perm,j]
    # An unlabeled 16-state validation set fixes the sensor-distribution
    # novelty threshold *before* any future worlds are seen. It does not use
    # causal target outcomes or the source validation state's latent labels.
    source_validation=codec.sense(bit_matrix(test_ids[:16]),nonce=37)
    nearest=torch.cdist(source_validation,x).min(1).values
    novelty_threshold=float(nearest.max()*1.05)
    model.register_buffer('source_sensor_bank',x.detach().clone())
    model.register_buffer('source_novelty_threshold',torch.tensor(novelty_threshold))
    start=time.process_time()
    if arm not in ('oracle','untrained'):
        opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=1e-4)
        g=torch.Generator().manual_seed(seed*13+5)
        for _ in range(CALIBRATION_STEPS):
            batch=torch.randint(len(train_ids),(CALIBRATION_BATCH,),generator=g)
            logits=model(x[batch])
            loss=F.binary_cross_entropy_with_logits(logits,train_targets[batch])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    for p in model.parameters():p.requires_grad_(False)
    model.eval()
    with torch.no_grad():
        # Reserve 16 UNLABELED source-validation states for the novelty gate,
        # and a disjoint 64-state sensor generalization test.
        decoder_test_ids=test_ids[16:]
        heldout_states=bit_matrix(decoder_test_ids)
        heldout_obs=codec.sense(heldout_states,nonce=73)
        decoded=(model(heldout_obs).sigmoid()>=.5).float()
        correct=int((decoded==heldout_states).sum())
        all_vectors=int((decoded==heldout_states).all(1).sum())
    return model,{'arm':arm,'calibration_episodes':len(train_ids) if arm not in ('oracle','untrained') else 0,
                  'calibration_labeled_bits':int(train_targets.numel()) if arm not in ('oracle','untrained') else 0,
                  'calibration_optimizer_steps':CALIBRATION_STEPS if arm not in ('oracle','untrained') else 0,
                  'calibration_label_presentations':CALIBRATION_STEPS*CALIBRATION_BATCH*causal.N_NODES if arm not in ('oracle','untrained') else 0,
                  'sensor_decoder_parameters':sum(p.numel() for p in model.parameters()),
                  'heldout_sensor_bits_correct':correct,'heldout_sensor_bits_total':len(decoder_test_ids)*causal.N_NODES,
                  'heldout_sensor_vectors_correct':all_vectors,'heldout_sensor_vectors_total':len(decoder_test_ids),
                  'calibration_state_id_sha256':sha256(bytes(train_ids.tolist())).hexdigest(),
                  'unlabeled_calibration_validation_episodes':16,
                  'sensor_novelty_threshold':novelty_threshold,
                  'source_reference_floats':int(x.numel()),
                  'calibration_cpu_seconds':time.process_time()-start}


class NeuralOracle:
    """Binary interventions are known; only their *outcome* is sensed.

    V36's learner does not get direct world.query labels. It asks this wrapper
    to clamp all preceding nodes; outcome is inferred by frozen decoder.
    The inference function receives only this observational interface, never
    any equation ground truth or held-out answers. Evaluation is external.
    """
    def __init__(self,world:causal.World,codec:ObservationCodec,decoder:Decoder|None,arm:str):
        if arm not in ARMS:raise ValueError('V37_UNKNOWN_ARM')
        self._world=world
        self.codec=codec
        self.decoder=decoder
        self.arm=arm
        self.seed=world.seed
        self.index=world.index
        self.teacher_queries=0
        self.sensor_frames=0
        self.uncertain_events=0
        self.oracle_labels_seen=0
        self.all_query_contexts=[]
        self.prediction_errors=0
        self.ood_sensor_events=0

    def query(self,target:int,context:int)->int:
        train,_=causal.split_contexts(self.seed,self.index,target)
        if target not in range(causal.N_ROOTS,causal.N_NODES) or context not in train:
            raise ValueError('V37_FORBIDDEN_TRAINING_CONTEXT')
        self.teacher_queries+=1
        self.all_query_contexts.append((target,context))
        if self.arm=='oracle':
            self.oracle_labels_seen+=1
            return self._world.query(target,context)
        roots=context & ((1<<causal.N_ROOTS)-1)
        forced={j:(context>>j)&1 for j in range(causal.N_ROOTS,target)}
        real_state=self._world.do(roots,forced)
        true_output=real_state[target]
        bits=torch.tensor([real_state],dtype=torch.float32)
        probabilities=[]
        with torch.no_grad():
            for frame in range(1+CONFIRM_EXTRA_FRAMES):
                if frame>0 and not (self.arm=='neural_triplicate' or
                                    (self.arm=='neural_verify' and max(probabilities)<CONFIRM_THRESHOLD and min(probabilities)>1-CONFIRM_THRESHOLD)):
                    break
                nonce=100000+self.index*10000+target*1000+context*7+frame
                self.sensor_frames+=1
                obs=self.codec.sense(bits,nonce=nonce)
                if self.arm=='sensor_shift_guard':
                    novelty=float(torch.cdist(obs,self.decoder.source_sensor_bank).min())
                    self.ood_sensor_events+=novelty>float(self.decoder.source_novelty_threshold)
                probabilities.append(float(self.decoder(obs).sigmoid()[0,target]))
                if frame==0 and self.arm in ('neural_verify','neural_uncertainty_guard') and 1-CONFIRM_THRESHOLD < probabilities[0] < CONFIRM_THRESHOLD:
                    self.uncertain_events+=1
            predicted=int(sum(probabilities)/len(probabilities)>=.5)
        self.prediction_errors+=predicted!=true_output  # scoring only; not given to learner
        return predicted


def generate_worlds(seed:int)->tuple[causal.World,...]:
    """Independent *development* worlds, not V36 replay or protected seeds."""
    _validate_seed(seed)
    rng=random.Random(f'V37_SCM_NEW|{seed}')
    repertoire=tuple(rng.sample(causal.TRUE_BINARY_MASKS,3))
    worlds=[]
    for k in range(causal.N_WORLDS):
        eqs=[];families=[]
        for node in range(causal.N_ROOTS,causal.N_NODES):
            parents=tuple(sorted(rng.sample(range(node),2)))
            rule=rng.choice(repertoire)
            eqs.append(causal.Equation(parents,rule));families.append(rule)
        worlds.append(causal.World(seed,k,tuple(eqs),tuple(families)))
    return tuple(worlds)


def infer_node_blind(observer:NeuralOracle,node:int,inventory:Counter[int],policy:str='reuse_active'):
    """Identical V36 information-gain learner, WITHOUT access to true equations.

    Only current-world intervention responses influence the candidate posterior
    or stopping. Existing V36 deliberately combined fitting and scorekeeping;
    V37 separates those responsibilities to avoid evaluation-answer leakage.
    """
    if policy!='reuse_active' or node not in range(causal.N_ROOTS,causal.N_NODES):
        raise ValueError('V37_INVALID_BLIND_POLICY_OR_NODE')
    train,_=causal.split_contexts(observer.seed,observer.index,node)
    candidates=causal.enumeration(node)
    weights=causal.weights_for(candidates,inventory,policy)
    used=set()
    random_order=tuple(train)
    choice=None;confidence=0.0;verdict='budget_exhausted'
    for _ in range(min(causal.MAX_QUERIES_PER_NODE,len(train))):
        x=causal.pick_query(train,candidates,weights,used,policy,random_order)
        answer=observer.query(node,x)
        used.add(x)
        keep=[j for j,eq in enumerate(candidates) if eq.predict(x)==answer]
        candidates=tuple(candidates[j] for j in keep)
        weights=[weights[j] for j in keep]
        if not candidates:
            choice=None;confidence=0.0;verdict='out_of_family';break
        winner=max(range(len(candidates)),key=lambda j:(weights[j],-len(candidates[j].parents),-j))
        choice=candidates[winner];confidence=weights[winner]/sum(weights)
        if len(candidates)==1:
            verdict='unique_within_assumed_grammar';break
        if len(used)>=causal.MIN_CONFIDENT_QUERIES and confidence>=causal.POSTERIOR_THRESHOLD:
            verdict='posterior_stop';break
    return {'selected':choice,'confidence':confidence,'verdict':verdict,
            'teacher_query_count':len(used), 'candidate_count_remaining':len(candidates)}


def decoder_fingerprint(model:Decoder)->str:
    h=sha256()
    for key,value in sorted(model.state_dict().items()):
        h.update(key.encode('utf8'))
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_arm(seed:int,arm:str)->dict[str,Any]:
    _validate_seed(seed)
    if arm not in ARMS:raise ValueError('V37_BAD_ARM')
    codec=ObservationCodec(seed)
    decoder,meta=calibrate(seed,codec,arm)
    inventory:Counter[int]=Counter()
    worlds=generate_worlds(seed)
    initial_fingerprint=decoder_fingerprint(decoder)
    learned_worlds=[]
    prior_world_hashes=[]
    stages=[]
    for world in worlds:
        sensing_codec=(ObservationCodec(seed,domain=1) if world.index>=2 and arm in ('sensor_shift','sensor_shift_guard') else codec)
        oracle=NeuralOracle(world,sensing_codec,decoder,arm)
        learned=[];records=[]
        for node in range(causal.N_ROOTS,causal.N_NODES):
            result=infer_node_blind(oracle,node,inventory,'reuse_active')
            # This is the first point in the benchmark that reads the actual
            # causal equation, strictly for reporting after inference returns.
            model=result['selected']
            true_equation=world.equations[node-causal.N_ROOTS]
            result['exact_equation']=(model is not None and
                       model.signature(node)==true_equation.signature(node))
            records.append(result)
            learned.append(model)
        # If the sensor is too inaccurate, inference may reject every
        # in-family hypothesis. Record abstention, do NOT replace with truth.
        distribution_alert=(arm=='sensor_shift_guard' and oracle.ood_sensor_events>=2
                            and oracle.ood_sensor_events/max(1,oracle.sensor_frames)>.2)
        uncertainty_alert=(arm=='neural_uncertainty_guard' and oracle.uncertain_events>0)
        abstained=distribution_alert or uncertainty_alert or any(eq is None for eq in learned)
        if distribution_alert or uncertainty_alert:learned=[None]*len(learned)
        eqs=tuple(learned)
        if abstained:
            correct=0
        else:
            correct,_=causal.intervention_accuracy(world,eqs)
        candidate_exact_nodes=sum(x['exact_equation'] for x in records)
        accepted_exact_nodes=0 if distribution_alert else candidate_exact_nodes
        previous_stored_models_unchanged=all(
            sha256(repr(old_eqs).encode()).hexdigest()==saved_hash
            for (_,old_eqs),saved_hash in zip(learned_worlds,prior_world_hashes))
        prior_scores=[]
        for old_world,old_eqs in learned_worlds:
            prior_scores.append(None if any(eq is None for eq in old_eqs)
                                else causal.intervention_accuracy(old_world,old_eqs)[0])
        learned_worlds.append((world,eqs))
        prior_world_hashes.append(sha256(repr(eqs).encode()).hexdigest())
        current_score=None if abstained else causal.intervention_accuracy(world,eqs)[0]
        retention_matrix=prior_scores+[current_score]
        if not abstained:
            for eq in eqs:
                if len(eq.parents)==2:inventory[eq.truth_mask]+=1
        stages.append({'world':world.index,'teacher_queries':oracle.teacher_queries,
                       'sensor_frames':oracle.sensor_frames,'sensor_bit_errors':oracle.prediction_errors,
                       'uncertain_sensor_events':oracle.uncertain_events,
                       'ood_sensor_events':oracle.ood_sensor_events,
                       'ood_abstention':distribution_alert,
                       'uncertainty_abstention':uncertainty_alert,
                       'world_abstained':abstained,
                       'global_heldout_seen_during_training':0,
                       'exact_nodes':accepted_exact_nodes,
                       'candidate_exact_nodes':candidate_exact_nodes,
                       'node_abstentions':sum(x is None for x in learned),
                       'intervention_correct':correct,'intervention_total':64,
                       'past_world_readonly_scores':prior_scores,
                       'retention_matrix':retention_matrix,
                       'old_world_models_unchanged':previous_stored_models_unchanged,
                       'old_world_teacher_rehearsal':0})
    return {'seed':seed,'arm':arm,'calibration':meta,'stages':stages,
            'teacher_queries':sum(s['teacher_queries'] for s in stages),
            'sensor_frames':sum(s['sensor_frames'] for s in stages),
            'sensor_errors':sum(s['sensor_bit_errors'] for s in stages),
            'exact_nodes':sum(s['exact_nodes'] for s in stages),
            'abstentions':sum(s['node_abstentions'] for s in stages),
            'ood_abstained_worlds':sum(s['ood_abstention'] for s in stages),
            'uncertainty_abstained_worlds':sum(s['uncertainty_abstention'] for s in stages),
            'accepted_worlds':sum(not s['world_abstained'] for s in stages),
            'intervention_correct':sum(s['intervention_correct'] for s in stages),
            'intervention_total':5*64,
            'training_episodes_plus_queries':meta['calibration_episodes']+sum(s['teacher_queries'] for s in stages),
            'total_optimizer_steps':meta['calibration_optimizer_steps'],
            'old_world_teacher_rehearsal':0,
            'sensor_decoder_unchanged':decoder_fingerprint(decoder)==initial_fingerprint,
            'stored_causal_models_unchanged':all(s['old_world_models_unchanged'] for s in stages),
            'source_generator_is_prior_development_world':False}


def chain_integrity_gate(record:dict)->dict[str,bool]:
    """V37 sub-gates; passing them is not the original Mentra breakthrough.

    Detect manipulated read-only retention matrices and require exactly five
    stages. Cost strictly decreases only if *every* later world's teacher
    intervention count is lower. All inherited neural calibration costs are
    still recorded separately; causal hypotheses/structure are supervised.
    """
    stages=record.get('stages',())
    if len(stages)!=causal.N_WORLDS or any(len(s.get('retention_matrix',()))!=i+1
                                           for i,s in enumerate(stages)):
        raise ValueError('V37_INCOMPLETE_RETENTION_MATRIX')
    retained=all(s['old_world_models_unchanged'] for s in stages)
    for i in range(causal.N_WORLDS):
        initial=stages[i]['retention_matrix'][i]
        if any(stages[j]['retention_matrix'][i]!=initial for j in range(i,causal.N_WORLDS)):
            retained=False
    mastered=all(s['exact_nodes']==causal.N_NODES-causal.N_ROOTS
                 and s['intervention_correct']==64 for s in stages)
    q=[s['teacher_queries'] for s in stages]
    cheaper=all(a>b for a,b in zip(q,q[1:]))
    rehearsed=all(s['old_world_teacher_rehearsal']==0 for s in stages)
    return {'symbolic_retention':retained,'full_world_mastery':mastered,
            'strictly_declining_teacher_queries':cheaper,
            'no_old_world_teacher_rehearsal':rehearsed,
            'joint_bounded_subgate':retained and mastered and cheaper and rehearsed}


def run_development(seeds=DEV_SEEDS,arms=ARMS):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS for s in seeds):
        raise ValueError('V37_PROTECTED_OR_DUPLICATE_SEEDS')
    if not arms or any(a not in ARMS for a in arms):raise ValueError('V37_BAD_ARMS')
    start=time.process_time()
    records=[]
    for seed in seeds:
        for arm in arms:records.append(run_arm(seed,arm))
    summary={arm:{'world_predictions_correct':sum(r['intervention_correct'] for r in records if r['arm']==arm),
                  'world_predictions_total':sum(r['intervention_total'] for r in records if r['arm']==arm),
                  'exact_causal_nodes':sum(r['exact_nodes'] for r in records if r['arm']==arm),
                  'teacher_queries':sum(r['teacher_queries'] for r in records if r['arm']==arm),
                  'sensor_frames':sum(r['sensor_frames'] for r in records if r['arm']==arm),
                  'sensor_bit_errors':sum(r['sensor_errors'] for r in records if r['arm']==arm),
                  'abstentions':sum(r['abstentions'] for r in records if r['arm']==arm),
                  'ood_abstained_worlds':sum(r['ood_abstained_worlds'] for r in records if r['arm']==arm),
                  'uncertainty_abstained_worlds':sum(r['uncertainty_abstained_worlds'] for r in records if r['arm']==arm),
                  'accepted_worlds':sum(r['accepted_worlds'] for r in records if r['arm']==arm),
                  'calibration_episodes':sum(r['calibration']['calibration_episodes'] for r in records if r['arm']==arm),
                  'calibration_steps':sum(r['total_optimizer_steps'] for r in records if r['arm']==arm),
                  'sensor_decoder_unchanged':all(r['sensor_decoder_unchanged'] for r in records if r['arm']==arm),
                  'stored_causal_models_unchanged':all(r['stored_causal_models_unchanged'] for r in records if r['arm']==arm),
                  'source_heldout_decoded_bits':sum(r['calibration']['heldout_sensor_bits_correct'] for r in records if r['arm']==arm),
                  'source_heldout_decoded_total':sum(r['calibration']['heldout_sensor_bits_total'] for r in records if r['arm']==arm)} for arm in arms}
    return {'phase':'development_only','seeds':list(seeds),'arms':list(arms),
            'n_true_causal_nodes_per_seed':20,'strict_mastery':False,
            'matched_sensor_decoder_supervision_for_neural_and_shuffled':True,
            'notes':['Worlds are new V37 development seeds; not prospectively untouched confirmation',
                     'Sensor decoder trained with 48 fully labeled 7-bit source state snapshots, all source cost counted',
                     'World learning receives no direct target binary labels in neural arms, only inferred noisy sensor bits',
                     'Intervention target and ancestor clamping are provided; observer is not autonomously choosing what to manipulate',
                     'No past-world labeled teacher examples replayed, symbolic inferred equations are retained',
                     'Native MentraLM is not updated; PyTorch decoder plus symbolic V36 inducer is a separate prototype',
                     'Sensor-shift controls replace the observation map after world2; guard uses source-only unlabeled calibration validation'],
            'elapsed_process_cpu_seconds':time.process_time()-start,'records':records,'summary':summary}

if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seeds',nargs='*',type=int,default=list(DEV_SEEDS));args=p.parse_args()
    result=run_development(tuple(args.seeds))
    Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result['summary'],sort_keys=True),flush=True)
