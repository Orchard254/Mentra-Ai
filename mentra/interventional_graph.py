"""V40b: intervention-conditioned graph coloring yields compact factors.

A factor state is inferred from before/after *action-labelled* transitions;
no teacher factor-bit labels are provided. The algorithm assumes discrete state
changes, stable action IDs, token-local interventions and binary bipartite
transitions. This is a symbolic front-end, not an autonomous native neural
representation. Its downstream polynomial readout is trained with PyTorch.
"""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import json, math, platform, random, time
import torch
from torch import nn
from torch.nn import functional as F
from .factor_transfer import (DEV_SEEDS,FRESH_SEEDS, TASKS, examples_map,
                              pair_pool, tensors, change, SOURCE_STEPS,
                              RoutedMentra, learn, correct, digest)

TASK_STEPS=160
LABEL_BUDGET=64
BATCH=32
EVAL_EVERY=20
THRESHOLD=.95
ARM_NAMES=('graph_active16','graph_random16','graph_degree3_active16','raw_mlp_active16','raw_mlp_random64','oracle_active16')

class Unidentifiable(Exception):pass

@dataclass(frozen=True)
class IdentifiedFactors:
    positions:tuple[int,...]
    maps:tuple[dict[int,int],...]
    support:tuple[int,...]
    def encode(self, tokens):
        if len(tokens)!=8:raise ValueError('BAD_SENTENCE_LENGTH')
        out=[]
        for p,m in zip(self.positions,self.maps):
            if tokens[p] not in m:
                raise Unidentifiable('UNSEEN_FACTOR_TOKEN')
            out.append(m[tokens[p]])
        return tuple(out)
    def snapshot(self):
        return {'positions':list(self.positions),
                'maps':[{str(k):v for k,v in sorted(m.items())} for m in self.maps],
                'support':list(self.support),'raw_example_rows_retained':0}


def identify_factors(pairs):
    """Infer four action-specific token positions and bipartite value graphs.

    No target-rule answers or native AGENT labels are inspected. For each action
    choose a position changed by that action but not other action IDs; among
    equally exclusive candidates prefer fewest distinct observed token states.
    """
    if not pairs:raise Unidentifiable('NO_INTERVENTION_PAIRS')
    if any(len(p)!=4 for p in pairs):raise ValueError('PAIR_FORMAT')
    by_action=defaultdict(list)
    for before,after,after2,action in pairs:
        if not all(len(v)==8 for v in (before,after,after2)) or action not in range(4):
            raise ValueError('INVALID_INTERVENTION_RECORD')
        by_action[action].append((before,after,after2))
    if set(by_action)!=set(range(4)) or min(map(len,by_action.values()))<4:
        raise Unidentifiable('INSUFFICIENT_ACTION_COVERAGE')
    positions=[];maps=[];support=[]
    for action in range(4):
        scores=[]
        for pos in range(1,7):
            positives=sum(before[pos]!=after[pos] for before,after,_ in by_action[action])
            negatives=sum(before[pos]!=after[pos] for other in range(4) if other!=action
                          for before,after,_ in by_action[other])
            distinct={v[pos] for before,after,_ in by_action[action] for v in (before,after)}
            if positives==len(by_action[action]) and negatives==0:
                scores.append((len(distinct),pos))
        if not scores:raise Unidentifiable(f'NO_EXCLUSIVE_POSITION_FOR_ACTION_{action}')
        _,pos=min(scores)
        positions.append(pos);support.append(len(by_action[action]))
        edges=defaultdict(set)
        for before,after,after2 in by_action[action]:
            u,v=before[pos],after[pos]
            if u==v:raise Unidentifiable('NO_OBSERVED_STATE_CHANGE')
            edges[u].add(v);edges[v].add(u)
        if len(edges)<2:raise Unidentifiable('NO_BINARY_STATES')
        # Require connected bipartite action graph; parity coloring recovers
        # states up to arbitrary 0/1 sign, not semantic source identity.
        color={min(edges):0};q=deque([min(edges)])
        while q:
            u=q.popleft()
            for v in sorted(edges[u]):
                c=1-color[u]
                if v in color:
                    if color[v]!=c:raise Unidentifiable('ODD_CYCLE')
                else: color[v]=c;q.append(v)
        if len(color)!=len(edges):raise Unidentifiable('DISCONNECTED_STATE_GRAPH')
        # Two action effects should restore a binary factor even if the raw
        # token differs (e.g. verb v -> v+1 -> v+2 on a four-cycle).
        for before,after,after2 in by_action[action]:
            if after2[pos] not in color or color[after2[pos]]!=color[before[pos]]:
                raise Unidentifiable('TWO_STEP_CONSISTENCY_FAILED')
        maps.append(color)
    if len(set(positions))!=4:raise Unidentifiable('SHARED_POSITION_AMBIGUITY')
    return IdentifiedFactors(tuple(positions),tuple(maps),tuple(support))


def polynomial_features(factor_bits,degree=4):
    """Generic all subsets up to degree; engineered interaction basis.

    Polynomial degree 4 is essential to represent four-way pointer parity;
    this is NOT an unassisted discovery of XOR or a learned feature grammar.
    """
    if degree not in (1,2,3,4):raise ValueError('INVALID_DEGREE')
    z=2*factor_bits.float()-1
    terms=[torch.ones_like(z[:,0])]
    for d in range(1,degree+1):
        for ix in combinations(range(4),d):
            term=z[:,ix[0]]
            for j in ix[1:]:term=term*z[:,j]
            terms.append(term)
    return torch.stack(terms,dim=1)


def encoded(identified,inputs,arm):
    if arm in ('graph_active16','graph_random16','graph_degree3_active16'):
        return torch.tensor([identified.encode(row) for row in inputs.tolist()],dtype=torch.float32)
    if arm=='oracle_active16':
        return torch.stack(((inputs[:,1]==3).float(),(inputs[:,3]%2).float(),
                            (inputs[:,5]==5).float(),(inputs[:,6]==7).float()),dim=1)
    if arm=='raw_scalar_poly4':
        return torch.stack((inputs[:,1].float()-2,(inputs[:,3].float()-24)/3,
                            inputs[:,5].float()-4,inputs[:,6].float()-6),dim=1)
    raise ValueError('INVALID_FACTOR_ARM')


class RawEmbeddingMLP(nn.Module):
    """No transitions: jointly trained token embedding and nonlinear classifier."""
    def __init__(self,seed,task):
        super().__init__();torch.manual_seed(seed*37+task+9000)
        self.embedding=nn.Embedding(32,8)
        self.net=nn.Sequential(nn.Linear(32,64),nn.Tanh(),nn.Linear(64,2))
    def forward(self,x):
        return self.net(self.embedding(x[:,(1,3,5,6)]).flatten(1))


def fit_readout(seed,task,train,val,heldout,arm,identified=None,steps=TASK_STEPS):
    if arm not in ARM_NAMES or not 1<=steps<=TASK_STEPS:raise ValueError('INVALID_FIT')
    if arm.startswith('raw_mlp_'):
        model=RawEmbeddingMLP(seed,task)
        tx,ty=train;vx,vy=val;hx,hy=heldout
        train_features=tx;val_features=vx;test_features=hx
        params=list(model.parameters());feature_type='raw_token_embeddings'
    else:
        degree=3 if arm=='graph_degree3_active16' else 4
        tx,ty=train;vx,vy=val;hx,hy=heldout
        train_features=polynomial_features(encoded(identified,tx,arm),degree)
        val_features=polynomial_features(encoded(identified,vx,arm),degree)
        test_features=polynomial_features(encoded(identified,hx,arm),degree)
        torch.manual_seed(seed*37+task+9000)
        model=nn.Linear(train_features.shape[1],2)
        params=list(model.parameters());feature_type=f'generic_polynomial_degree_{degree}'
    optim=torch.optim.AdamW(params,lr=.02,weight_decay=0)
    rng=torch.Generator().manual_seed(seed*1000+task)
    first=None;streak=0
    for step in range(1,steps+1):
        model.train();ix=torch.randint(len(ty),(BATCH,),generator=rng)
        logits=model(train_features[ix]);loss=F.cross_entropy(logits,(ty[ix]//2).long())
        optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        if step%EVAL_EVERY==0:
            with torch.no_grad():
                model.eval();good=int((model(val_features).argmax(-1)==vy//2).sum())
            streak=streak+1 if good>=math.ceil(THRESHOLD*len(vy)) else 0
            if streak>=2 and first is None:first=step
    with torch.no_grad():
        model.eval();test_right=int((model(test_features).argmax(-1)==hy//2).sum())
        val_right=int((model(val_features).argmax(-1)==vy//2).sum())
    return {'correct':test_right,'val_correct':val_right,'first_mastery':first,
            'trainable_params':sum(p.numel() for p in params),
            'degree':(3 if arm=='graph_degree3_active16' else 4 if not arm.startswith('raw_mlp_') else None),
            'feature_kind':feature_type,
            'optimizer_steps':steps,'supervised_presentations':steps*BATCH,
            'unique_current_labels':len(ty)},model


def run_seed(seed,steps=TASK_STEPS,paired_count=512):
    if seed not in DEV_SEEDS+FRESH_SEEDS or type(steps) is not int or not 1<=steps<=TASK_STEPS:
        raise ValueError('BAD_SEED_OR_STEPS')
    torch.set_num_threads(2)
    rows={part:examples_map(seed,part) for part in ('train','val','test')}
    task_data={task:{p:tensors(rows[p],task) for p in rows} for task in range(len(TASKS))}
    pairs=pair_pool(seed,paired_count)
    start=time.process_time();factor=identify_factors(pairs);identify_cpu=time.process_time()-start
    source=RoutedMentra(seed);source.add_route(seed,0)
    src_start=time.process_time()
    source_first,_=learn(source,0,task_data[0]['train'],task_data[0]['val'],seed,0,SOURCE_STEPS,True)
    source_cpu=time.process_time()-src_start
    source_right=correct(source,task_data[0]['test'],0)
    native_digest=digest(source.native.parameters());source_route_digest=digest(source.route_params(0))
    # The graph learner chooses one unlabeled input for each observed factor
    # state. No teacher labels influence selection or its deterministic shuffle.
    full_train_x=task_data[0]['train'][0]
    rng=random.Random(f'V40_INPUT_QUERY_POLICY|{seed}')
    shuffled=list(range(len(full_train_x)));rng.shuffle(shuffled)
    random16=sorted(shuffled[:16]);random64=sorted(shuffled[:64])
    chosen_states={}
    for i in shuffled:
        bits=factor.encode(full_train_x[i].tolist())
        if bits not in chosen_states:chosen_states[bits]=i
    if len(chosen_states)!=16:raise Unidentifiable('NOT_ALL_16_FACTOR_STATES_PRESENT')
    active16=sorted(chosen_states.values())
    assert len(active16)==16 and len(set(active16))==16
    def check_snapshot(model,arm,xx,yy):
        if arm.startswith('raw_mlp_'):feats=xx
        else:feats=polynomial_features(encoded(factor,xx,arm),3 if arm=='graph_degree3_active16' else 4)
        model.eval()
        with torch.no_grad():return int((model(feats).argmax(-1)==yy//2).sum())
    results={};saved={}
    for arm in ARM_NAMES:
        indices=(random64 if arm=='raw_mlp_random64' else random16 if arm=='graph_random16' else active16)
        records=[];models=[];acquired=[];hashes=[]
        for task in range(len(TASKS)):
            st=time.process_time()
            x_train,y_train=task_data[task]['train']
            queried=(x_train[indices],y_train[indices])
            r,model=fit_readout(seed,task,queried,task_data[task]['val'],task_data[task]['test'],
                                arm,identified=factor,steps=steps)
            models.append(model);acquired.append(r['correct'])
            for p in model.parameters():p.requires_grad_(False)
            stable=all(digest(m.parameters())==h for m,h in zip(models[:-1],hashes))
            if not stable:raise AssertionError('PREVIOUS_RULE_WEIGHTS_CHANGED')
            hashes.append(digest(model.parameters()))
            retained=[check_snapshot(m,arm,*task_data[j]['test']) for j,m in enumerate(models)]
            r.update({'task':TASKS[task],'cpu_seconds':time.process_time()-st,
                      'old_labeled_replay':0,'future_test_labels_in_gradients':0,
                      'previous_readout_hashes_unchanged':stable,
                      'retained_correct_by_task':retained})
            records.append(r)
        total_forgotten=sum(max(0,x-y) for x,y in zip(acquired,records[-1]['retained_correct_by_task']))
        results[arm]={'stages':records,'scores':[x['correct'] for x in records],
                      'masteries':[x['first_mastery'] for x in records],
                      'new_correct':sum(x['correct'] for x in records[1:]),
                      'total_steps':6*steps,'supervised_presentations':6*steps*BATCH,
                      'distinct_current_labels_per_task':len(indices),
                      'forgotten_old_correct':total_forgotten,
                      'old_native_source_stable':native_digest==digest(source.native.parameters()),
                      'old_source_route_stable':source_route_digest==digest(source.route_params(0)),
                      'source_cost_not_used_in_readouts':True}
        saved[arm]=models
    # Pre-declared open-world negatives: token no longer in the learned graph,
    # and silent polarity rewiring that produces *valid* but wrong token values.
    unseen=list(task_data[5]['test'][0][0].tolist());unseen[3]=31
    unknown_refused=False
    try:factor.encode(unseen)
    except Unidentifiable:unknown_refused=True
    if not unknown_refused:raise AssertionError('UNSEEN_TOKEN_NOT_REFUSED')
    drift={}
    for task in (2,4,5):
        x,y=task_data[task]['test'];rewired=x.clone()
        rewired[:,5]=torch.where(x[:,5]==4,5,4)
        drift[TASKS[task]]=check_snapshot(saved['graph_active16'][task], 'graph_active16',rewired,y)
    return {'seed':seed,'source_correct':source_right,'source_first_mastery':source_first,
            'source_steps':SOURCE_STEPS,'source_cpu_seconds':source_cpu,
            'identified_factor':factor.snapshot(),'unique_intervention_pairs':len(pairs),
            'active_query_count':len(active16),'random_query_count':len(random16),
            'active_state_coverage':len(chosen_states),
            'intervention_readings':len(pairs)*3,'identification_cpu_seconds':identify_cpu,
            'no_factor_bit_labels_used_to_identify':True,'source_native_used_by_factor_classifier':False,
            'ood_unseen_token_refused':unknown_refused,'silent_polarity_rewire_correct':drift,
            'arms':results}


def study(seeds,steps=TASK_STEPS):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):raise ValueError('INVALID_STUDY')
    records=[run_seed(seed,steps) for seed in seeds]
    summary={arm:{'per_task_correct':[sum(r['arms'][arm]['scores'][i] for r in records) for i in range(6)],
                  'new_correct':sum(r['arms'][arm]['new_correct'] for r in records),
                  'full_chain_mastered':sum(all(x>=math.ceil(.95*128) for x in r['arms'][arm]['scores']) for r in records),
                  'forgotten_old_correct':sum(r['arms'][arm]['forgotten_old_correct'] for r in records),
                  'stage_stable_mastery':[sum(r['arms'][arm]['masteries'][i] is not None for r in records) for i in range(6)]}
             for arm in ARM_NAMES}
    return {'study':'MENTRA_V40_INTERVENTION_FACTOR_GRAPH_AND_GENERIC_COMPOSITION',
            'seeds':list(seeds),'summary':summary,'records':records,
            'env':{'python':platform.python_version(),'torch':torch.__version__},
            'claims_limited_to':['Action-labelled synthetic state transitions','Binary graph coloring and researcher-supplied degree-4 polynomial basis',
                'Neural task readouts, not shared transformer plasticity','No novel language, no unsupervised feature discovery',
                'Five fresh seeds after prereg lock are public not sealed','Source native model retention only because not updated']}


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('dev','fresh'),required=True)
    p.add_argument('--steps',type=int,default=TASK_STEPS);p.add_argument('--output',required=True)
    args=p.parse_args()
    result=study(DEV_SEEDS if args.phase=='dev' else FRESH_SEEDS,args.steps)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'seeds':result['seeds'],'summary':result['summary']},sort_keys=True),flush=True)
if __name__=='__main__':main()
