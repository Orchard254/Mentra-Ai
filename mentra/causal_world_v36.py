"""V36: bounded causal-mechanism induction and sequential template reuse.

Exploratory, symbolic and surgically supervised, NOT the original Mentra
neural continual-learning breakthrough. The tutor permits intervention on
ALL predecessor variables while observing a single target equation. DAG order,
max two direct causes/node, binary variables and exact feedback are supplied.
Learner is NOT handed rule names/Boolean operators or source wiring.

Five independent generated worlds are learned sequentially without rehearing
past-world teacher outcomes; only compact inferred templates are retained.
All reported statistics must include *all* teacher queries, not just SGD steps.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from hashlib import sha256
from itertools import combinations
import math
import random
import time
from typing import Optional

N_ROOTS=3
N_NODES=7
N_WORLDS=5
DEV_SEEDS=(55601,55602,55603,55604,55605,55606,55607,55608,55609,55610)
SEALED_SEEDS=(55701,55702,55703,55704,55705)
TRUE_BINARY_MASKS=(1,6,7,8,9,14) # generator-only six distinct binary rules
POLICIES=('fresh_active','reuse_active','reuse_fixed','fresh_random','wrong_prior_active','reuse_falsify','fresh_falsify')
MAX_QUERIES_PER_NODE=24
MIN_CONFIDENT_QUERIES=5
POSTERIOR_THRESHOLD=.985
PRIOR_STRENGTH=14


@dataclass(frozen=True)
class Equation:
    parents:tuple[int,...]
    truth_mask:int

    def predict(self,context:int)->int:
        idx=sum(((context>>p)&1)<<j for j,p in enumerate(self.parents))
        return (self.truth_mask>>idx)&1

    def signature(self,n_inputs:int)->int:
        return sum(self.predict(x)<<x for x in range(1<<n_inputs))


def has_essential_parents(eq:Equation)->bool:
    for i in range(len(eq.parents)):
        if all(((eq.truth_mask>>j)&1)==((eq.truth_mask>>(j^(1<<i)))&1)
               for j in range(1<<len(eq.parents))):
            return False
    return True


def enumeration(n_inputs:int)->tuple[Equation,...]:
    """Generic truth-table grammar: no XOR/AND/OR names or target mappings."""
    if type(n_inputs) is not int or not 1<=n_inputs<=6:
        raise ValueError('UNSUPPORTED_WORLD_WIDTH')
    all_eq=[];seen=set()
    for nparents in range(3):
        for parents in combinations(range(n_inputs),nparents):
            for mask in range(1<<(1<<nparents)):
                eq=Equation(parents,mask)
                if not has_essential_parents(eq):continue
                sig=eq.signature(n_inputs)
                if sig not in seen:
                    all_eq.append(eq);seen.add(sig)
    return tuple(all_eq)


@dataclass(frozen=True)
class World:
    seed:int
    index:int
    equations:tuple[Equation,...]  # only targets 3..6
    generator_op_family:tuple[int,...] # used for scoring only, never passed to learner

    def __post_init__(self):
        if len(self.equations)!=N_NODES-N_ROOTS:raise ValueError('BAD_WORLD')
        for node,eq in enumerate(self.equations,N_ROOTS):
            if not eq.parents or max(eq.parents)>=node:raise ValueError('NOT_A_DAG')

    def query(self,target:int,context:int)->int:
        """Strong oracle: clamp all target predecessors, observe target only."""
        if target not in range(N_ROOTS,N_NODES) or type(context) is not int or not 0<=context<(1<<target):
            raise ValueError('ILLEGAL_INTERVENTION')
        return self.equations[target-N_ROOTS].predict(context)

    def do(self,roots:int,forced:dict[int,int]|None=None)->tuple[int,...]:
        """Execute structural equations; intervention overwrites selected node."""
        forced={} if forced is None else forced
        if any(type(k) is not int or not 0<=k<N_NODES or v not in (0,1) for k,v in forced.items()):
            raise ValueError('INVALID_DO_INTERVENTION')
        state=[(roots>>j)&1 for j in range(N_ROOTS)]+[0]*(N_NODES-N_ROOTS)
        for k,value in forced.items():
            if k<N_ROOTS:state[k]=value
        for k in range(N_ROOTS,N_NODES):
            if k in forced:state[k]=forced[k]
            else:
                context=sum(state[j]<<j for j in range(k))
                state[k]=self.equations[k-N_ROOTS].predict(context)
        return tuple(state)


def generate_worlds(seed:int)->tuple[World,...]:
    if seed not in DEV_SEEDS:raise ValueError('PROTECTED_OR_UNKNOWN_SEED')
    rng=random.Random(f'V36_SCMS|{seed}')
    # A latent within-seed repertoire is shared across worlds but unknown to
    # the learner. It is predeclared to test transfer, not chosen after scoring.
    repertoire=tuple(rng.sample(TRUE_BINARY_MASKS,3))
    worlds=[]
    for k in range(N_WORLDS):
        equations=[];families=[]
        for target in range(N_ROOTS,N_NODES):
            parents=tuple(sorted(rng.sample(range(target),2)))
            mask=rng.choice(repertoire)
            equations.append(Equation(parents,mask));families.append(mask)
        worlds.append(World(seed,k,tuple(equations),tuple(families)))
    return tuple(worlds)


def split_contexts(seed:int,world:int,node:int):
    contexts=list(range(1<<node))
    rng=random.Random(f'V36_GLOBAL_CONTEXTS|{seed}|{world}|{node}')
    rng.shuffle(contexts)
    heldout_count=max(2,len(contexts)//4)
    return tuple(contexts[heldout_count:]),tuple(contexts[:heldout_count])


def weights_for(candidates:tuple[Equation,...],inventory:Counter[int],policy:str):
    if policy.startswith('fresh'):return [1.0]*len(candidates)
    if policy=='wrong_prior_active':
        # Systematically shift learned truth-table priors, not current labels.
        return [1.0+PRIOR_STRENGTH*inventory[(e.truth_mask+1)%16] if len(e.parents)==2 else 1.0 for e in candidates]
    return [1.0+PRIOR_STRENGTH*inventory[e.truth_mask] if len(e.parents)==2 else 1.0 for e in candidates]


def pick_query(pool:tuple[int,...],candidates:tuple[Equation,...],weights:list[float],used:set[int],policy:str,random_order:tuple[int,...]):
    left=[x for x in pool if x not in used]
    if not left:raise ValueError('NO_QUERY_REMAINING')
    if policy in ('reuse_fixed',):return min(left)
    if policy=='fresh_random':return next(x for x in random_order if x in left)
    total=sum(weights)
    # Mutual information: deterministic answer implies H(Y) for any query.
    # Prior posterior favors already-discovered mechanisms in reuse arms.
    # Tie break by diversity of bit patterns and then numerical index.
    def utility(x):
        p=sum(w for e,w in zip(candidates,weights) if e.predict(x)==1)/total
        entropy=-(p*math.log2(p)+(1-p)*math.log2(1-p)) if 0<p<1 else 0.0
        return (entropy,x.bit_count(),-x)
    return max(left,key=utility)


def infer_node(world:World,node:int,inventory:Counter[int],policy:str):
    if policy not in POLICIES:raise ValueError('UNKNOWN_POLICY')
    train,heldout=split_contexts(world.seed,world.index,node)
    rng=random.Random(f'V36_RANDOM|{world.seed}|{world.index}|{node}')
    random_order=list(train);rng.shuffle(random_order)
    candidates=enumeration(node)
    weights=weights_for(candidates,inventory,policy)
    teacher_calls=[];used=set();start=time.process_time()
    evaluation_candidates=len(candidates)*len(train)
    verdict='budget_exhausted';selected=None;confidence=0.0
    for i in range(min(MAX_QUERIES_PER_NODE,len(train))):
        choice=pick_query(train,candidates,weights,used,policy,tuple(random_order))
        response=world.query(node,choice)
        teacher_calls.append((choice,response));used.add(choice)
        keep=[j for j,eq in enumerate(candidates) if eq.predict(choice)==response]
        candidates=tuple(candidates[j] for j in keep)
        weights=[weights[j] for j in keep]
        if not candidates:
            # Fail closed: the former selected hypothesis is now disproved.
            # Never return it with an out_of_family verdict.
            selected=None;confidence=0.0;verdict='out_of_family';break
        winner=max(range(len(candidates)),key=lambda j:(weights[j],-len(candidates[j].parents),-j))
        selected=candidates[winner]
        confidence=weights[winner]/sum(weights)
        if len(candidates)==1:
            verdict='unique_within_assumed_grammar';break
        if len(teacher_calls)>=MIN_CONFIDENT_QUERIES and confidence>=POSTERIOR_THRESHOLD:
            verdict='posterior_stop';break
    if selected is None and candidates:
        winner=max(range(len(candidates)),key=lambda j:(weights[j],-len(candidates[j].parents),-j))
        selected=candidates[winner]
        confidence=weights[winner]/sum(weights)
    # Exploratory falsification: challenge a selected model with an intervention
    # that flips each variable it declares irrelevant, without changing the
    # other input bits. A single pair per variable is NOT a completeness proof.
    # This phase is only current-world feedback and must be charged as queries.
    tested_nonparents=0
    if selected is not None and policy.endswith('falsify'):
        observed=dict(teacher_calls)
        for extra in range(node):
            if extra in selected.parents:continue
            possible=[(x,x^(1<<extra)) for x in train if (x^(1<<extra)) in train and x<(x^(1<<extra))]
            if not possible:continue
            possible.sort(key=lambda pair:(-(int(pair[0] in observed)+int(pair[1] in observed)),pair[0]))
            x,y=possible[0]
            for context in (x,y):
                if context not in observed:
                    response=world.query(node,context)
                    teacher_calls.append((context,response));observed[context]=response
            tested_nonparents+=1
            # Recompute the entire consistent generic truth-table hypothesis
            # set; do NOT merely accept the previous high-confidence guess.
            plausible=tuple(eq for eq in enumeration(node)
                            if all(eq.predict(ctx)==val for ctx,val in observed.items()))
            if not plausible:
                verdict='out_of_family';selected=None;confidence=0.0
                break
            if selected not in plausible:
                scores=weights_for(plausible,inventory,policy)
                top=max(range(len(plausible)),key=lambda j:scores[j])
                selected=plausible[top]
                confidence=scores[top]/sum(scores)
                verdict='revised_after_counterexample'
                # Remaining nonparent probes would be relative to a changed
                # hypothesis, so stop and mark it as provisional.
                break
        if selected is not None and tested_nonparents<node-len(selected.parents):
            verdict='invariance_untested'
    correct_heldout=(sum(selected.predict(x)==world.equations[node-N_ROOTS].predict(x) for x in heldout)
                     if selected is not None else 0)
    return {'node':node,'selected':selected,'verdict':verdict,'confidence':confidence,
            'teacher_query_count':len(teacher_calls),'teacher_transcript_sha256':sha256(repr(teacher_calls).encode()).hexdigest(),
            'heldout_correct':correct_heldout,'heldout_total':len(heldout),
            'exact_equation':selected is not None and selected.signature(node)==world.equations[node-N_ROOTS].signature(node),
            'direct_causes_exact':selected is not None and selected.parents==world.equations[node-N_ROOTS].parents,
            'candidate_prediction_work':evaluation_candidates,'invariance_variables_tested':tested_nonparents,
            'retained_training_rows':0,'cpu_seconds':time.process_time()-start}


def learned_do(equations:tuple[Equation,...],roots:int,forced:dict[int,int]):
    state=[(roots>>j)&1 for j in range(N_ROOTS)]+[0]*(N_NODES-N_ROOTS)
    for k,val in forced.items():
        if k<N_ROOTS:state[k]=val
    for k in range(N_ROOTS,N_NODES):
        state[k]=forced[k] if k in forced else equations[k-N_ROOTS].predict(sum(state[j]<<j for j in range(k)))
    return tuple(state)


def intervention_accuracy(world:World,equations:tuple[Equation,...],*,count=64):
    # The interventions below are independently specified and never passed to
    # the node-learning oracle. Novel *compositions*, not disjoint local bits.
    rng=random.Random(f'V36_COMPOSITION_EVAL|{world.seed}|{world.index}')
    right=0
    for _ in range(count):
        roots=rng.randrange(1<<N_ROOTS)
        n_force=rng.randrange(3)
        targets=rng.sample(range(N_NODES),n_force)
        intervention={node:rng.randrange(2) for node in targets}
        right+=int(learned_do(equations,roots,intervention)==world.do(roots,intervention))
    return right,count


def run_chain(seed:int,policy:str):
    if seed not in DEV_SEEDS or policy not in POLICIES:raise ValueError('BAD_DEV_RUN')
    inventory:Counter[int]=Counter()
    old_models=[];old_fingerprints=[];stages=[]
    worlds=generate_worlds(seed)
    for world in worlds:
        learned=[];node_records=[]
        for node in range(N_ROOTS,N_NODES):
            result=infer_node(world,node,inventory,policy)
            node_records.append({k:v for k,v in result.items() if k!='selected'})
            learned.append(result['selected'])
        if any(eq is None for eq in learned):
            raise AssertionError('IN_SCOPE_WORLD_ABSTAINED')
        eqs=tuple(learned)
        old_hashes_unchanged=all(sha256(repr(obj).encode()).hexdigest()==digest for obj,digest in zip(old_models,old_fingerprints))
        correct,total=intervention_accuracy(world,eqs)
        old_models.append(eqs);old_fingerprints.append(sha256(repr(eqs).encode()).hexdigest())
        # Read-only retention matrix after every newly learned world. No prior
        # world teacher-training records enter new parameter or model updates.
        retention_matrix=[{'world':j,'correct':intervention_accuracy(worlds[j],stored)[0],
                           'possible':64} for j,stored in enumerate(old_models)]
        # Only compact *inferred* truth-table mechanisms are recycled; no old
        # teacher query/response rows or training coordinates are persisted.
        if policy in ('reuse_active','reuse_fixed','wrong_prior_active','reuse_falsify'):
            for e in eqs:
                if len(e.parents)==2:inventory[e.truth_mask]+=1
        stages.append({'world':world.index,'queries':sum(r['teacher_query_count'] for r in node_records),
                       'node_records':node_records,'query_cpu_seconds':sum(r['cpu_seconds'] for r in node_records),
                       'unseen_local_correct':sum(r['heldout_correct'] for r in node_records),
                       'unseen_local_possible':sum(r['heldout_total'] for r in node_records),
                       'intervention_composition_correct':correct,'intervention_composition_total':total,
                       'exact_node_mechanisms':sum(r['exact_equation'] for r in node_records),
                       'direct_causes_correct':sum(r['direct_causes_exact'] for r in node_records),
                       'old_world_models_unchanged':old_hashes_unchanged,
                       'prior_templates_stored':len(inventory),'retention_matrix':retention_matrix,
                       'old_teacher_examples_rehearsed':0})
    return {'seed':seed,'policy':policy,'stages':stages,'total_teacher_queries':sum(s['queries'] for s in stages),
            'total_inference_cpu_seconds':sum(s['query_cpu_seconds'] for s in stages),
            'unseen_local_correct':sum(s['unseen_local_correct'] for s in stages),
            'unseen_local_possible':sum(s['unseen_local_possible'] for s in stages),
            'intervention_correct':sum(s['intervention_composition_correct'] for s in stages),
            'intervention_total':N_WORLDS*64,'exact_nodes':sum(s['exact_node_mechanisms'] for s in stages),
            'direct_causes':sum(s['direct_causes_correct'] for s in stages),
            'no_old_teacher_rehearsal':all(s['old_teacher_examples_rehearsed']==0 for s in stages),
            'unchanged_old_models':all(s['old_world_models_unchanged'] for s in stages),
            'final_prior_templates':len(inventory),'retained_world_equations':len(old_models)*(N_NODES-N_ROOTS),
            'neural_optimizer_steps':0,'native_pretraining_steps':0}


def run_passive_observation(seed:int, *, episodes=24):
    """Strong correlational control: a single episode reveals ALL seven nodes.

    Receives episodes count comparable to a learner's node-specific questions,
    but CANNOT independently set internal variables. Tests intervention OOD.
    """
    if seed not in DEV_SEEDS or type(episodes) is not int or episodes<8:
        raise ValueError('INVALID_PASSIVE_EXPERIMENT')
    stages=[];old_models=[];old_hashes=[]
    for world in generate_worlds(seed):
        episodes_data=[]
        for i in range(episodes):
            roots=i%(1<<N_ROOTS)
            episodes_data.append(world.do(roots,{}))
        learned=[];nodes=[]
        for node in range(N_ROOTS,N_NODES):
            candidates=enumeration(node)
            coords=[(sum(state[j]<<j for j in range(node)),state[node]) for state in episodes_data]
            fit=[eq for eq in candidates if all(eq.predict(x)==y for x,y in coords)]
            # Deterministic minimum-complexity bias; no hidden true graphs.
            selected=min(fit,key=lambda eq:(len(eq.parents),eq.parents,eq.truth_mask)) if fit else None
            if selected is None:raise AssertionError('IN_SCOPE_PASSIVE_NO_MODEL')
            learned.append(selected)
            _,holdout=split_contexts(seed,world.index,node)
            nodes.append({'node':node,'exact_equation':selected.signature(node)==world.equations[node-N_ROOTS].signature(node),
                          'local_correct':sum(selected.predict(x)==world.equations[node-N_ROOTS].predict(x) for x in holdout),
                          'local_total':len(holdout)})
        eqs=tuple(learned)
        correct,total=intervention_accuracy(world,eqs)
        old_unchanged=all(sha256(repr(model).encode()).hexdigest()==h for model,h in zip(old_models,old_hashes))
        old_models.append(eqs);old_hashes.append(sha256(repr(eqs).encode()).hexdigest())
        stages.append({'world':world.index,'observation_episodes':episodes,
                       'all_variable_values_observed':episodes*N_NODES,
                       'teacher_queries':episodes,'exact_nodes':sum(r['exact_equation'] for r in nodes),
                       'heldout_local_correct':sum(r['local_correct'] for r in nodes),
                       'heldout_local_total':sum(r['local_total'] for r in nodes),
                       'intervention_composition_correct':correct,'intervention_composition_total':total,
                       'old_world_models_unchanged':old_unchanged,'old_teacher_examples_rehearsed':0})
    return {'seed':seed,'policy':'passive_observation','stages':stages,
            'total_teacher_queries':N_WORLDS*episodes,
            'intervention_correct':sum(s['intervention_composition_correct'] for s in stages),
            'intervention_total':N_WORLDS*64,
            'exact_nodes':sum(s['exact_nodes'] for s in stages),
            'unseen_local_correct':sum(s['heldout_local_correct'] for s in stages),
            'unseen_local_possible':sum(s['heldout_local_total'] for s in stages),
            'no_old_teacher_rehearsal':True,
            'unchanged_old_models':all(s['old_world_models_unchanged'] for s in stages)}


def out_of_family_probe(seed:int,node:int,mask:int,policy:str):
    """Development negative control: replace one equation with a 3-input law.

    Masks are generated by tests, NOT revealed to the learner; the solver
    still admits only <=2 parents and should ideally abstain when contradicted.
    """
    if seed not in DEV_SEEDS or node not in range(N_ROOTS,N_NODES) or mask not in (0x96,0xe8,0x80,0x7f):
        raise ValueError('INVALID_OUT_OF_CLASS_PROBE')
    world=generate_worlds(seed)[0]
    eqs=list(world.equations)
    eqs[node-N_ROOTS]=Equation((0,1,2),mask)
    changed=World(world.seed,world.index,tuple(eqs),world.generator_op_family)
    result=infer_node(changed,node,Counter(),policy)
    return {k:v for k,v in result.items() if k!='selected'}


def retention_audit(stages:list[dict], *, require_perfect=False):
    """Integrity of previously inferred *world equations*, not neural retention."""
    if len(stages)!=N_WORLDS or any('old_world_models_unchanged' not in s for s in stages):
        raise ValueError('INCOMPLETE_WORLD_CHAIN')
    intact=all(s['old_world_models_unchanged'] for s in stages)
    if all('retention_matrix' in s for s in stages):
        for i in range(N_WORLDS):
            expected=stages[i]['retention_matrix'][i]['correct']
            if any(stages[j]['retention_matrix'][i]['correct']!=expected for j in range(i,N_WORLDS)):
                intact=False
    learned=all(s.get('exact_node_mechanisms',N_NODES-N_ROOTS)==N_NODES-N_ROOTS for s in stages)
    return {'retention_pass':intact,'complete_mechanism_mastery_pass':learned,
            'joint_pass':intact and (learned or not require_perfect)}


def run_development(seeds=DEV_SEEDS,policies=POLICIES):
    if not seeds or any(s not in DEV_SEEDS for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError('PROTECTED_OR_DUPLICATE_SEEDS')
    started=time.process_time()
    records=[run_chain(seed,policy) for seed in seeds for policy in policies]
    summary={p:{'teacher_queries':sum(x['total_teacher_queries'] for x in records if x['policy']==p),
                'local_correct':sum(x['unseen_local_correct'] for x in records if x['policy']==p),
                'local_total':sum(x['unseen_local_possible'] for x in records if x['policy']==p),
                'intervention_correct':sum(x['intervention_correct'] for x in records if x['policy']==p),
                'intervention_total':sum(x['intervention_total'] for x in records if x['policy']==p),
                'exact_nodes':sum(x['exact_nodes'] for x in records if x['policy']==p),
                'direct_causes':sum(x['direct_causes'] for x in records if x['policy']==p),
                'cpu_seconds':sum(x['total_inference_cpu_seconds'] for x in records if x['policy']==p),
                'query_by_world':[sum(x['stages'][i]['queries'] for x in records if x['policy']==p) for i in range(N_WORLDS)]}
             for p in policies}
    return {'study':'MENTRA_V36_STRUCTURAL_CAUSAL_WORLD_MODEL_DISCOVERY','phase':'development_only',
            'seeds':list(seeds),'policies':list(policies),'worlds_per_seed':N_WORLDS,
            'nodes_per_world':N_NODES,'endogenous_mechanisms_per_world':N_NODES-N_ROOTS,
            'summary':summary,'records':records,'process_cpu_seconds':time.process_time()-started,
            'limitations':['Algorithm is symbolic hypothesis elimination, NOT a neural learner',
                           'Strong teacher oracle clamps all earlier variables independently',
                           'DAG topological order, binary nodes and support<=2 supplied',
                           'Boolean truth tables are generated from a small hidden repetitive repertoire',
                           'Novel counterfactuals are compositional; local test contexts are withheld from teacher queries',
                           'Causal model can fail under off-class/noisy mechanisms; no independent fresh confirmation',
                           'No natural-language comprehension or general intelligence demonstrated']}

if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    args=p.parse_args();r=run_development()
    Path(args.output).write_text(json.dumps(r,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(r['summary'],sort_keys=True))
