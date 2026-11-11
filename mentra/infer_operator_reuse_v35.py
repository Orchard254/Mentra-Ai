"""V35 development: identify a reusable prior neural operator and relevant bit.

At skill four ONLY, choose among three learned readouts (XOR, AND, OR) and
four eligible bit slots using <=8 *current* teacher labels. Candidate library,
input slots, all other task mappings, and underlying source are provided.
This is bounded evidence-driven operator alignment, NOT autonomous invention.
"""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
import torch
from torch.nn import functional as F
from . import canonical_skill_reuse_v34 as v34
from . import neural_continual as base
from .neural_concept_bridge import digest_module

DEV_SEEDS=(55401,55402,55403,55404,55405)
SEALED_SEEDS=(55501,55502,55503,55504,55505)
ARMS=('oracle0','no_copy0','wrong0','fixed8','random8','active8','active8_raw','fresh8')
BITS=(2,3,4,5)
QUERIES=8


def split(seed,task=None,n_train=16):
    if type(seed) is not int or seed not in DEV_SEEDS:raise ValueError('V35_NOT_DEVELOPMENT_SEED')
    all_states=list(range(64));random.Random(f'V35_GLOBAL|{seed}').shuffle(all_states)
    test=tuple(all_states[:16]);pool=all_states[16:]
    if task is None:
        r=list(pool);random.Random(f'V35_SOURCE|{seed}').shuffle(r)
        return {'train':tuple(r[:24]),'test':test,'pool':tuple(pool)}
    if type(task) is not int or not 0<=task<5 or n_train not in (16,24):raise ValueError('BAD_TASK_BUDGET')
    r=list(pool);random.Random(f'V35_TASK|{seed}|{task}').shuffle(r)
    return {'train':tuple(r[:n_train]),'val':tuple(r[24:32]),'test':test}


def source_bank(seed):
    # Independent seed allowlist to avoid overriding any protected earlier protocol.
    from .neural_concept_bridge import CFG,STATES,MentraLM,feature_bank,learn_source,source_accuracy
    torch.set_num_threads(2);torch.manual_seed(seed)
    source=MentraLM(CFG)
    src=split(seed)
    start=time.process_time();meta=learn_source(source,src['train'],steps=80,seed=seed)
    t=time.process_time()-start
    h=digest_module(source)
    return feature_bank(source,expose_concept=True),{
        'source_correct_of_64':source_accuracy(source,STATES)[0],
        'source_steps':80,'source_training_labels':24,'source_label_presentations':2560,
        'source_cpu_seconds':t,'source_frozen':digest_module(source)==h and not any(q.requires_grad for q in source.parameters()),
        'source_parameters':meta['source_trainable_parameters']}


def canonical_input(bank:torch.Tensor, bit:int, *, raw_only=False):
    if bit not in BITS or tuple(bank.shape)!=(64,31):raise ValueError('BAD_BIT_FEATURES')
    x=bank.clone();x[:,:24]=0.;x[:,27:]=0.;x[:,27]=bank[:,25+bit]
    if raw_only:x[:,24]=.5
    return x


@torch.no_grad()
def target_score(model,x,readout,ids,truth_skill):
    ids=torch.tensor(tuple(ids),dtype=torch.long)
    logits=model(x[ids],readout)
    return int((logits.argmax(-1)==base.target(ids,truth_skill)).sum())


def infer_mapping(model,bank,seed,budget,policy,*,raw_only=False):
    if policy not in ('fixed','random','active') or seed not in DEV_SEEDS or budget not in (16,24):
        raise ValueError('INVALID_SELECTION_REQUEST')
    started=time.process_time()
    train=split(seed,3,budget)['train']
    candidates=[(prior,bit) for prior in range(3) for bit in BITS]
    inputs={bit:canonical_input(bank,bit,raw_only=raw_only) for bit in BITS}
    predictions=[]
    with torch.no_grad():
        all_ids=torch.tensor(train,dtype=torch.long)
        for prior,bit in candidates:
            p=model(inputs[bit][all_ids],prior).softmax(-1)[:,1]
            predictions.append(p)
    p=torch.stack(predictions)  # 12 candidates x 16/24 available current states
    selected=[];answers=[];log_posterior=torch.zeros(len(candidates))
    rng=random.Random(f'V35_QUERY_RANDOM|{seed}|{budget}')
    fixed_order=list(range(len(train)))
    if policy=='random':rng.shuffle(fixed_order)
    for q in range(min(QUERIES,len(train))):
        if policy=='active':
            posterior=log_posterior.softmax(0)
            mean=(posterior[:,None]*p).sum(0)
            variance=(posterior[:,None]*(p-mean[None,:]).square()).sum(0)
            for used in selected:variance[used]=-1
            choice=int(variance.argmax())
        else:choice=fixed_order[q]
        state=train[choice]
        # Only a single CURRENT task teacher label is queried, and never used in gradient descent.
        with torch.no_grad():
            true=int(base.target(torch.tensor([state],dtype=torch.long),3)[0])
        observed=p[:,choice].clamp(1e-5,1-1e-5)
        log_posterior+=torch.log(observed if true else 1-observed)
        selected.append(choice);answers.append((state,true))
    winner=int(log_posterior.argmax())
    return {'readout':candidates[winner][0],'bit':candidates[winner][1],
            'queries':len(answers),'queried_state_labels':answers,
            'true_family_and_bit_selected':candidates[winner]==(0,5),
            'top_posterior':float(log_posterior.softmax(0)[winner]),
            'candidate_count':len(candidates),'strategy':policy,
            'candidate_forward_states':len(candidates)*len(train),
            'query_selection_cpu_seconds':time.process_time()-started}


def run_arm(seed,arm,bank,budget=16):
    if seed not in DEV_SEEDS or arm not in ARMS or budget not in (16,24):raise ValueError('V35_INVALID_ARM')
    torch.manual_seed(seed+909)
    model=base.RoutedMultiHead()
    shared=tuple(model.shared.parameters());p=model.shared_parameter_count()
    imp=torch.zeros(p);weighted=torch.zeros(p)
    old_hashes=[];stages=[]
    true_bits=v34.SKILL_SELECTED_BITS
    canonical={bit:canonical_input(bank,bit,raw_only=arm=='active8_raw') for bit in BITS}
    stage_banks={k:canonical[bit] for k,bit in enumerate(true_bits) if k!=3}
    stage_banks[3]=None  # fail closed: unknown fourth-skill bit until inferred or explicitly controlled
    finding=None;start=time.process_time()
    for task in range(5):
        part=split(seed,task,budget)
        steps=120;training_ids=part['train'];need_labels=True
        if task==3:
            if arm in ('active8','fixed8','random8','active8_raw'):
                policy='active' if 'active' in arm else 'fixed' if arm=='fixed8' else 'random'
                finding=infer_mapping(model,bank,seed,budget,policy,raw_only=arm=='active8_raw')
                stage_banks[3]=canonical[finding['bit']]
                with torch.no_grad():
                    model.readouts[3].weight.copy_(model.readouts[finding['readout']].weight)
                    model.readouts[3].bias.copy_(model.readouts[finding['readout']].bias)
                steps=0;need_labels=False
            elif arm=='oracle0':
                stage_banks[3]=canonical[5]
                finding={'readout':0,'bit':5,'queries':0,'true_family_and_bit_selected':True}
                with torch.no_grad():
                    model.readouts[3].weight.copy_(model.readouts[0].weight)
                    model.readouts[3].bias.copy_(model.readouts[0].bias)
                steps=0;need_labels=False
            elif arm=='wrong0':
                finding={'readout':1,'bit':2,'queries':0,'true_family_and_bit_selected':False}
                stage_banks[3]=canonical[2]
                with torch.no_grad():
                    model.readouts[3].weight.copy_(model.readouts[1].weight)
                    model.readouts[3].bias.copy_(model.readouts[1].bias)
                steps=0;need_labels=False
            elif arm=='no_copy0':
                stage_banks[3]=canonical[5]
                finding={'readout':None,'bit':5,'queries':0,'true_family_and_bit_selected':False}
                steps=0;need_labels=False
            elif arm=='fresh8':
                stage_banks[3]=canonical[5]
                # Oracle bit alignment and only 8 current labels, but a brand-new readout
                # must train for 120 optimizer steps to test whether reuse beats scratch.
                training_ids=tuple(part['train'][:QUERIES]);steps=120
                finding={'readout':None,'bit':5,'queries':QUERIES,'true_family_and_bit_selected':False}
        x=stage_banks[task]
        if need_labels:
            ids=torch.tensor(training_ids,dtype=torch.long)
            y=base.target(ids,task)
            train_x=x[ids]
        else:ids=y=train_x=None
        optimizer=torch.optim.AdamW([*shared,*model.readouts[task].parameters()],lr=.025,weight_decay=0)
        rng=torch.Generator().manual_seed(seed*100+task)
        before=torch.cat([k.detach().flatten() for k in shared])
        for step in range(steps):
            idx=torch.randint(len(ids),(16,),generator=rng)
            loss=F.cross_entropy(model(train_x[idx],task),y[idx])
            if task>0:
                flat=torch.cat([z.flatten() for z in shared])
                anchor=weighted/imp.clamp_min(1e-8)
                loss=loss+120*(imp*(flat-anchor).square()).sum()
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        obs=torch.tensor(part['train'][:8],dtype=torch.long)
        J=base.routed_jacobians(model,x[obs],task)
        fisher=J.square().mean(1)
        now=torch.cat([z.detach().flatten() for z in shared]);imp+=fisher;weighted+=fisher*now
        old_hashes_ok=all(digest_module(model.readouts[k])==old_hashes[k] for k in range(task))
        for z in model.readouts[task].parameters():z.requires_grad_(False)
        old_hashes.append(digest_module(model.readouts[task]))
        scores=[target_score(model,stage_banks[j],j,split(seed,j,budget)['test'],j) for j in range(task+1)]
        stage={'skill':base.SKILLS[task],'steps':steps,'current_label_presentations':steps*16,
               'current_unique_teacher_labels':len(training_ids) if need_labels else (finding['queries'] if task==3 else 0),
               'old_readouts_unchanged':old_hashes_ok,'shared_update_l2':float(torch.linalg.vector_norm(now-before)),
               'test_correct_per_task':scores}
        stages.append(stage)
    acquired=[st['test_correct_per_task'][-1] for st in stages]
    final=stages[-1]['test_correct_per_task']
    return {'seed':seed,'arm':arm,'budget':budget,'selected_mapping':finding,
            'skill4_acquired':acquired[3],'final':sum(final),'acquired':sum(acquired),
            'net_forgetting':sum(acquired)-sum(final),
            'max_cell_loss':max(max(0,a-b) for a,b in zip(acquired,final)),
            'total_target_train_steps':sum(st['steps'] for st in stages),
            'target_teacher_queries_unique':sum(st['current_unique_teacher_labels'] for st in stages),
            'target_label_presentations':sum(st['current_label_presentations'] for st in stages),
            'model_params':sum(z.numel() for z in model.parameters()),'extra_consolidation_floats':2*p,
            'all_old_readouts_frozen':all(st['old_readouts_unchanged'] for st in stages),
            'candidate_forward_states':finding.get('candidate_forward_states',0),
            'selector_cpu_seconds':finding.get('query_selection_cpu_seconds',0.0),
            'process_cpu_seconds':time.process_time()-start,'stages':stages}


def run_dev(seeds=DEV_SEEDS,arms=ARMS,budgets=(16,)):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS for s in seeds):raise ValueError('PROTECTED_OR_DUPLICATE_SEEDS')
    records=[];sources=[]
    for seed in seeds:
        bank,meta=source_bank(seed);sources.append({'seed':seed,**meta})
        heldout=set(split(seed)['test']);assert not heldout.intersection(split(seed)['train'])
        for task in range(5):
            sp=split(seed,task,24)
            assert not heldout.intersection(sp['train']) and not heldout.intersection(sp['val'])
        for budget in budgets:
            for arm in arms:records.append(run_arm(seed,arm,bank,budget))
    summary={str(b):{a:{'final':sum(z['final'] for z in records if z['arm']==a and z['budget']==b),
                        'skill4_correct':sum(z['skill4_acquired'] for z in records if z['arm']==a and z['budget']==b),
                        'operator_slot_recovered':sum(bool(z['selected_mapping']['true_family_and_bit_selected']) for z in records if z['arm']==a and z['budget']==b),
                        'total_target_steps':sum(z['total_target_train_steps'] for z in records if z['arm']==a and z['budget']==b),
                        'total_target_teacher_queries':sum(z['target_teacher_queries_unique'] for z in records if z['arm']==a and z['budget']==b),
                        'net_forgetting':sum(z['net_forgetting'] for z in records if z['arm']==a and z['budget']==b)} for a in arms} for b in budgets}
    return {'study':'MENTRA_V35_BOUNDED_OPERATOR_FAMILY_AND_BIT_INFERENCE','status':'development_only',
            'seeds':list(seeds),'budgets':list(budgets),'arms':list(arms),'summary':summary,'records':records,'sources':sources,
            'limitations':['Supplied 3-family x4-bit candidate library; no autonomous rule invention',
                           'Target task4 learns selector from 8 teacher labels, 0 gradient steps; other skills supplied',
                           'Native transformer frozen after source training; globally heldout test labels never used during selection',
                           'Full five-skill strict mastery and monotonically decreasing training cost not established']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seeds',nargs='*',type=int,default=list(DEV_SEEDS));p.add_argument('--budgets',nargs='*',type=int,default=[16]);args=p.parse_args()
    result=run_dev(tuple(args.seeds),budgets=tuple(args.budgets))
    Path(args.output).write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps(result['summary'],sort_keys=True))
