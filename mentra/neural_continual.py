"""V28 exploratory: five-skill shared-weight neural continual learning.

Unlike V17-V27 symbolic patch studies, EACH new skill updates the SAME trainable
PyTorch neural head parameters. The native MentraLM foundation is pretrained once
then frozen. Prior task labeled examples/labels are never replayed in new tasks.

Arms: naive shared fine-tuning; online diagonal Jacobian consolidation;
projected parameter updates protecting old output-Jacobian directions; and
independent-head reference (structural retention, 5x parameter allocation).

The task ID and six raw binary observations are supplied externally. This is
synthetic binary classification, NOT natural language or general learning.
"""
from __future__ import annotations

from hashlib import sha256
from dataclasses import dataclass
import random
import time

import torch
from torch import nn
from torch.nn import functional as F
from .neural_concept_bridge import (CFG, STATES, MentraLM, digest_module, feature_bank,
                                    learn_source, source_accuracy, source_label)

SKILLS = ('xor_2', 'and_3', 'or_4', 'xor_5', 'nand_2')
FAMILIES = ('XOR', 'AND', 'OR', 'XOR', 'NAND')
ARMS = ('naive', 'online_ewc', 'protected_updates', 'independent_heads')
DEV_SEEDS = (54301, 54302, 54303)
FRESH_SEEDS = (54401, 54402, 54403, 54404, 54405)
HIDDEN = 32
INPUT_DIM = CFG.d_model + 1 + 6 + len(SKILLS)
STEPS = 220
BATCH = 16
LR = 0.025
JACOBIAN_INPUTS = 8
PROTECT_PER_SKILL = 12
EWC_STRENGTH = 120.0


def target(states: torch.Tensor, skill_index: int) -> torch.Tensor:
    if type(skill_index) is not int or skill_index not in range(len(SKILLS)):
        raise ValueError('INVALID_SKILL_ID')
    if states.dtype != torch.long or states.ndim != 1 or bool(((states < 0) | (states >= 64)).any()):
        raise ValueError('INVALID_STATES')
    c = source_label(states)
    b = (states >> (2,3,4,5,2)[skill_index]) & 1
    if skill_index in (0, 3): return c ^ b
    if skill_index == 1: return c & b
    if skill_index == 2: return c | b
    return 1 - (c & b)


def split(seed: int, skill_index: int):
    """Per-skill 40 train, 8 validation, 16 test, selected BEFORE labels.

    The train and test coordinates are not chosen based on target values.
    """
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    if type(skill_index) is not int or skill_index not in range(5):
        raise ValueError('INVALID_SKILL_ID')
    states = list(STATES)
    random.Random(f'MENTRA_V28_SPLIT|{seed}|{skill_index}').shuffle(states)
    return {'train':tuple(states[:40]),'val':tuple(states[40:48]),
            'test':tuple(states[48:]),
            'permutation_sha256':sha256(bytes(states)).hexdigest(),
            'teacher_label_used_for_split':False}


def task_inputs(bank: torch.Tensor, skill_index: int) -> torch.Tensor:
    if bank.shape != (64, CFG.d_model + 1 + 6) or skill_index not in range(5):
        raise ValueError('BAD_FEATURES_OR_SKILL')
    onehot = torch.zeros(64,len(SKILLS),dtype=bank.dtype)
    onehot[:,skill_index] = 1
    return torch.cat((bank, onehot),dim=1)


class SharedHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(INPUT_DIM,HIDDEN),nn.Tanh(),
                                    nn.Linear(HIDDEN,2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != INPUT_DIM:
            raise ValueError('EXPECTED_TASK_CONDITIONED_FEATURES')
        return self.layers(x)


def flat_parameters(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def load_flat(model: nn.Module, vector: torch.Tensor) -> None:
    if vector.ndim != 1 or vector.numel() != sum(p.numel() for p in model.parameters()):
        raise ValueError('BAD_FLAT_PARAMETER_SIZE')
    with torch.no_grad():
        start = 0
        for p in model.parameters():
            length = p.numel()
            p.copy_(vector[start:start+length].reshape_as(p))
            start += length


def logit_jacobians(model: SharedHead, examples: torch.Tensor) -> torch.Tensor:
    """Own task's currently observed input coordinates; no prior skill data.

    One backward pass per output and example, no optimizer update. Preserves
    importance *gradients*, not examples/labels, after current-task completion.
    """
    params=tuple(model.parameters())
    columns=[]
    for x in examples:
        logits=model(x.unsqueeze(0))[0]
        for cls in range(2):
            g=torch.autograd.grad(logits[cls],params,retain_graph=cls==0)
            columns.append(torch.cat([v.detach().flatten() for v in g]))
    return torch.stack(columns,dim=1)


class OnlineConsolidation:
    """O(P) remembered diagonal output sensitivity and weighted parameter anchor."""
    def __init__(self, p: int):
        self.importance=torch.zeros(p)
        self.weighted_target=torch.zeros(p)
        self.tasks=0

    def penalty(self, vector: torch.Tensor) -> torch.Tensor:
        # logit-Jacobian squares quantify output sensitivity regardless of
        # whether the old classification task is near-zero loss.
        anchor=self.weighted_target/self.importance.clamp_min(1e-8)
        return EWC_STRENGTH*(self.importance*(vector-anchor).square()).sum()

    def record(self, jacobians: torch.Tensor, vector: torch.Tensor):
        new_fisher=jacobians.square().mean(dim=1).detach()
        self.importance+=new_fisher
        self.weighted_target+=new_fisher*vector.detach()
        self.tasks+=1

    def stored_floats(self) -> int:
        return self.importance.numel()+self.weighted_target.numel()


class GradientProtection:
    """O(P*K) output-Jacobian subspace from earlier skills' observed inputs.

    Critically projects the *actual optimizer-suggested parameter delta*, not
    just raw gradients. The Adam optimizer's adaptive preconditioning then
    cannot silently re-introduce a protected update direction.
    """
    def __init__(self, p: int):
        self.basis=torch.empty((p,0))
        self.tasks=0

    def project_delta(self,delta:torch.Tensor) -> torch.Tensor:
        if self.basis.shape[1]==0:return delta
        return delta-self.basis@(self.basis.T@delta)

    def record(self, jacobians: torch.Tensor):
        # Interleave the two logits and 8 deterministic training exemplars,
        # then cap new directions at 12 per skill. Avoid QR sign/numerical
        # instability using deterministic incremental modified Gram-Schmidt.
        added=[]
        for i in range(jacobians.shape[1]):
            v=jacobians[:,i].detach().clone()
            if self.basis.shape[1]:v-=self.basis@(self.basis.T@v)
            if added:
                a=torch.stack(added,dim=1)
                v-=a@(a.T@v)
            length=torch.linalg.vector_norm(v)
            if float(length)>1e-5:added.append(v/length)
            if len(added)>=PROTECT_PER_SKILL:break
        if added:
            self.basis=torch.cat((self.basis,torch.stack(added,dim=1)),dim=1)
        self.tasks+=1
        return len(added)

    def stored_floats(self) -> int:
        return self.basis.numel()


@torch.no_grad()
def score(model: SharedHead, bank: torch.Tensor, skill: int, states):
    ids=torch.tensor(tuple(states),dtype=torch.long)
    actual=target(ids,skill)
    guesses=model(task_inputs(bank,skill)[ids]).argmax(-1)
    return int((guesses==actual).sum().item()),len(states)


def build_source(seed: int):
    if seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('UNREGISTERED_SEED')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    states=list(STATES)
    random.Random(seed+701).shuffle(states)
    source=MentraLM(CFG)
    meta=learn_source(source,states[:48],steps=80,seed=seed)
    digest=digest_module(source)
    bank=feature_bank(source,expose_concept=True)
    return source,bank,meta,digest,source_accuracy(source,STATES)[0]


def _current_training(model, bank, seed, skill, arm, protective_state):
    part=split(seed,skill)
    states=torch.tensor(part['train'],dtype=torch.long)
    x=task_inputs(bank,skill)[states]
    y=target(states,skill)
    sampler=torch.Generator().manual_seed(seed*100+skill)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.0)
    started=time.process_time()
    params=tuple(model.parameters())
    delta_norm_sum=0.0
    for step in range(STEPS):
        i=torch.randint(len(states),(BATCH,),generator=sampler)
        logits=model(x[i])
        loss=F.cross_entropy(logits,y[i])
        if arm=='online_ewc' and protective_state.tasks:
            flat=torch.cat([p.reshape(-1) for p in params])
            loss=loss+protective_state.penalty(flat)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if arm=='protected_updates' and protective_state.basis.shape[1]:
            old=flat_parameters(model)
            optimizer.step()
            proposed=flat_parameters(model)-old
            actual_delta=protective_state.project_delta(proposed)
            load_flat(model,old+actual_delta)
            delta_norm_sum+=float(torch.linalg.vector_norm(actual_delta))
        else:
            old=flat_parameters(model)
            optimizer.step()
            delta_norm_sum+=float(torch.linalg.vector_norm(flat_parameters(model)-old))
    train_correct=score(model,bank,skill,part['train'])[0]
    val_correct=score(model,bank,skill,part['val'])[0]
    # Only use training examples to create protection, never validation or test.
    added=0
    if arm in ('online_ewc','protected_updates'):
        selected_states=torch.tensor(part['train'][:JACOBIAN_INPUTS],dtype=torch.long)
        own_observed_inputs=task_inputs(bank,skill)[selected_states]
        jac=logit_jacobians(model,own_observed_inputs)
        if arm=='online_ewc':protective_state.record(jac,flat_parameters(model))
        else:added=protective_state.record(jac)
    return {'optimizer_steps':STEPS, 'label_presentations':STEPS*BATCH,
            'unique_training_labels':len(part['train']),
            'validation_labels_checked':len(part['val']),
            'train_correct':train_correct,'val_correct':val_correct,
            'new_protected_vectors':added,
            'weight_movement_sum_l2':delta_norm_sum,
            'cpu_training_seconds':time.process_time()-started}


def run_arm(seed,arm,bank):
    if arm not in ARMS:raise ValueError('UNKNOWN_ARM')
    torch.manual_seed(seed+909)
    head=SharedHead()
    starting_hash=digest_module(head)
    p=sum(t.numel() for t in head.parameters())
    protector=(OnlineConsolidation(p) if arm=='online_ewc' else
               GradientProtection(p) if arm=='protected_updates' else None)
    isolated=[];stages=[]
    past_final=None
    for skill in range(len(SKILLS)):
        if arm=='independent_heads':
            torch.manual_seed(seed+909) # identical initial weights for each independent task
            h=SharedHead()
            isolated.append(h)
            active=h
        else:active=head
        before=flat_parameters(active).clone()
        task_meta=_current_training(active,bank,seed,skill,arm,protector)
        current_change=float(torch.linalg.vector_norm(flat_parameters(active)-before))
        reports=[]
        for prior in range(skill+1):
            evaluate_model=isolated[prior] if arm=='independent_heads' else head
            part=split(seed,prior)
            reports.append({'skill':SKILLS[prior], 'test_correct':score(evaluate_model,bank,prior,part['test'])[0],
                            'test_total':len(part['test']),
                            'train_correct':score(evaluate_model,bank,prior,part['train'])[0]})
        stages.append({'after_skill':SKILLS[skill],'train':task_meta,
                       'current_weight_change_l2':current_change,
                       'per_skill':reports,
                       'protection_memory_floats':protector.stored_floats() if protector else 0,
                       'active_parameter_count':p*(skill+1) if arm=='independent_heads' else p})
    return {'arm':arm,'shared_initial_model_sha256':starting_hash,
            'head_parameters_per_skill':p,
            'final_trainable_parameters':p*len(SKILLS) if arm=='independent_heads' else p,
            'protective_memory_floats':protector.stored_floats() if protector else 0,
            'stages':stages,
            'old_task_labeled_examples_replayed_in_later_training':0,
            'all_five_skill_heads_jointly_updated':arm!='independent_heads',
            'total_optimizer_steps':STEPS*len(SKILLS),
            'total_label_presentations':STEPS*BATCH*len(SKILLS),
            'final_correct':sum(r['test_correct'] for r in stages[-1]['per_skill']),
            'final_possible':len(SKILLS)*16,
            'acquisition_correct':sum(s['per_skill'][-1]['test_correct'] for s in stages),
            'retention_delta':sum(s['per_skill'][-1]['test_correct'] for s in stages)-
                              sum(r['test_correct'] for r in stages[-1]['per_skill'])}


def run_seed(seed):
    source,bank,meta,hash_before,source_correct=build_source(seed)
    rows=[run_arm(seed,arm,bank) for arm in ARMS]
    return {'seed':seed,'native_source_accuracy':source_correct,
            'native_source_sha256':hash_before,
            'source_unchanged':digest_module(source)==hash_before,
            'source_training':meta,'arms':rows}


# V28B exploratory: shared trainable torso with one small, frozen-on-completion
# neural readout per skill. This is NOT constant total capacity as skills grow;
# one new 66-parameter readout is allocated for every skill. Compare equal-sized
# naive vs consolidated multihead arms, plus parameter accounting. The common
# 1024-parameter torso remains trainable throughout later skills.
MULTIHEAD_ARMS = ('multihead_naive', 'multihead_ewc', 'multihead_frozen')


class RoutedMultiHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(CFG.d_model + 1 + 6,HIDDEN),nn.Tanh())
        self.readouts = nn.ModuleList(nn.Linear(HIDDEN,2) for _ in SKILLS)

    def forward(self, x: torch.Tensor, task: int) -> torch.Tensor:
        if type(task) is not int or task not in range(5) or x.ndim != 2 or x.shape[1] != 31:
            raise ValueError('BAD_ROUTED_TASK')
        return self.readouts[task](self.shared(x))

    def shared_parameter_count(self) -> int:
        return sum(p.numel() for p in self.shared.parameters())

    def per_task_parameter_count(self) -> int:
        return sum(p.numel() for p in self.readouts[0].parameters())


@torch.no_grad()
def routed_score(model:RoutedMultiHead, bank:torch.Tensor,task:int,states):
    ids=torch.tensor(tuple(states),dtype=torch.long)
    pred=model(bank[ids],task).argmax(dim=-1)
    return int((pred==target(ids,task)).sum()),len(ids)


def routed_jacobians(model:RoutedMultiHead, samples:torch.Tensor, task:int):
    params=tuple(model.shared.parameters())
    allcols=[]
    for x in samples:
        logits=model(x.unsqueeze(0),task)[0]
        for cls in range(2):
            gs=torch.autograd.grad(logits[cls],params,retain_graph=cls==0)
            allcols.append(torch.cat([g.detach().flatten() for g in gs]))
    return torch.stack(allcols,dim=1)


def run_multihead_arm(seed:int,arm:str,bank:torch.Tensor, *, strength:float=EWC_STRENGTH):
    if arm not in MULTIHEAD_ARMS or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('BAD_MULTIHEAD_TRIAL')
    torch.manual_seed(seed+909)
    head=RoutedMultiHead()
    shared_params=tuple(head.shared.parameters())
    p=head.shared_parameter_count()
    importance=torch.zeros(p)
    anchors=torch.zeros(p)
    protected=0
    stages=[]
    old_readout_hashes=[]
    for skill in range(5):
        part=split(seed,skill)
        states=torch.tensor(part['train'],dtype=torch.long)
        xs=bank[states]
        ys=target(states,skill)
        rng=torch.Generator().manual_seed(seed*100+skill)
        # Frozen reference trains the shared torso on skill one only.  It
        # still pays 220 steps of current-task training for each later readout.
        available_shared=[] if arm=='multihead_frozen' and skill>0 else list(shared_params)
        optimizer=torch.optim.AdamW([*available_shared,*head.readouts[skill].parameters()],lr=LR,weight_decay=0.0)
        shared_before=torch.cat([param.detach().flatten().clone() for param in shared_params])
        start=time.process_time()
        mastery=None
        streak=0
        for step in range(1,STEPS+1):
            ix=torch.randint(len(states),(BATCH,),generator=rng)
            loss=F.cross_entropy(head(xs[ix],skill),ys[ix])
            if arm=='multihead_ewc' and protected:
                current=torch.cat([param.flatten() for param in shared_params])
                optimum=anchors/importance.clamp_min(1e-8)
                loss=loss+strength*(importance*(current-optimum).square()).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step%10==0:
                v=routed_score(head,bank,skill,part['val'])[0]
                streak=streak+1 if v>=7 else 0
                if mastery is None and streak>=2:mastery=step
        train_acc=routed_score(head,bank,skill,part['train'])[0]
        validation_acc=routed_score(head,bank,skill,part['val'])[0]
        if arm=='multihead_ewc':
            owned_ids=torch.tensor(part['train'][:JACOBIAN_INPUTS],dtype=torch.long)
            own_sensitivities=routed_jacobians(head,bank[owned_ids],skill)
            fisher=own_sensitivities.square().mean(dim=1)
            current=torch.cat([param.detach().flatten() for param in shared_params])
            importance+=fisher
            anchors+=fisher*current
            protected+=1
        # Prior readouts are not in the new-task optimizer.  Verify their
        # frozen weights exactly rather than relying on the intended design.
        old_readouts_unchanged=all(digest_module(head.readouts[i])==h
                                   for i,h in enumerate(old_readout_hashes))
        for param in head.readouts[skill].parameters():param.requires_grad_(False)
        old_readout_hashes.append(digest_module(head.readouts[skill]))
        current_shared=torch.cat([param.detach().flatten() for param in shared_params])
        movement=float(torch.linalg.vector_norm(current_shared-shared_before))
        evaluations=[]
        for old in range(skill+1):
            old_part=split(seed,old)
            evaluations.append({'skill':SKILLS[old],
                                'test_correct':routed_score(head,bank,old,old_part['test'])[0],
                                'test_total':16,
                                'train_correct':routed_score(head,bank,old,old_part['train'])[0]})
        stages.append({'after_skill':SKILLS[skill],
                       'trained_shared_parameter_l2_change':movement,
                       'train_correct':train_acc,'val_correct':validation_acc,
                       'first_val_mastery_streak_step':mastery,
                       'optimizer_steps':STEPS,'label_presentations':STEPS*BATCH,
                       'cpu_training_seconds':time.process_time()-start,
                       'per_skill':evaluations,
                       'frozen_prior_readouts':skill,
                       'prior_readout_fingerprints_unchanged':old_readouts_unchanged,
                       'total_instantiated_params':sum(param.numel() for param in head.parameters()),
                       'deployed_params_after_stage':p+(skill+1)*head.per_task_parameter_count()})
    return {'arm':arm,'shared_backbone_parameters':p,
            'skill_readout_parameters':head.per_task_parameter_count(),
            'final_deployed_parameters':p+5*head.per_task_parameter_count(),
            'consolidation_memory_floats':2*p if arm=='multihead_ewc' else 0,
            'strength':strength if arm=='multihead_ewc' else 0,
            'stages':stages,
            'final_correct':sum(v['test_correct'] for v in stages[-1]['per_skill']),
            'acquisition_correct':sum(s['per_skill'][-1]['test_correct'] for s in stages),
            'final_possible':80,
            'retention_delta':sum(s['per_skill'][-1]['test_correct'] for s in stages)-
                              sum(v['test_correct'] for v in stages[-1]['per_skill']),
            'prior_labeled_examples_replayed':0,
            'all_prior_readout_fingerprints_unchanged':all(s['prior_readout_fingerprints_unchanged'] for s in stages),
            'shared_neural_representation_updated_after_skill_one':all(
                s['trained_shared_parameter_l2_change']>1e-8 for s in stages[1:]),
            'total_optimizer_steps':5*STEPS,
            'total_label_presentations':5*STEPS*BATCH}


def run_study(seeds):
    """All methods evaluated on the same frozen native source and task splits.

    The reserved fresh seeds must not be invoked until a prospective, exact
    source/test checksum preregistration is independently committed and read
    back. CLI below enforces this with a matching protocol file presence.
    """
    if type(seeds) not in (tuple,list) or not seeds or len(set(seeds))!=len(seeds):
        raise ValueError('INVALID_SEED_BATCH')
    if any(seed not in DEV_SEEDS+FRESH_SEEDS for seed in seeds):
        raise ValueError('UNREGISTERED_SEEDS')
    results=[]
    started=time.process_time()
    for seed in seeds:
        native,bank,source_cost,source_sha,source_accuracy_count=build_source(seed)
        results.append({'seed':seed,'native_source_correct_of_64':source_accuracy_count,
                        'native_source_sha256':source_sha,
                        'native_source_still_frozen':digest_module(native)==source_sha,
                        'native_source_training':source_cost,
                        'source_feature_dim':bank.shape[1],
                        'shared_single_head_arms':[run_arm(seed,arm,bank) for arm in ARMS],
                        'shared_torso_routed_arms':[run_multihead_arm(seed,arm,bank) for arm in MULTIHEAD_ARMS]})
    return {'study':'MENTRA_V28_FIVE_SKILL_NEURAL_CONTINUAL',
            'seeds':list(seeds),'skill_names':list(SKILLS),
            'skill_families':list(FAMILIES),'single_head_arms':list(ARMS),
            'routed_arms':list(MULTIHEAD_ARMS),'training_steps_per_skill':STEPS,
            'batch_size':BATCH,'learning_rate':LR,
            'ewc_strength':EWC_STRENGTH,'protected_vectors_per_task':PROTECT_PER_SKILL,
            'json_source_version':'V28_A3',
            'per_seed':results,'total_cpu_process_seconds':time.process_time()-started,
            'environment':{'torch':torch.__version__, 'cpu_threads':torch.get_num_threads()},
            'limitations':[
                'Five hand-defined six-bit teacher classification tasks, explicit supervised task routing.',
                'Native MentraLM source pretrained then frozen; only a smaller shared neural head/torso updates across later tasks.',
                'Online consolidation stores old-task output-Jacobian importance and parameter anchors; old labeled rows are not replayed.',
                'Small task-specific readouts are frozen when completed; this creates a capacity/memory overhead.',
                'Full 64-state feature bank computed from frozen source (unlabeled future coordinates).',
                'Raw input coordinates overlap across tasks; old task labels never re-used during new-task gradient updates.',
                'Validation and test checks are evaluation-only; never used to select training step count during fresh runs.',
                'Frozen-torso control has zero shared neural updates after first skill.',
                'Sequential skill mastery, no-forgetting and decreasing learning costs are distinct gates.',
            ]}


def main():
    import argparse, json, sys
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=('development','fresh'))
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.phase=='fresh':
        # An auditable remote prereg must exist, but this local file sentinel
        # is NOT by itself evidence that a remote commit was made; the operator
        # must separately verify exact Git blobs and remote PR commit first.
        if not Path('docs/research/NATIVE_NEURAL_CONTINUAL_V28_PREREG_2026-11-10.md').is_file():
            raise RuntimeError('NO_V28_PREREG_LOCAL_FILE')
    data=run_study(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    summaries={}
    for arm in ARMS+MULTIHEAD_ARMS:
        vals=[next(v for v in result['shared_single_head_arms']+result['shared_torso_routed_arms'] if v['arm']==arm)
              for result in data['per_seed']]
        summaries[arm]={'acquisition_correct':sum(x['acquisition_correct'] for x in vals),
                        'final_correct':sum(x['final_correct'] for x in vals),
                        'retention_delta':sum(x['retention_delta'] for x in vals),
                        'final_parameters':vals[0].get('final_trainable_parameters',vals[0].get('final_deployed_parameters'))}
    print(json.dumps({'seeds':list(data['seeds']),'summary':summaries},sort_keys=True),flush=True)


if __name__=='__main__':main()
