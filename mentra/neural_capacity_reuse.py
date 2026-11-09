"""V17: finite neural operator-template reuse at a strict fixed adapter capacity.

Uses real, gradient-trained MentraLM source prediction from the frozen feature bank.
A task descriptor supplies a raw operand bit (strong structured supervision).
Learned 2-input neural experts are frozen. Reuse selects an earlier expert by
current task's own train/validation labels, never old examples or heldout labels.
The 3-family hypothesis limit is a deliberate engineered restriction; it cannot
invent a fourth operation. This is a bounded test, not general lifelong learning.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import torch
from torch import nn
from torch.nn import functional as F
from .neural_concept_bridge import source_label

TASKS = ('xor_bit2', 'and_bit3', 'or_bit4', 'xor_bit5', 'and_bit2', 'or_bit3', 'xor_bit4')
FAMILIES = ('XOR', 'AND', 'OR', 'XOR', 'AND', 'OR', 'XOR')
OPERAND_BITS = (2, 3, 4, 5, 2, 3, 4)
EXTRA_TASK = 'nand_bit2'
ALL_TASKS = TASKS + (EXTRA_TASK,)
CAPACITY = 3
HEAD_WIDTH = 16
BATCH = 16
MAX_STEPS = 120
CHECK_EVERY = 10


def task_index(task):
    if task not in ALL_TASKS or type(task) is not str:
        raise ValueError('UNKNOWN_TASK')
    return ALL_TASKS.index(task)


def expected(states: torch.Tensor, task: str) -> torch.Tensor:
    idx = task_index(task)
    if states.ndim != 1 or states.dtype != torch.long or bool(((states < 0) | (states >= 64)).any()):
        raise ValueError('INVALID_STATES')
    a = source_label(states)
    b = (states >> (2 if task == EXTRA_TASK else OPERAND_BITS[idx])) & 1
    if task == EXTRA_TASK:
        return 1 - (a & b)
    op = FAMILIES[idx]
    if op == 'XOR': return a ^ b
    if op == 'AND': return a & b
    return a | b


def operator_inputs(bank: torch.Tensor, task: str) -> torch.Tensor:
    idx = task_index(task)
    if bank.ndim != 2 or tuple(bank.shape) != (64,31):
        raise ValueError('BAD_FROZEN_FEATURE_BANK')
    bit = 2 if task == EXTRA_TASK else OPERAND_BITS[idx]
    # Index 24 is a genuine learned source probability, NOT a teacher truth bit.
    return torch.stack((bank[:,24],bank[:,25+bit]),dim=-1)


def shared_inputs(bank: torch.Tensor, task: str) -> torch.Tensor:
    idx=task_index(task)
    if tuple(bank.shape)!=(64,31):
        raise ValueError('BAD_FROZEN_FEATURE_BANK')
    code=torch.tensor([(idx+1 >> j)&1 for j in range(5)],dtype=bank.dtype,device=bank.device)
    return torch.cat((bank,code.expand(64,5)),dim=-1)


class TinyOperator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2,8),nn.Tanh(),nn.Linear(8,2))

    def forward(self,x):
        if x.ndim!=2 or x.shape[1]!=2:raise ValueError('BAD_OPERATOR_INPUT')
        return self.net(x)


def fingerprint(model):
    digest=sha256()
    for k,v in sorted(model.state_dict().items()):
        digest.update(k.encode());digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class FixedNeuralHead(nn.Module):
    """626 scalar parameters, with disjoint hidden units for 7 tasks.

    A five-skill capacity control refuses any later task, rather than silently
    acquiring extra params. Unused common output bias is never applied.
    """
    def __init__(self,kind='partition7'):
        super().__init__()
        if kind not in ('partition7','partition5','naive'):raise ValueError('BAD_CAPACITY_ARM')
        self.kind=kind
        self.net=nn.Sequential(nn.Linear(36,16),nn.Tanh(),nn.Linear(16,2))
        group_count=7 if kind=='partition7' else 5
        self.register_buffer('assignment',torch.arange(16)%group_count)

    def supported(self,task):
        idx=task_index(task)
        return idx<7 and (self.kind!='partition5' or idx<5)

    def forward(self,x,task):
        if not self.supported(task):raise ValueError('TASK_CAPACITY_EXHAUSTED')
        if x.ndim!=2 or x.shape[1]!=36:raise ValueError('BAD_HEAD_INPUT')
        if self.kind=='naive':return self.net(x)
        h=torch.tanh(self.net[0](x))
        gate=(self.assignment==task_index(task)).to(h.dtype)
        return F.linear(h*gate,self.net[2].weight,bias=None)


@torch.no_grad()
def correct(model,bank,states,task):
    s=torch.tensor(tuple(states),dtype=torch.long)
    if isinstance(model,FixedNeuralHead):
        if not model.supported(task):return (0,0)
        pred=model(shared_inputs(bank,task)[s],task).argmax(-1)
    else:
        pred=model(operator_inputs(bank,task)[s]).argmax(-1)
    return int((pred==expected(s,task)).sum()),len(s)


def train_expert(model,bank,states,validation,task,seed,cap=MAX_STEPS):
    if type(cap) is not int or cap<1:raise ValueError('BAD_STEP_CAP')
    train=tuple(states);val=tuple(validation)
    if not train or not val or set(train)&set(val):raise ValueError('INVALID_TRAIN_VALIDATION')
    train_ids=torch.tensor(train,dtype=torch.long)
    inputs=operator_inputs(bank,task)[train_ids]
    target=expected(train_ids,task)
    gen=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.035,weight_decay=0.)
    streak=0
    for step in range(1,cap+1):
        idx=torch.randint(len(train),(BATCH,),generator=gen)
        loss=F.cross_entropy(model(inputs[idx]),target[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%CHECK_EVERY==0 or step==cap:
            a=correct(model,bank,train,task);b=correct(model,bank,val,task)
            streak=streak+1 if a[0]==a[1] and b[0]==b[1] else 0
            if streak>=2:break
    model.eval()
    return {'optimizer_steps':step,'label_presentations':step*BATCH,
            'mastered_train_validation':streak>=2,'train_validation_label_checks':len(train)+len(val)}


def train_fixed(model,bank,states,validation,task,seed,cap=MAX_STEPS):
    if not model.supported(task):return {'optimizer_steps':0,'label_presentations':0,
                                          'mastered_train_validation':False,'capacity_exhausted':True}
    a=tuple(states);b=tuple(validation)
    if not a or not b or set(a)&set(b):raise ValueError('INVALID_TRAIN_VALIDATION')
    ids=torch.tensor(a,dtype=torch.long);x=shared_inputs(bank,task)[ids];y=expected(ids,task)
    gen=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=0.)
    streak=0
    for step in range(1,cap+1):
        idx=torch.randint(len(a),(BATCH,),generator=gen)
        loss=F.cross_entropy(model(x[idx],task),y[idx])
        opt.zero_grad(set_to_none=True);loss.backward()
        if model.kind!='naive':model.net[2].bias.grad=None
        opt.step()
        if step%CHECK_EVERY==0 or step==cap:
            u=correct(model,bank,a,task);v=correct(model,bank,b,task)
            streak=streak+1 if u[0]==u[1] and v[0]==v[1] else 0
            if streak>=2:break
    return {'optimizer_steps':step,'label_presentations':step*BATCH,
            'mastered_train_validation':streak>=2,'capacity_exhausted':False}


class NeuralFamilyPool:
    """Frozen learned operator templates. Capacity is three 42-param experts.

    The learner sees a task operand from externally supplied task specification.
    At every stage it pays 24 CURRENT-TASK labels to select from old experts.
    No earlier task examples/labels are retained or rehearsed. A novel fourth
    operator must be refused when capacity is full.
    """
    def __init__(self,max_experts=CAPACITY):
        if type(max_experts) is not int or max_experts<1:raise ValueError('BAD_EXPERT_CAPACITY')
        self.limit=max_experts
        self.experts=[]
        self.tags=[]
        self.routes={}
        self.hist=[]
        self.fingerprints=[]
        self.supervised_checks=0
        self.train_steps=0

    def acquire(self,bank,states,validation,task,seed,cap=MAX_STEPS):
        if any(row['task']==task for row in self.hist):raise ValueError('DUPLICATE_SKILL')
        train=tuple(states);val=tuple(validation)
        if set(train)&set(val) or not train or not val:raise ValueError('INVALID_TRAIN_VALIDATION')
        if any(fingerprint(m)!=h for m,h in zip(self.experts,self.fingerprints)):
            raise RuntimeError('FROZEN_EXPERT_MUTATED')
        self.supervised_checks+=len(train)+len(val)
        for i,expert in enumerate(self.experts):
            a=correct(expert,bank,train,task);b=correct(expert,bank,val,task)
            if a[0]==a[1] and b[0]==b[1]:
                self.routes[task]=i
                record={'task':task,'status':'REUSED_FROZEN_EXPERT','expert_index':i,
                        'optimizer_steps':0,'label_presentations':0,
                        'train_validation_label_checks':len(train)+len(val),
                        'mastered_train_validation':True}
                self.hist.append(record);return record
        if len(self.experts)>=self.limit:
            record={'task':task,'status':'CAPACITY_EXHAUSTED_ABSTAIN','expert_index':None,
                    'optimizer_steps':0,'label_presentations':0,
                    'train_validation_label_checks':len(train)+len(val),
                    'mastered_train_validation':False}
            self.hist.append(record);return record
        torch.manual_seed(seed+931)
        module=TinyOperator()
        meta=train_expert(module,bank,train,val,task,seed,cap=cap)
        # Do not publish a model unless current train+validation mastery is achieved.
        if not meta['mastered_train_validation']:
            record={'task':task,'status':'ACQUISITION_UNMASTERED_ABSTAIN',
                    'expert_index':None,**meta}
            self.hist.append(record);return record
        module.eval()
        for p in module.parameters():p.requires_grad_(False)
        self.routes[task]=len(self.experts)
        self.experts.append(module)
        self.fingerprints.append(fingerprint(module))
        self.train_steps+=meta['optimizer_steps']
        record={'task':task,'status':'NEW_FROZEN_EXPERT','expert_index':self.routes[task],**meta}
        self.hist.append(record);return record

    def score(self,bank,states,task):
        if task not in self.routes:return 0,0
        return correct(self.experts[self.routes[task]],bank,states,task)

    def stable(self):
        return all(fingerprint(m)==h for m,h in zip(self.experts,self.fingerprints))

    def report(self):
        return {'expert_count':len(self.experts),'expert_capacity':self.limit,
                'expert_parameter_slots':sum(sum(p.numel() for p in m.parameters()) for m in self.experts),
                'expert_parameter_cap':42*self.limit,
                'source_labels_seen_by_later_optimizers':0,
                'prior_task_labels_replayed':0,
                'current_task_label_checks':self.supervised_checks,
                'steps':self.train_steps,'fingerprints_unchanged':self.stable(),
                'route_statuses':tuple(self.hist)}
