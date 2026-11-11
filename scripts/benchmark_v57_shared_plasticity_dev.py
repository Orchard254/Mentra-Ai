"""V57 independent CPU PyTorch baseline: zero-rehearsal shared-weight learning.

This is an original sandbox task and not a native Mentra benchmark. Labels and
factor-generating mechanisms are fixed, privileged, synthetic supervision.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,platform,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

SOURCE_STEPS=160
NEW_STEPS=120
BATCH=128
HELDOUT=512
TASKS=('source_factors','xor_01','xor_12','xor_23','majority_012','xor_023')
DEV_SEEDS=(91031,91032,91033)
PROTECTED_REPO_SEEDS=(64801,64802,64803,64804,64805)


def generator(seed):
    g=torch.Generator().manual_seed(seed*13+7)
    w=torch.randn(8,20,generator=g)*.58
    offset=torch.randn(20,generator=g)*.4
    return w,offset


def sample(n,g,w,offset):
    bits=torch.randint(0,2,(n,8),generator=g)
    z=(bits.float()*2-1)@w+offset
    x=torch.tanh(z)+torch.randn(n,20,generator=g)*.12
    return x,bits[:,:4]


def target(bits,task):
    b=bits
    if task==0:return b.float()
    if task==1:return (b[:,0]^b[:,1]).float().unsqueeze(1)
    if task==2:return (b[:,1]^b[:,2]).float().unsqueeze(1)
    if task==3:return (b[:,2]^b[:,3]).float().unsqueeze(1)
    if task==4:return ((b[:,0]+b[:,1]+b[:,2])>=2).float().unsqueeze(1)
    if task==5:return (b[:,0]^b[:,2]^b[:,3]).float().unsqueeze(1)
    raise ValueError('INVALID_TASK')


class Net(nn.Module):
    def __init__(self,seed):
        super().__init__()
        torch.manual_seed(seed+100)
        self.trunk=nn.Sequential(nn.Linear(20,40),nn.Tanh(),nn.Linear(40,24),nn.Tanh())
        self.heads=nn.ModuleList([nn.Linear(24,4)]+[nn.Linear(24,1) for _ in range(5)])
    def forward(self,x,t):return self.heads[t](self.trunk(x))


def trunk_digest(model):
    h=hashlib.sha256()
    for p in model.trunk.parameters():h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


class EWC:
    def __init__(self):
        self.mem=[]
        self.snapshot_seconds=0.0
        self.snapshot_label_bits=0
        self.snapshot_input_rows=0
    def snapshot(self,model,task,w,offset,seed):
        started=time.process_time()
        rng=torch.Generator().manual_seed(seed+task*100+93402)
        fisher=[torch.zeros_like(p) for p in model.trunk.parameters()]
        source=[p for p in model.trunk.parameters()]
        model.eval()
        for _ in range(4):
            x,b=sample(128,rng,w,offset)
            model.zero_grad(set_to_none=True)
            loss=F.binary_cross_entropy_with_logits(model(x,task),target(b,task))
            grads=torch.autograd.grad(loss,source)
            for acc,grad in zip(fisher,grads):acc+=grad.detach().square()/4
        # Rescale mean Fisher for understandable fixed penalty magnitude.
        scale=sum(f.mean().item() for f in fisher)/len(fisher)
        fisher=[f/(scale+1e-9) for f in fisher]
        self.mem.append((list(p.detach().clone() for p in source),fisher))
        self.snapshot_seconds += time.process_time()-started
        self.snapshot_label_bits += 4*128*(4 if task==0 else 1)
        self.snapshot_input_rows += 4*128
    def loss(self,model):
        penalty=torch.zeros(())
        params=list(model.trunk.parameters())
        for previous,fisher in self.mem:
            for p,anchor,fi in zip(params,previous,fisher):
                penalty=penalty+(fi*(p-anchor)**2).mean()
        return penalty


class GradientProjection:
    """Past-task output Jacobian subspace, retained without past examples."""
    def __init__(self):
        self.basis=[]
        self.snapshot_seconds=0.0
        self.stored_floats=0
        self.snapshot_input_rows=0

    def snapshot(self,model,task,w,offset,seed):
        start=time.process_time()
        g=torch.Generator().manual_seed(seed*181+task*901+12)
        x, _=sample(24,g,w,offset)
        params=list(model.trunk.parameters())
        model.eval()
        # One-task data only. For source observe each of four class channels.
        for row in range(24):
            model.zero_grad(set_to_none=True)
            y=model(x[row:row+1],task)
            channels=range(4) if task==0 and row<12 else (row % 4,) if task==0 else (0,)
            for channel in channels:
                grad=torch.autograd.grad(y[0,channel],params,retain_graph=True)
                v=torch.cat([p.detach().reshape(-1) for p in grad])
                for q in self.basis:
                    v=v-q*(v@q)
                scale=v.norm()
                if scale>.0001:
                    self.basis.append((v/scale).detach())
        self.snapshot_seconds+=time.process_time()-start
        self.snapshot_input_rows+=24
        self.stored_floats=sum(t.numel() for t in self.basis)

    def protect_step(self,params,before):
        if not self.basis:return
        delta=torch.cat([(p.detach()-prev).flatten() for p,prev in zip(params,before)])
        for q in self.basis:
            delta=delta-q*(delta@q)
        off=0
        with torch.no_grad():
            for p,prev in zip(params,before):
                n=p.numel();p.copy_(prev+delta[off:off+n].reshape_as(p));off+=n


def acc(model,task,x,bits):
    model.eval()
    with torch.no_grad():
        pred=(model(x,task)>0).long()
        gold=target(bits,task).long()
        return float((pred==gold).float().mean())


def train_task(model,task,method,seed,w,offset,ewc=None,proj=None,steps=120,source=False):
    rng=torch.Generator().manual_seed(seed*1111+task*113+31)
    # Old heads never update; a new head plus the same shared trunk are updated.
    trainable=list(model.heads[task].parameters())
    if method != 'frozen' or task == 0:
        trainable+=list(model.trunk.parameters())
    optim=torch.optim.AdamW(trainable,lr=.009,weight_decay=0)
    tr_before=trunk_digest(model)
    begin=time.process_time()
    for _ in range(steps):
        x,bits=sample(BATCH,rng,w,offset)
        out=model(x,task)
        loss=F.binary_cross_entropy_with_logits(out,target(bits,task))
        if method=='ewc' and task>0 and ewc is not None:loss+=.08*ewc.loss(model)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        before=[p.detach().clone() for p in model.trunk.parameters()] if method=='projected' and task>0 else None
        optim.step()
        if before is not None:
            proj.protect_step(list(model.trunk.parameters()), before)
    seconds=time.process_time()-begin
    return {'task':task,'updates':steps,'supervised_binary_labels':steps*BATCH*(4 if task==0 else 1),
            'cpu_seconds':seconds,'trunk_changed':tr_before!=trunk_digest(model),
            'backprop_parameters':sum(p.numel() for p in trainable)}


def run_seed(seed):
    if type(seed) is not int or seed not in DEV_SEEDS or seed in PROTECTED_REPO_SEEDS:
        raise ValueError('DEVELOPMENT_SEED_ONLY')
    torch.set_num_threads(2)
    w,offset=generator(seed)
    tg=torch.Generator().manual_seed(seed*31+87665)
    testx,testb=sample(HELDOUT,tg,w,offset)
    results={}
    for method in ('naive','ewc','frozen','scratch_independent','projected'):
        model=Net(seed)
        ewc=EWC()
        proj=GradientProjection()
        history=[];cost=[]
        for task in range(6):
            if method=='scratch_independent' and task>0:
                # A new independently initialized trunk; previous task models
                # are retained separately, no shared plasticity and no replay.
                if task==1:independent=[];independent.append(copy.deepcopy(model))
                model=Net(seed+task*10001)
            m='naive' if method=='scratch_independent' else method
            stats=train_task(model,task,m,seed,w,offset,ewc,proj=proj,steps=SOURCE_STEPS if task==0 else NEW_STEPS)
            if method=='ewc':ewc.snapshot(model,task,w,offset,seed)
            if method=='projected':proj.snapshot(model,task,w,offset,seed)
            if method=='scratch_independent' and task>0:
                independent.append(copy.deepcopy(model))
                scores=[acc(independent[i],i,testx,testb) for i in range(task+1)]
            else:scores=[acc(model,i,testx,testb) for i in range(task+1)]
            history.append(scores);cost.append(stats)
        net_float_parameters=sum(p.numel() for p in model.parameters())
        kept_model_copies=6 if method=='scratch_independent' else 1
        extra_evidence_floats=sum(2*sum(p.numel() for p in snap[0]) for snap in ewc.mem)
        # The above EWC memory counts stored trunk snapshots plus Fisher values.
        results[method]={'history':history,'cost':cost,
                         'retained_model_copies':kept_model_copies,
                         'retained_model_parameter_floats':kept_model_copies*net_float_parameters,
                         'ewc_snapshot_parameter_floats':extra_evidence_floats,
                         'projection_basis_parameter_floats':proj.stored_floats,
                         'auxiliary_supervised_label_bits':ewc.snapshot_label_bits,
                         'auxiliary_unlabelled_input_rows':ewc.snapshot_input_rows+proj.snapshot_input_rows,
                         'final_old_source_acc':history[-1][0],
                         'final_all_acc':history[-1],
                         'all_mastered_at_95pct':all(s>=.95 for s in history[-1]),
                         'all_mastered_at_98pct':all(s>=.98 for s in history[-1]),
                         'total_steps':sum(c['updates'] for c in cost),
                         'total_binary_labels':sum(c['supervised_binary_labels'] for c in cost)+ewc.snapshot_label_bits,
                         'total_cpu_seconds':sum(c['cpu_seconds'] for c in cost)+ewc.snapshot_seconds+proj.snapshot_seconds,
                         'shared_trunk_updates_on_new_tasks':sum(c['trunk_changed'] for c in cost[1:]),
                         'stored_projection_floats':proj.stored_floats,
                         'projection_snapshot_seconds':proj.snapshot_seconds}
    return {'seed':seed,'tasks':TASKS,'results':results}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=list(DEV_SEEDS))
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if any(type(s) is not int or s not in DEV_SEEDS for s in a.seeds):
        raise ValueError('SEALED_OR_UNREGISTERED_SEED')
    r={'experiment':'V57_INDEPENDENT_SYNTHETIC_SHARED_WEIGHT_REHEARSAL_FREE',
       'environment':{'python':platform.python_version(),'torch':torch.__version__},
       'seed_records':[run_seed(s) for s in a.seeds],
       'limitations':['Synthetic fixed four latent binary factors; teacher supplies task labels',
                      'XOR and majority are engineered, not discovered families',
                      'No previous task data used during later task training, Fisher uses task data at task completion',
                      'No task-label budget reduction or validation-selected early stopping',
                      'Independent scratch control retains six separately stored models; model parameter memory is charged, optimizer-state memory is not',
                      'All methods train for 760 updates; no declining skill acquisition cost',
                      'SGD optimizer state, evaluation CPU time and data generation overhead omitted from total training CPU',
                      'EWC Fisher uses extra current-task labels; projection snapshots use only unlabeled current-task inputs',
                      'This is NOT the locked native V46/V47/V56 source or sealed confirmation']}
    dst=Path(a.output);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text(json.dumps(r,indent=2)+'\n')
    for s in r['seed_records']:
        print(s['seed'],{m:[round(x,3) for x in d['final_all_acc']] for m,d in s['results'].items()},flush=True)

if __name__=='__main__':main()
