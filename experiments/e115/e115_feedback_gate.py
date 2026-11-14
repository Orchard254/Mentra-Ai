"""E115 research: train from successful and harmful E112 cross-skill advice.

No ancestral weights updated. No gold given to candidate proposer or inference.
All thresholds selected on TRAIN/DEV; E114 heldout and confirmation never used
in this script for selecting model hyperparameters or thresholds.
"""
from __future__ import annotations
import os,sys,time,random,json,hashlib,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mentra_e114'))
from e114_help_router import (torch,nn,F, SEEDS,load_parents,load_memory,choose_word_splits,generated_decodes,
 add_memory_proposals,fingerprint,old_snapshot,assert_equal_snapshots,baseline_outputs,evaluate,sha_json,
 prepare_dataset,base_features,candidate_features,apply_policy)

FEATS=15
class FeedbackGate(nn.Module):
    """New ask and accept policies, trained only on verified outcomes."""
    def __init__(self):
        super().__init__()
        self.ask=nn.Sequential(nn.Linear(9,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1))
        self.accept=nn.Sequential(nn.Linear(FEATS,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1))
    def forward(self,a,b):return self.ask(a).flatten(),self.accept(b).flatten()

def feedback_train(rows,seed,epochs=400):
    torch.manual_seed(seed+115000)
    net=FeedbackGate()
    a=torch.tensor([r['ask_features'] for r in rows],dtype=torch.float32)
    b=torch.tensor([r['accept_features'] for r in rows],dtype=torch.float32)
    y=torch.tensor([r['help_correct'] for r in rows],dtype=torch.float32)
    proposed=torch.tensor([r['proposal'] is not None for r in rows],dtype=torch.bool)
    damaging=torch.tensor([r['proposal_damaging'] for r in rows],dtype=torch.float32)
    # Weights are set before examining TEST/CONFIRMATION. Genuine damaging feedback
    # is 6x stronger than neutral negative; positive repairs are 2.5x stronger.
    ask_weight=torch.where(y>0,2.5,torch.where(damaging>0,6.0,1.0))
    accept_weight=torch.where(y>0,2.5,torch.where(damaging>0,6.0,1.0))
    optim=torch.optim.AdamW(net.parameters(),lr=0.005,weight_decay=0.001)
    for _ in range(epochs):
        ask,accept=net(a,b)
        la=(F.binary_cross_entropy_with_logits(ask,y,reduction='none')*ask_weight).mean()
        lb=(F.binary_cross_entropy_with_logits(accept[proposed],y[proposed],reduction='none')*accept_weight[proposed]).mean()
        loss=la+lb
        optim.zero_grad(set_to_none=True);loss.backward();optim.step()
    net.eval().requires_grad_(False)
    return net,{'trained_examples':len(rows),'helpful':int(y.sum()),'harmful':int(damaging.sum()),
      'proposals':int(proposed.sum()),'updates':epochs,'loss':round(loss.item(),6)}

def scores(net,rows):
    with torch.no_grad():
        a=torch.tensor([r['ask_features'] for r in rows],dtype=torch.float32)
        b=torch.tensor([r['accept_features'] for r in rows],dtype=torch.float32)
        z,q=net(a,b)
        return z.sigmoid().tolist(),q.sigmoid().tolist()

def apply(rows,model,ta,tb):
    ask,accept=scores(model,rows)
    pred,q,c=apply_policy(rows,ask,accept,ta,tb)
    return pred,evaluate(rows,pred,q,c),[{'gold':r['gold'],'observed':r['observed'],'candidate':r['candidate'],
        'kind':r['kind'],'ask':round(x,5),'accept':round(y,5),'prediction':p,
        'old_correct':r['gold']==r['observed'],'new_correct':r['gold']==p}
        for r,x,y,p in zip(rows,ask,accept,pred)]

def tune(net,dev):
    a,b=scores(net,dev)
    best=None
    for ta in [0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7]:
      for tb in [0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7]:
        pred,q,c=apply_policy(dev,a,b,ta,tb)
        m=evaluate(dev,pred,q,c)
        # primary objective repairs, protect correct answers (10x penalty)
        obj=m['repaired']-10*m['broken']-0.005*q
        key=(round(obj,6),-m['broken'],-q,ta+tb)
        if best is None or key>best[0]:best=(key,ta,tb,m)
    return best[1],best[2],best[3]

def baselines(rows):
    bas=baseline_outputs(rows)
    return {'unchanged':evaluate(rows,[r['observed'] for r in rows]),
      **{k:evaluate(rows,v) for k,v in bas.items()},
      'ideal_oracle_NOT_DEPLOYABLE':evaluate(rows,[r['candidate'] if r['help_correct'] else r['observed'] for r in rows])}

def produce_rows(seed,splits):
    parents,old_hashes,_,known=load_parents(seed)
    source,recognizer,pos,reverse,router,cloze=parents
    src2,memory,bank=load_memory(seed)
    assert fingerprint(source)==fingerprint(src2)
    old_models=dict(zip(('source','recognizer','pos','reverse','router','cloze'),parents))|{'memory':memory}
    assert all(not p.requires_grad for model in old_models.values() for p in model.parameters())
    fps={n:fingerprint(m) for n,m in old_models.items()}
    old_output=old_snapshot(parents,known)
    bankset=set(bank)
    def rows_for(part):
      sample=[]
      for typ,words in splits[part].items():
        aug=5 if part!='confirmation' else 3
        rs=generated_decodes(words,source,reverse,114130+seed*3+('train','dev','test','confirmation').index(part)*100+(typ=='oov'),aug_known=aug,aug_oov=3,bank=bankset)
        add_memory_proposals(rs,source,memory,bank)
        sample+=rs
      return sample
    return rows_for,parents,old_models,old_output,fps,bankset,known

def historical(seed,parents,old_models,bank):
    # Natural outputs, including the genuine E109 failure of seed1302/1303.
    data,_=prepare_dataset(81109+seed-1301)
    rows=generated_decodes(data['heldout_real']+data['heldout_nonce'],parents[0],parents[3],
                           seed,aug_known=0,aug_oov=0,bank=bank)
    add_memory_proposals(rows,parents[0],old_models['memory'],sorted(bank))
    return rows

def run(seed=1301,output=None,epochs=400):
    torch.set_num_threads(1)
    output=Path(output or HERE/'results')/f'seed_{seed}';output.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter()
    # Identity sets were generated and published in E114 before this E115 experiment.
    _,_,bank=load_memory(seed)
    splits=choose_word_splits(bank)
    dataset,parents,mods,snapshot,fps,bankset,known=produce_rows(seed,splits)
    train=dataset('train');dev=dataset('dev')
    net,training=feedback_train(train,seed,epochs)
    ta,tb,dev_score=tune(net,dev)
    all_scores={};data_hashes={}
    for name in ('train','dev','test','confirmation'):
       rows={'train':train,'dev':dev}.get(name) or dataset(name)
       data_hashes[name]=sha_json([{'gold':r['gold'],'observed':r['observed'],'kind':r['kind']} for r in rows])
       for cohort in ('known','oov') if name in ('test','confirmation') else ('all',):
           cur=[r for r in rows if (r['gold'] in bankset)==(cohort=='known')] if cohort!='all' else rows
           pred,metrics,cases=apply(cur,net,ta,tb)
           all_scores[f'{name}_{cohort}']={'model':metrics,'baselines':baselines(cur),'cases':cases if name in ('test','confirmation') else None,
                       'repaired_examples':[{'gold':r['gold'],'observed':r['observed'],'candidate':r['candidate'],'kind':r['kind']} for r,p in zip(cur,pred) if r['observed']!=r['gold'] and p==r['gold']][:12],
                       'broken_examples':[{'gold':r['gold'],'observed':r['observed'],'candidate':r['candidate'],'kind':r['kind']} for r,p in zip(cur,pred) if r['observed']==r['gold'] and p!=r['gold']][:12]}
    hist=historical(seed,parents,mods,bankset)
    pred,metric,cases=apply(hist,net,ta,tb)
    all_scores['historical_greedy']={'model':metric,'baselines':baselines(hist),
                                   'cases':[c for c in cases if c['gold']!=c['observed'] or c['observed']!=c['prediction']]}
    assert fps=={n:fingerprint(m) for n,m in mods.items()}
    assert_equal_snapshots(snapshot,old_snapshot(parents,known))
    assert all(not p.requires_grad for m in mods.values() for p in m.parameters())
    report={'experiment':'E115_FEEDBACK_LEARNING_CROSS_SKILL_REPAIR','seed':seed,
      'scope':'E106 SURROGATE checkpoint lineage; NOT official Mentra Academy/E105','old_frozen_parameters':sum(p.numel() for m in mods.values() for p in m.parameters()),
      'new_parameters':sum(p.numel() for p in net.parameters()),'frozen_fingerprints':fps,
      'parents_unchanged':True,'gate_fingerprint':fingerprint(net),'train':training,
      'thresholds_DEV_only':{'request':ta,'accept':tb,'dev_metrics':dev_score},
      'dataset_hashes':data_hashes,'split_hash':sha_json(splits),'scores':all_scores,'seconds':round(time.perf_counter()-t0,2),
      'disclosures':['Seed E114 word splits reused. Heldout identities not used for training, but E114 test results known from earlier research.',
                     'Artificial one-token errors dominate data; only historical_greedy reflects natural E109 mistakes.',
                     'Frozen E112 bank includes all known candidate targets, including gate heldout identities.',
                     'Proposal generation is still hand-coded. Feedback must be verified externally for training.',
                     'No independent blind exam and ordinary exact string reverse is 100%.']}
    torch.save({'state':net.state_dict(),'seed':seed,'fingerprint':fingerprint(net),'frozen_fingerprints':fps,
               'request_threshold':ta,'accept_threshold':tb},output/'feedback_gate.pt')
    reread=torch.load(output/'feedback_gate.pt',weights_only=True)
    fresh=FeedbackGate();fresh.load_state_dict(reread['state']);assert fingerprint(fresh)==reread['fingerprint']
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print(seed,'params',report['new_parameters'],'thresholds',ta,tb,'training',training,flush=True)
    for k in ('test_known','test_oov','confirmation_known','confirmation_oov','historical_greedy'):
       t=all_scores[k]; print(k,t['model'],'E113',t['baselines']['e113_fixed_gate'],flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=1301);p.add_argument('--epochs',type=int,default=400)
    a=p.parse_args();run(a.seed,epochs=a.epochs)