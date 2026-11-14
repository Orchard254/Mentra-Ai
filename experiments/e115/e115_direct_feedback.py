"""E115 alternative: direct candidate accept/reject from externally verified outcomes.
This is a prespecified development-arm comparison with separate train/dev thresholds.
"""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from e115_feedback_gate import *

class DirectFeedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(15,16),nn.Tanh(),nn.Linear(16,8),nn.Tanh(),nn.Linear(8,1))
    def forward(self,x):return self.net(x).flatten()

def train_direct(rows,seed,epochs=400):
    torch.manual_seed(seed+115200)
    net=DirectFeedback()
    rs=[r for r in rows if r['candidate'] is not None]
    x=torch.tensor([r['accept_features'] for r in rs],dtype=torch.float32)
    y=torch.tensor([r['help_correct'] for r in rs],dtype=torch.float32)
    harm=torch.tensor([r['proposal_damaging'] for r in rs],dtype=torch.float32)
    weight=torch.where(y>0,2.0,torch.where(harm>0,5.0,2.0))
    opt=torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.001)
    for _ in range(epochs):
        z=net(x)
        loss=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*weight).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    net.eval().requires_grad_(False)
    return net,{'trained_on_proposals':len(rs),'helpful':int(y.sum()),'harmful':int(harm.sum()),'loss':round(loss.item(),6)}

def direct_scores(net,rows):
    with torch.no_grad():
        x=torch.tensor([r['accept_features'] for r in rows],dtype=torch.float32)
        return net(x).sigmoid().tolist()

def direct_apply(rows,values,threshold):
    pred=[r['candidate'] if r['candidate'] is not None and p>=threshold else r['observed'] for r,p in zip(rows,values)]
    return pred,evaluate(rows,pred,queries=sum(r['candidate'] is not None for r in rows),changes=sum(a!=b for a,b in zip(pred,[r['observed'] for r in rows])))

def tune(net,dev):
    vals=direct_scores(net,dev)
    best=None
    for threshold in (.03,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.7,.8,.85,.9,.95):
        pred,res=direct_apply(dev,vals,threshold)
        utility=res['repaired']-10*res['broken']-0.005*res['changed']
        cand=(round(utility,6),-res['broken'],res['repaired'],threshold)
        if best is None or cand>best[0]:best=(cand,threshold,res)
    return best[1],best[2]

def run_direct(seed=1301,output=None,epochs=400):
    torch.set_num_threads(1)
    output=Path(output or HERE/'results_direct')/f'seed_{seed}';output.mkdir(parents=True,exist_ok=True)
    _,_,bank=load_memory(seed);splits=choose_word_splits(bank)
    dataset,parents,mods,snapshot,fps,bankset,known=produce_rows(seed,splits)
    train=dataset('train');dev=dataset('dev')
    net,traininfo=train_direct(train,seed,epochs)
    threshold,dev_perf=tune(net,dev)
    print('direct',seed,'threshold',threshold,'dev',dev_perf,'train',traininfo,flush=True)
    output_scores={}
    for name in ('test','confirmation'):
      rows=dataset(name)
      for cohort in ('known','oov'):
        subset=[r for r in rows if (r['gold'] in bankset)==(cohort=='known')]
        pred,perf=direct_apply(subset,direct_scores(net,subset),threshold)
        output_scores[f'{name}_{cohort}']={'direct':perf,'controls':baselines(subset),
          'changed_cases':[{'gold':r['gold'],'observed':r['observed'],'candidate':r['candidate'],'pred':p} for r,p in zip(subset,pred) if p!=r['observed']][:20]}
    hist=historical(seed,parents,mods,bankset)
    pred,perf=direct_apply(hist,direct_scores(net,hist),threshold)
    output_scores['historical_greedy']={'direct':perf,'controls':baselines(hist),
        'wrong':[{'gold':r['gold'],'observed':r['observed'],'candidate':r['candidate'],'pred':p,'score':v} for r,p,v in zip(hist,pred,direct_scores(net,hist)) if r['gold']!=r['observed']]}
    assert fps=={n:fingerprint(m) for n,m in mods.items()}
    assert_equal_snapshots(snapshot,old_snapshot(parents,known))
    assert all(not p.requires_grad for m in mods.values() for p in m.parameters())
    report={'experiment':'E115_direct_candidate_feedback','seed':seed,'params':sum(p.numel() for p in net.parameters()),
      'training':traininfo,'threshold_selected_on_dev':threshold,'dev_metrics':dev_perf,
      'new_head_sha':fingerprint(net),'parent_fingerprints':fps,'parents_unchanged':True,'scores':output_scores}
    torch.save({'state':net.state_dict(),'seed':seed,'fingerprint':fingerprint(net),
                'threshold':threshold,'parent_fingerprints':fps},output/'direct_feedback.pt')
    (output/'report.json').write_text(json.dumps(report,indent=2))
    for k,v in output_scores.items():print('DIRECT',seed,k,v['direct'],'E113',v['controls']['e113_fixed_gate'],flush=True)
    return report

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=1301);p.add_argument('--epochs',type=int,default=400);a=p.parse_args()
 run_direct(a.seed,epochs=a.epochs)