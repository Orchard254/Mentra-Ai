"""CLI for a saved E127 model (without cheating on hidden groups)."""
from __future__ import annotations
import argparse,json,torch,numpy as np
from e127_world import generate,SCENARIOS
import e127_temporal as M
import e127_controls as C
import e126_unsupervised as E
import e124_trust as T
import e125_hidden_copies as P

def inspect(seed,mode,episode,audit=False,decision=True):
    torch.set_num_threads(1)
    rng=np.random.default_rng(seed*171+episode*97+1907)
    case,hidden=generate(rng,mode,H=80)
    model,ck=M.load(seed)
    baseline,_=C.no_label_lag_bayes(case)
    new,conf=M.temporal_group(case,model)
    old,_=E.load(seed)
    ff,pairs=E.sym_features(case.historical,case.verified)
    with torch.no_grad():oq=old(torch.from_numpy(ff)).numpy()
    earlier=P.cluster(5,pairs,oq>=.5)
    out={'seed':seed,'episode':episode,'mode':mode,
         'E127_groups':new,'E126_frozen_groups':earlier,'statistical_lag_groups':baseline,
         'E127_pair_dependence':list(map(lambda x:round(float(x),3),conf)),
         'current_report_bits':case.current.tolist(),
         'training_target':'only verified earlier historical reports, no source-group labels'}
    if decision:
        trust,_=T.load(seed)
        out['frozen_E124_probability_given_E127_groups']=round(float(P.scored_e124(trust,[case],[new])[0]),5)
    if audit:
        out['EVALUATION_ONLY_NOT_USED_FOR_INFERENCE']={'true_origin_groups':case.roots.tolist(),
             'parents':case.parents.tolist(),'delay_by_reporter':hidden['delays'],
             'true_current_answer':case.gold,'exact_E127_grouping':bool(E.exact_groups([case],[new]))}
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=1301,choices=M.SEEDS)
    p.add_argument('--mode',choices=SCENARIOS,default='delayed')
    p.add_argument('--episode',type=int,default=17)
    p.add_argument('--audit',action='store_true')
    args=p.parse_args()
    print(json.dumps(inspect(args.seed,args.mode,args.episode,args.audit),indent=2))