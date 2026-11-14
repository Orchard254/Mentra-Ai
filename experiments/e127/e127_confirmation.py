"""Post-training independent RNG confirmation (same authored generator family).
No further training, thresholds, hyperparameter adjustment or model selection here.
Not an external or sealed benchmark.
"""
from pathlib import Path
import json,torch,numpy as np
import e127_temporal as M
import e127_controls as C
import e126_unsupervised as E
import e125_hidden_copies as P
from e127_world import networks
HERE=Path(__file__).resolve().parent

def run(n=140):
    torch.set_num_threads(1)
    ans=[]
    for seed in M.SEEDS:
        m,ck=M.load(seed);old,oldck=E.load(seed)
        report={'seed':seed,'model_fingerprint':ck['fingerprint'],'frozen_E126':oldck['fingerprint'],'tests':{}}
        for j,mode in enumerate(M.MODES):
            cases=networks(seed*991+100000+173*j,n,mode,H=80)
            vals={'new_E127':[],'frozen_E126':[],'fixed_lag_likelihood':[],
                  'independent':[],'E127_conservative_posthoc_q70':[]}
            for x in cases:
                g,conf=M.temporal_group(x,m)
                vals['new_E127'].append(g)
                vals['E127_conservative_posthoc_q70'].append(M.temporal_group(x,m,.70)[0])
                f,p=E.sym_features(x.historical,x.verified)
                with torch.no_grad():q=old(torch.from_numpy(f)).numpy()
                vals['frozen_E126'].append(P.cluster(len(x.current),p,q>=.5))
                vals['fixed_lag_likelihood'].append(C.no_label_lag_bayes(x)[0])
                vals['independent'].append(list(range(len(x.current))))
            report['tests'][mode]={k:{'correct':E.exact_groups(cases,v),'total':n,
                                     'pair_f1':E.pair_f1(cases,v)['f1']} for k,v in vals.items()}
            print('confirmation',seed,mode,[(k,v['correct']) for k,v in report['tests'][mode].items()],flush=True)
        ans.append(report)
    summary={'comment':'Fresh RNG evaluation after saved checkpoints and posthoc controls. SAME authored simulator family; not externally sealed.',
             'runs':ans}
    (HERE/'results'/'confirmation.json').write_text(json.dumps(summary,indent=2))
    return summary
if __name__=='__main__':run()