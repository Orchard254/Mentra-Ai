"""Independent E127 generator, frozen E124 trust. No group labels for threshold fit.
All trust decision cutoffs tuned on separate DEV *current verified answers*,
never on withheld TEST answers or latent source graph identities.
"""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'mentra_e126'),str(ROOT/'mentra_e125'),str(ROOT/'mentra_e124')]
import e127_temporal as M
import e127_controls as C
import e126_unsupervised as E
import e125_hidden_copies as P
import e124_trust as T
from e127_world import networks
from e119_relational_transfer import fingerprint
METHODS=('new_temporal','old_E126','lag_bayes','independent','oracle_privileged')

def groups(cases,new,old):
    out={k:[] for k in METHODS}
    for c in cases:
        g,_=M.temporal_group(c,new)
        feat,pairs=E.sym_features(c.historical,c.verified)
        with torch.no_grad():q=old(torch.from_numpy(feat)).numpy()
        o=P.cluster(len(c.current),pairs,q>=.50)
        s,_=C.no_label_lag_bayes(c)
        out['new_temporal'].append(g);out['old_E126'].append(o);out['lag_bayes'].append(s)
        out['independent'].append(list(range(len(c.current))))
        out['oracle_privileged'].append([int(k) for k in c.roots])
    return out

def run(n=120,dev_n=240):
    torch.set_num_threads(1)
    runs=[]
    for seed in M.SEEDS:
        new,ck=M.load(seed);old,oldck=E.load(seed);trust,tck=T.load(seed)
        before=(fingerprint(old),fingerprint(trust),fingerprint(new))
        # Development generator RNG never overlaps test. Group labels never used to pick thresholds.
        dev=[networks(seed*791+10001+i*17,dev_n//len(M.MODES),m) for i,m in enumerate(M.MODES)]
        dev=[c for part in dev for c in part];dgroups=groups(dev,new,old)
        truth=np.asarray([c.gold for c in dev]);thresholds={}
        for k,g in dgroups.items():
            p=P.scored_e124(trust,dev,g)
            thresholds[k]=float(T.choose_threshold(p,truth))
        result={'seed':seed,'method_thresholds_dev_only':thresholds,'tests':{},'frozen':before}
        for j,mode in enumerate(M.MODES):
            cases=networks(seed*327+71+103*j,n,mode,H=80)
            gg=groups(cases,new,old);y=np.asarray([c.gold for c in cases]);e={}
            for k,g in gg.items():
                p=P.scored_e124(trust,cases,g)
                metric=T.metrics(p,y,thresholds[k])
                e[k]=dict(utility=metric['utility'],correct=metric['correct'],wrong=metric['wrong'],abstained=metric['abstained'],
                          full_groups=E.exact_groups(cases,g),total=n)
            result['tests'][mode]=e
            print(seed,mode,[(k,v['utility'],v['correct'],v['wrong'],v['abstained']) for k,v in e.items()],flush=True)
        assert before==(fingerprint(old),fingerprint(trust),fingerprint(new))
        runs.append(result)
    (HERE/'results'/'downstream.json').write_text(json.dumps({'runs':runs,'notes':'Decision thresholds selected on separate E127-generated verified current-answer DEV labels; no withheld TEST truth used. Origin groups never used by non-oracle groupers.'},indent=2))
if __name__=='__main__':run()