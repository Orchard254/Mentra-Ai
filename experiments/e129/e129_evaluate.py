"""E129 STRICT third-world evaluation. Never used by e129_calibration.py.
Only after all three E129 checkpoint thresholds saved. Tests four controls on
new independently coded synthetic generator with completely new random seeds.
"""
import hashlib,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import binom
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'mentra_e128')]
import e129_calibration as C
import e129_sealed_world as SEALED
import e128_intervention as E128
SEED_EVAL=1900473
MODES=SEALED.MODES
METHODS=('old_e128','e129_neural','logistic_control','exact_binomial','neural_plus_exact')

def new_stats():return {'networks':0,'exact_whole_graph':0,'true_direct_edges':0,'asserted_true_edges':0,
  'asserted_false_edges':0,'no_copy_networks_with_false_assertion':0,'any_false_networks':0,'abstained_pairs':0,
  'total_pairs':0,'total_true_links_not_asserted':0,'copy_networks_all_correct':0}

def compute(seed,per_mode=90):
    assert hashlib.sha256((HERE/'e129_sealed_world.py').read_bytes()).hexdigest() == (
        '2337785cf5b7796b1fc41339e6fcd7059e20561c25f55c6cb940d79859da36fa')
    old,_=E128.load(seed);model,ck=C.load(seed)
    assert C.fingerprint(old)==ck['old_e128_fingerprint']
    assert ck['sealed_generator_sha256_before_training']==hashlib.sha256((HERE/'e129_sealed_world.py').read_bytes()).hexdigest()
    coef=np.asarray(ck['logistic_coef'],np.float64)[0];intercept=float(ck['logistic_intercept'][0])
    stats={mode:{name:new_stats() for name in METHODS} for mode in MODES}
    errors={mode:{name:[] for name in METHODS} for mode in MODES}
    draws={}
    for mindex,mode in enumerate(MODES):
        rng=np.random.default_rng(SEED_EVAL+seed*5411+mindex*13417)
        for episode in range(per_mode):
            c=SEALED.world(rng,mode)
            pairs,X,counts,ps,z=C.extract(c,old)
            assert len(pairs)==20
            with torch.no_grad(): p=torch.sigmoid(model(torch.from_numpy(X))).numpy()
            ls=X.astype(np.float64)@coef+intercept
            logit=1/(1+np.exp(-np.clip(ls,-100,100)))
            oldcopy=1-X[:,18]  # q[0] is index 18
            minp=ps.min(1)
            nmin=counts[np.arange(len(pairs)),np.argmin(ps,axis=1)]
            alpha=ck['hybrid_gate']['maximum_exact_p']
            preds={
              'old_e128':oldcopy>=.5,
              'e129_neural':p>=ck['thresholds']['e129_neural']['threshold'],
              'logistic_control':logit>=ck['thresholds']['logistic_control']['threshold'],
              'exact_binomial':minp<alpha,
              'neural_plus_exact':(p>=ck['thresholds']['e129_neural']['threshold']) & (minp<alpha) & (nmin>=ck['hybrid_gate']['min_support_n'])
            }
            true=np.asarray([c.parents[b]==a for a,b in pairs],bool)
            assert mode not in ('no_copy','leak','near_unobservable') or not true.any()
            for name,pred in preds.items():
                z=stats[mode][name];z['networks']+=1
                tp=int((pred&true).sum());fp=int((pred&~true).sum());fn=int((~pred&true).sum());
                z['true_direct_edges']+=int(true.sum());z['asserted_true_edges']+=tp
                z['asserted_false_edges']+=fp;z['total_true_links_not_asserted']+=fn
                z['abstained_pairs']+=int((~pred).sum());z['total_pairs']+=len(pred)
                z['exact_whole_graph']+=int(np.array_equal(pred,true))
                z['any_false_networks']+=int(fp>0)
                if mode in ('no_copy','leak','near_unobservable'):z['no_copy_networks_with_false_assertion']+=int(fp>0)
                else:z['copy_networks_all_correct']+=int(tp==int(true.sum()) and fp==0)
                if (fp>0 or fn>0) and len(errors[mode][name])<3:
                    errors[mode][name].append({'episode':episode,'true':int(true.sum()),'tp':tp,'fp':fp,'fn':fn,
                       'probe_rate':round(float((c.probes>=0).mean()),3),
                       'asserted':[[int(a),int(b)] for (a,b),ok in zip(pairs,pred) if ok]})
        print('E129 test',seed,mode,
          'new_tp_fp',stats[mode]['e129_neural']['asserted_true_edges'],stats[mode]['e129_neural']['asserted_false_edges'],
          'old_fp',stats[mode]['old_e128']['asserted_false_edges'],
          'exact_tp_fp',stats[mode]['exact_binomial']['asserted_true_edges'],stats[mode]['exact_binomial']['asserted_false_edges'],flush=True)
    assert C.fingerprint(old)==ck['old_e128_fingerprint']
    return {'seed':seed,'per_mode':per_mode,'sealed_sha256':hashlib.sha256((HERE/'e129_sealed_world.py').read_bytes()).hexdigest(),
            'saved_model_fingerprint':ck['fingerprint'],'fixed_thresholds':ck['thresholds'],
            'modalities':stats,'failure_samples':errors}

def summarize(reports):
    pooled={m:{k:new_stats() for k in METHODS} for m in MODES}
    for rep in reports:
        for mode in MODES:
            for name in METHODS:
                for key,value in rep['modalities'][mode][name].items():pooled[mode][name][key]+=value
    allm={name:new_stats() for name in METHODS}
    for mode in MODES:
        for name in METHODS:
            for key,value in pooled[mode][name].items():allm[name][key]+=value
    return {'overall':allm,'by_mode':pooled}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--per-mode',type=int,default=90)
    a=p.parse_args();reports=[compute(s,a.per_mode) for s in C.SEEDS]
    root=HERE/'results'
    for rep in reports:(root/f"seed_{rep['seed']}_heldout.json").write_text(json.dumps(rep,indent=2))
    result={'design':'SEALED third simulator (author-created, not externally authored)',
       'environment':'identical frozen three models and DEV-only selected thresholds',
       'evaluated_networks':len(reports)*a.per_mode*len(MODES),
       'per_mode_networks':len(reports)*a.per_mode,'frozen_seeds':list(C.SEEDS),
       'test_world_sha256':reports[0]['sealed_sha256'],
       **summarize(reports)}
    (root/'heldout_summary.json').write_text(json.dumps(result,indent=2))
    print('OVERALL',json.dumps(result['overall'],indent=2),flush=True)