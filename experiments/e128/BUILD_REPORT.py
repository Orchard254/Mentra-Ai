"""Deterministically summarize original and post-hoc E128 evaluations."""
from __future__ import annotations
import json,hashlib
from pathlib import Path
from collections import defaultdict
HERE=Path(__file__).resolve().parent
SEEDS=(1301,1302,1303)
def combine(filepattern,groupkey,methodkey):
    pool={}
    for seed in SEEDS:
        j=json.loads((HERE/'results'/filepattern.format(seed)).read_text())
        groups=j[groupkey]
        for g,entry in groups.items():
            methods=entry[methodkey]
            dst=pool.setdefault(g,{'n':0,'methods':{}})
            dst['n']+=entry['n'] if 'n' in entry else entry['networks']
            for name,data in methods.items():
                target=dst['methods'].setdefault(name,{})
                for key,val in data.items():
                    if isinstance(val,(int,float)):target[key]=target.get(key,0)+val
    return pool
main=combine('seed_{}_report.json','modes','stats')
challenge=combine('challenge_{}.json','conditions','metrics')
controls=combine('controls_{}.json','conditions','metrics')
con=json.loads((HERE/'results'/'confirmation.json').read_text())
confirmation={}
for run in con['runs']:
    for mode,info in run['conditions'].items():
        slot=confirmation.setdefault(mode,{'n':0,'methods':{}});slot['n']+=info['networks']
        for name,mt in info['metrics'].items():
            d=slot['methods'].setdefault(name,{})
            for k,v in mt.items():d[k]=d.get(k,0)+v

frozen=json.loads((HERE/'parent_checkpoint_hashes.json').read_text())
ck=[]
for seed in SEEDS:
    import torch
    j=torch.load(HERE/'results'/f'seed_{seed}_intervention.pt',weights_only=True,map_location='cpu')
    ck.append(dict(seed=seed,fingerprint=j['fingerprint'],trainable=j['trainable'],best_step=j['best_step'],
                   dev_nll=j['dev_predictive_nll'],file_sha256=hashlib.sha256((HERE/'results'/f'seed_{seed}_intervention.pt').read_bytes()).hexdigest()))
report=dict(title='E128 randomized canary intervention; learned directional copying inference',
  primary=main,posthoc_strong_bayes_comparison=controls,
  post_training_confirmation_same_generator=confirmation,
  different_posthoc_challenge_generator=challenge,
  checkpoints=ck,frozen_parent_hashes=frozen,
  boundaries=['No source-copy labels used for E128 training; randomized probes and verified historical truths are supplied.',
              'The original synthetic world uses 90% probe opportunities; the different generator uses only 45%.',
              'The comparison and challenge generator were authored AFTER initial primary results; not independently sealed.',
              'E128 loses most complete no-copy cases under sparse interventions, making its confident graph attribution unsafe.',
              'E128 trained with one-hop copying and cannot reliably handle transitive edges or unobserved shared probe leakage.',
              'Exact randomization p-values are more conservative and substantially safer under sparse no-copy tests.',
              'The true causal graph is only an evaluation oracle; graph direction is not causally identifiable if probe isolation fails.',
              'Prior models are E106 surrogate research lineage, not official Academy; parent weights kept frozen.',
              'The data, interventions, verification truth and source reports are synthetic, not real-world sources.'])
(HERE/'results'/'summary.json').write_text(json.dumps(report,indent=2,sort_keys=True))
for header,d,method1,method2 in [
  ('PRIMARY',main,'neural','randomized_binomial'),
  ('CHALLENGE',challenge,'E128_neural','binomial_randomization'),
  ('CONFIRM',confirmation,'E128_learned','randomized_binomial')]:
 print(header)
 for m,z in d.items():
    a=z['methods'][method1];b=z['methods'][method2]
    print(m,'N=',z['n'],'E128',a['exact_directed_network'],'exact/binomial',b['exact_directed_network'],
          'FP',a['fp'],'FN',a['fn'])