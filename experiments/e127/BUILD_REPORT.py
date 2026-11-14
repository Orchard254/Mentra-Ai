"""Build aggregate E127 evidence from saved measured JSON; does not rerun training."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
m=json.loads((ROOT/'results/summary.json').read_text())['runs']
b=json.loads((ROOT/'results/controls.json').read_text())['runs']
c=json.loads((ROOT/'results/confirmation.json').read_text())['runs']
d=json.loads((ROOT/'results/downstream.json').read_text())['runs']
modes=list(m[0]['tests'])
rows=[]
for mode in modes:
    rows.append({'test':mode,'n_main':540,
                 'E126_frozen':sum(x['tests'][mode]['E126_frozen']['exact_groups'] for x in m),
                 'E127_new':sum(x['tests'][mode]['E127_new']['exact_groups'] for x in m),
                 'E127_posthoc_q70':sum(x['tests'][mode]['E127_q70']['correct'] for x in b),
                 'statistical_lag':sum(x['tests'][mode]['lag_bayes']['correct'] for x in b),
                 'independent_all':sum(x['tests'][mode]['independent']['correct'] for x in b),
                 'n_confirmation':420,
                 'confirmation_E126':sum(x['tests'][mode]['frozen_E126']['correct'] for x in c),
                 'confirmation_E127':sum(x['tests'][mode]['new_E127']['correct'] for x in c),
                 'confirmation_statistical':sum(x['tests'][mode]['fixed_lag_likelihood']['correct'] for x in c),
                 'confirmation_E127_posthoc_q70':sum(x['tests'][mode]['E127_conservative_posthoc_q70']['correct'] for x in c),
                 'mean_test_utility_E127':round(sum(x['tests'][mode]['new_temporal']['utility'] for x in d)/3,5),
                 'mean_test_utility_lag_statistical':round(sum(x['tests'][mode]['lag_bayes']['utility'] for x in d)/3,5),
                 'mean_test_utility_independent':round(sum(x['tests'][mode]['independent']['utility'] for x in d)/3,5)})
paths=[]
for stage,name in [('e124','seed_1301_trust.pt'),('e125','seed_1301_copy.pt'),('e126','seed_1301_unsupervised.pt')]:
    p=BASE/f'mentra_{stage}'/'results'/name
    if p.exists():paths.append({'path':str(p.relative_to(BASE)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
for s in (1301,1302,1303):
 p=ROOT/'results'/f'seed_{s}_temporal.pt';paths.append({'path':str(p.relative_to(BASE)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
summary={'experiment':'E127','verdict':'new neural learned lagged dependencies but lost to nonneural baseline; common shocks and false copying remain',
 'source':'first independently implemented E127 simulator, still model-author-created and not externally blinded',
 'new_trainable_weights_per_seed':1756,'old_weights_frozen':True,
 'data':'3 model lineages × 6 conditions × 180 main networks + 140 post-training confirmation networks per condition',
 'seed_split':'training/development use different RNG from main test and post-training confirmation',
 'warnings':['E126 original pretraining and E127 investigation use simulator-generated binary data, not natural reports',
  'E127 architecture explicitly contains lag0/1/2 experts and pre-engineered time-alignment features',
  'E127 regression is not original E105 Academy checkpoint; E106 surrogate lineage',
  'the selected decision threshold 0.5 is fixed; other thresholds in controls are post-hoc',
  'statistical baseline devised after initial E127 accuracy inspected; its explicit cutoff is fixed, not test-label-selected',
  'same authored E127 generator family used for new head training and its tests',
  'correlation and common cause not causally identifiable from passive binary reports without additional interventions',
  'no repository CI run; all test results are local'],
 'rows':rows,'saved_checkpoint_hashes':paths}
(ROOT/'results'/'aggregate.json').write_text(json.dumps(summary,indent=2))
print('E127 summary generated')
for r in rows:print(r['test'],'main',r['E127_new'],'vs',r['E126_frozen'],'vs statistical',r['statistical_lag'],'confirm',r['confirmation_E127'],'vs',r['confirmation_statistical'])