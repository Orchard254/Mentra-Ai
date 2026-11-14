"""Aggregate saved E114 results without changing any checkpoint."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
seeds=(1301,1302,1303)
report=[json.loads((ROOT/'results'/f'seed_{s}'/'report.json').read_text()) for s in seeds]
categories=('test_known','test_oov','confirmation_known','confirmation_oov','historical_greedy')
policies=('model','do_nothing','always_accept','e113_fixed_gate','prefer_e109_probability')
summary={'experiment':'E114 FROZEN PARENTS + LEARNED HELP GATE','parent':'E113 research-only, E106 surrogate lineage',
 'seeds':list(seeds),'old_frozen_parameters':149039,'new_gate_parameters':1250,
 'new_gate_checkpoint_size_bytes':[ (ROOT/'results'/f'seed_{s}'/'learned_help_gate.pt').stat().st_size for s in seeds],
 'word_splits':{k:{name:len(words) for name,words in v.items()} for k,v in report[0]['word_splits'].items()},
 'categories':{},'thresholds':{str(d['seed']):d['selected_on_development_only'] for d in report},
 'all_parents_unchanged':all(d['fingerprints_unchanged'] and d['previous_outputs_unchanged'] for d in report),
 'scientific_limits':['Artificially generated one-token E109 errors form the majority of positive training and test cases.',
 'Previously learned E112 memory has seen all familiar test word identities.',
 'Test-bank word identities were excluded from E114 gate training and dev; confirmation reuses known test identities with new perturbations.',
 'Confirmation OOV word identities were held out; includes 52 invented near-bank decoys.',
 'E114 fails both historic natural reversal repairs that E113 fixes.',
 'A deterministic string reversal still outperforms all neural alternatives.',
 'This is NOT evidence of Mentra Academy stage completion or solved catastrophic forgetting.']}
for part in categories:
 summary['categories'][part]={}
 for name in policies:
  data=[d['results'][part]['model'] if name=='model' else d['results'][part]['baselines'][name] for d in report]
  stats={k:sum(i[k] for i in data) for k in ('correct','total','original_correct','repaired','broken','changed')}
  stats['accuracy']=round(stats['correct']/stats['total'],6)
  if name=='model':
   stats['queries']=sum(i['queries'] for i in data)
   stats['accepted']=sum(i['accepted'] for i in data)
  summary['categories'][part][name]=stats
summary['headline']={
 'historical_natural_errors_fixed_by_e114':summary['categories']['historical_greedy']['model']['repaired'],
 'historical_natural_errors_fixed_by_e113':summary['categories']['historical_greedy']['e113_fixed_gate']['repaired'],
 'induced_heldout_known_fixed_by_e114':summary['categories']['test_known']['model']['repaired'],
 'induced_heldout_known_fixed_by_e113':summary['categories']['test_known']['e113_fixed_gate']['repaired'],
 'confirmation_oov_correct_answers_broken_by_e114':summary['categories']['confirmation_oov']['model']['broken'],
 'confirmation_oov_correct_answers_broken_by_e113':summary['categories']['confirmation_oov']['e113_fixed_gate']['broken'],
}
(ROOT/'results_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary['headline'],indent=2))