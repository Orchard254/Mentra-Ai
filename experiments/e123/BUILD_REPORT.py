"""Summarize verifiable saved test outputs. Does not train or change models."""
import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
seed_ids=(1301,1302,1303)
runs=[json.loads((HERE/'results'/f'seed_{s}.json').read_text()) for s in seed_ids]
ctrl=json.loads((HERE/'results'/'controls.json').read_text())
metrics={}
for k in runs[0]['test']:
    metrics[k]={field:sum(sum(v[field] for v in run['test'][k].values()) for run in runs)
                for field in ('correct','total','heuristic','oracle','naive')}
cc={}
for k in runs[0]['counterfactual']:
    cc[k]={field:sum(run['counterfactual'][k][field] for run in runs) for field in ('correct','total')}
controls={}
for k in ctrl['1301']['matched']:
    controls[k]={field:sum(ctrl[str(seed)]['matched'][k][field] for seed in seed_ids)
                 for field in ('correct','total')}
stress={field:sum(ctrl[str(seed)]['stress_96_nodes'][field] for seed in seed_ids)
        for field in ('correct','total','heuristic')}
old_weights={}
for seed in seed_ids:
    for file in (HERE.parent/'mentra_e119'/'results'/f'seed_{seed}'/'relationship_memory.pt',
                 HERE.parent/'mentra_e119'/'results'/f'seed_{seed}'/'type_links.pt',
                 HERE.parent/'mentra_e120'/'results'/f'seed_{seed}'/'learned_composer.pt',
                 HERE.parent/'mentra_e121'/'results'/f'seed_{seed}.pt',
                 HERE.parent/'mentra_e122'/'results'/f'seed_{seed}_stop.pt'):
        assert file.is_file(),file
        old_weights[file.relative_to(HERE.parent).as_posix()]=hashlib.sha256(file.read_bytes()).hexdigest()
summary={'experiment':'E123 evidence-directed stop / conflict / missing (no explicit terminal)',
 'old_model_root':'E106 research surrogate; E105 genuine checkpoint unavailable',
 'new_trainable_params_per_run':3364,
 'earlier_trainable_parameters_updated':0,
 'previous_selected_models_frozen':True,
 'three_seeds':list(seed_ids),'new_model_fingerprints':{str(i):runs[j]['new_fingerprint'] for j,i in enumerate(seed_ids)},
 'old_checkpoint_sha256':old_weights,
 'train_episodes_per_seed':840,'train_depth_range':[1,3],
 'test_groups':metrics,'posthoc_controls':controls,'posthoc_stress_96_nodes':stress,
 'posthoc_counterfactuals':cc,'strict_node_aware_scoring':True,
 'explicit_terminal_marker_used_by_neural_model':False,
 'teacher_rule_oracle':'2 independent witnesses >=0.70 must agree to answer; conflicting independent witnesses or competing links => conflict; absent viable evidence/edges => insufficient; else continue',
 'no_gold_depth_at_inference':True,'old_stop_policy_baseline_marker_removed':True,
 'future_limit':'Repeated outer hop loop and typed evidence schema remain engineered; 96-node stress post-hoc; symbolic task oracle remains perfect',
 'provenance':'All scores from real saved CPU Torch models and deterministic synthetic graph generator. Not an Academy / main model.'}
(HERE/'results'/'aggregate.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({'metrics':metrics,'controls':controls,'stress':stress,'counterfactual':cc},indent=2))