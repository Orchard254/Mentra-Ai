"""V0.15b POST-HOC scale calibration for V0.15 virtual SGD probes.

The earlier preregistered one-step perturbation was too large for linearity.
This separate follow-up was designed after seeing that instability and is NOT
an independent confirmation. No checkpoint/held-out scoring occurs.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .gradient_interference_v015 import (
    SOURCES_TO_TEST, OLD_ROLES, NEW_ROLES, PROBED_ROLES, REPEATS, THREADS,
    ByteTokenizer, json_hash, digest, old_pools, paired_train_batches,
    new_batch, flat_gradient, virtual_step_loss_change, gradient_pair,
)

VERSION = 'mentra-v0.15b-posthoc-virtual-step-calibration-v1'
DIRECTION_NORM_CAP = 1.0
SGD_STEP = 0.001


def unit_clipped_direction(gradient: torch.Tensor, norm_cap: float = DIRECTION_NORM_CAP):
    if gradient.ndim != 1 or not gradient.numel() or not torch.isfinite(gradient).all():
        raise ValueError('Invalid gradient')
    if norm_cap <= 0:
        raise ValueError('norm cap must be positive')
    norm = torch.linalg.vector_norm(gradient).item()
    if norm == 0:
        return gradient.clone()
    return gradient * min(1., norm_cap/norm)


def protocol() -> dict:
    paths = {str(seed): {'path':path,'sha256':digest(Path(path))}
             for seed,path in SOURCES_TO_TEST.items()}
    original_report=Path('benchmarks/v0.15_gradient_diagnostic.json')
    if not original_report.is_file():
        raise FileNotFoundError('Requires preserved initial V0.15 report')
    d={'version':VERSION,'after_initial_results_exposed':True,'independent_replication':False,
       'source_checkpoint_hashes':paths,
       'original_report_sha256':digest(original_report),
       'seeds':list(SOURCES_TO_TEST),'repeats':REPEATS,
       'roles_probed':PROBED_ROLES,'new_roles':NEW_ROLES,
       'virtual_step_direction_norm_cap':DIRECTION_NORM_CAP,
       'virtual_step_learning_rate':SGD_STEP,
       'same_batch_vs_separate_training_batch':True,
       'old_batches':'old TRAIN only (same deterministic choices as V0.15)',
       'new_batches':'V0.14 TRAIN only (same deterministic choices as V0.15)',
       'metrics':['first_order_loss_change_fitted','actual_loss_change_fitted','actual_loss_change_disjoint'],
       'not_AdamW_update':True,'no_checkpoint_saved':True,
       'no_validation_or_final':True,
       'status':'post-hoc calibration only; no model promotion'}
    d=json.loads(json.dumps(d))
    d['protocol_sha256']=json_hash(d)
    return d


def verify(frozen):
    if frozen != protocol():
        raise ValueError('Frozen scale calibration changed')


def run(frozen:dict,report_path:Path):
    if report_path.exists():
        raise FileExistsError('Never overwrite calibration evidence')
    verify(frozen)
    torch.set_num_threads(THREADS)
    start=time.monotonic()
    results={}
    for seed,path in SOURCES_TO_TEST.items():
        model=load_model(path,'cpu')
        tokenizer=ByteTokenizer()
        pools=old_pools(seed)
        rows=[]
        for repeat in range(REPEATS):
            batches={}
            grads={}
            for ix,prior in enumerate(OLD_ROLES):
                if prior not in PROBED_ROLES:
                    continue
                fit,probe=paired_train_batches(pools[prior],seed*1000 + 71*repeat + ix)
                batches[prior]=(fit,probe)
                _,grads[prior]=flat_gradient(model,fit,tokenizer)
            for role in NEW_ROLES:
                _,raw=flat_gradient(model,new_batch(seed,repeat,role),tokenizer)
                direction=unit_clipped_direction(raw)
                for oldrole in PROBED_ROLES:
                    predicted=-SGD_STEP * torch.dot(direction,grads[oldrole]).item()
                    fit,probe=batches[oldrole]
                    observed_fit=virtual_step_loss_change(model,direction,fit,tokenizer,lr=SGD_STEP)
                    observed_probe=virtual_step_loss_change(model,direction,probe,tokenizer,lr=SGD_STEP)
                    rows.append({'repeat':repeat,'new_role':role,'previous_role':oldrole,
                                 'raw_gradient_norm':torch.linalg.vector_norm(raw).item(),
                                 'direction_norm':torch.linalg.vector_norm(direction).item(),
                                 'predicted_fit_delta':predicted,
                                 'observed_fit_delta':observed_fit,
                                 'observed_disjoint_train_delta':observed_probe})
        result={}
        for oldrole in PROBED_ROLES:
            rs=[r for r in rows if r['previous_role']==oldrole]
            result[oldrole]={
                'count':len(rs),'negative_prediction_count':sum(r['predicted_fit_delta']<0 for r in rs),
                'fit_prediction_sign_agreement_count':sum((r['predicted_fit_delta']>0)==(r['observed_fit_delta']>0) for r in rs),
                'disjoint_probe_sign_agreement_count':sum((r['predicted_fit_delta']>0)==(r['observed_disjoint_train_delta']>0) for r in rs),
                'average_predicted_fit_delta':sum(r['predicted_fit_delta'] for r in rs)/len(rs),
                'average_observed_fit_delta':sum(r['observed_fit_delta'] for r in rs)/len(rs),
                'average_observed_disjoint_delta':sum(r['observed_disjoint_train_delta'] for r in rs)/len(rs),
            }
        results[str(seed)]={'observations':rows,'summary':result}
        print(seed,result,flush=True)
    for seed,path in SOURCES_TO_TEST.items():
        if digest(Path(path))!=frozen['source_checkpoint_hashes'][str(seed)]['sha256']:
            raise RuntimeError('Source checkpoint changed')
    report={'version':VERSION,'protocol_sha256':frozen['protocol_sha256'],
            'original_report_sha256':frozen['original_report_sha256'],
            'results':results,'elapsed_seconds':round(time.monotonic()-start,3),
            'limitations':['Designed after V0.15 result; not independent',
                            'Same starting weights and semantic training batches',
                            'Clipped virtual SGD step not actual AdamW optimization',
                            'Distinct old training probe may disagree with first-order fit gradient',
                            'No evidence about longer-term retention or accuracy']}
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze')
    p.add_argument('--protocol',default='BENCHMARK_V0.15b_CALIBRATION_PROTOCOL.json')
    p.add_argument('--report',default='benchmarks/v0.15b_step_calibration.json')
    args=p.parse_args()
    if args.freeze:
        path=Path(args.freeze)
        if path.exists():raise FileExistsError(path)
        path.write_text(json.dumps(protocol(),indent=2)+'\n')
        print('Frozen post-hoc calibration',path,protocol()['protocol_sha256'])
        return
    run(json.loads(Path(args.protocol).read_text()),Path(args.report))


if __name__=='__main__':
    main()
