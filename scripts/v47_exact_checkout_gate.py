"""Exact GitHub checkout gate for native V46/V47 DEVELOPMENT only.

Run only after git blob hashes are checked by the workflow. This script does
NOT reconstruct MentraLM, use sealed seeds, or replace historical evidence.
Every intermediate development record is persisted before the next seed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEV_SEEDS = (64701, 64702, 64703)
SEALED_SEEDS = (64801, 64802, 64803, 64804, 64805)

ARMS_V46 = ('source_feedback', 'scratch_feedback')
ARMS_V47 = ('pretrained_repaired', 'scratch_repaired',
            'pretrained_baseline', 'scratch_baseline')


def run_gate(output_dir: Path, seeds=DEV_SEEDS, *, v46_study_seed=None, v47_run_development_seed=None):
    if type(seeds) not in (list, tuple) or tuple(seeds) != DEV_SEEDS:
        raise ValueError('V47_EXACT_ONLY_THREE_EXISTING_DEV_SEEDS')
    if v46_study_seed is None:
        from mentra import native_verifier_feedback_v46 as v46
        v46_study_seed = v46.study_seed
    if v47_run_development_seed is None:
        from mentra.native_factor_recovery_v47 import run_development_seed
        v47_run_development_seed = run_development_seed
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in seeds:
        # Original V46 trains the source anew; do not substitute V47 mirror.
        original = v46_study_seed(seed, arms=ARMS_V46)
        if not original['source_qualified']:
            raise AssertionError('V46_SOURCE_NOT_QUALIFIED')
        o = {arm: {name: original['runs'][arm][name] for name in
            ('complete_chain', 'new_correct', 'new_covered', 'possible_new')}
             for arm in ARMS_V46}
        partial = {'seed': seed, 'exact_v46': o,
                   'v46_source_test_correct': original['source_test_correct']}
        (output_dir / f'v46_{seed}.json').write_text(
            json.dumps(partial, indent=2, sort_keys=True) + '\n')

        # V47 own code must run on imports from the authentic checkout.
        repaired = v47_run_development_seed(seed, arms=ARMS_V47)
        if not repaired['source_digest_unchanged'] or not repaired['source_qualified']:
            raise AssertionError('V47_SOURCE_RETENTION_OR_MASTERY_FAILURE')
        r = {arm: {
            'complete_chain': repaired['results'][arm]['complete_chain'],
            'new_correct': repaired['results'][arm]['new_five_correct'],
            'new_covered': repaired['results'][arm]['new_five_covered'],
            'possible_new': repaired['results'][arm]['possible_new'],
            'factor_audit': repaired['results'][arm]['factor_accuracy'],
            'factor_training_cost': repaired['results'][arm]['factor_training_cost'],
        } for arm in ARMS_V47}
        partial.update({'exact_v47': r, 'v47_source_test_correct': repaired['source_test_correct'],
                        'v47_source_validation_correct': repaired['source_validation_correct']})
        (output_dir / f'exact_{seed}.json').write_text(
            json.dumps(partial, indent=2, sort_keys=True) + '\n')
        records.append(partial)
        print(f'EXACT_REPO_DEV_SEED_{seed}: '+json.dumps({
            'v46': o, 'v47': {k: {x:r[k][x] for x in ('complete_chain','new_correct','new_covered')} for k in ARMS_V47}},sort_keys=True),flush=True)

    # Report differences rather than silently changing historical claims.
    totals = {
        arm: {
            'new_correct': sum(rec['exact_v47'][arm]['new_correct'] for rec in records),
            'new_covered': sum(rec['exact_v47'][arm]['new_covered'] for rec in records),
            'complete_chains': sum(int(rec['exact_v47'][arm]['complete_chain']) for rec in records),
        } for arm in ARMS_V47
    }
    v46_totals = {
        arm: {
            'new_correct': sum(rec['exact_v46'][arm]['new_correct'] for rec in records),
            'new_covered': sum(rec['exact_v46'][arm]['new_covered'] for rec in records),
            'complete_chains': sum(int(rec['exact_v46'][arm]['complete_chain']) for rec in records),
        } for arm in ARMS_V46
    }
    manifest = {'status':'EXACT_REPO_DEV_ONLY', 'seeds': list(seeds),
                'v46':v46_totals, 'v47':totals,
                'historical_v46_reference':{
                    'source_feedback':{'new_correct':0,'new_covered':0,'complete_chains':0},
                    'scratch_feedback':{'new_correct':1920,'new_covered':1920,'complete_chains':3}},
                'matches_historical_v46': (
                    v46_totals['source_feedback']['new_correct']==0 and
                    v46_totals['source_feedback']['new_covered']==0 and
                    v46_totals['scratch_feedback']['new_correct']==1920 and
                    v46_totals['scratch_feedback']['new_covered']==1920),
                'v47_full_recovery':(
                    totals['pretrained_repaired']['new_correct']==1920 and
                    totals['pretrained_repaired']['new_covered']==1920 and
                    totals['pretrained_repaired']['complete_chains']==3),
                'no_sealed_seeds_used':True,
                'interpretation':'Exact source V46 baseline and V47 candidate; favorable result not evidence of transfer advantage over scratch'}
    (output_dir/'summary.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print('EXACT_V47_SUMMARY '+json.dumps(manifest,sort_keys=True),flush=True)
    if not manifest['matches_historical_v46']:
        raise AssertionError('EXACT_V46_REPRODUCTION_MISMATCH_SEE_ARTIFACTS')
    if not manifest['v47_full_recovery']:
        raise AssertionError('V47_EXACT_REPAIR_NOT_REPLICATED_SEE_ARTIFACTS')
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    run_gate(args.output_dir)


if __name__ == '__main__':
    main()
