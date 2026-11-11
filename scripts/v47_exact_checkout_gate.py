"""Fail-closed authentic GitHub-checkout V46/V47 development comparison.

Neither a local mirror nor mocked test success is scientific evidence of native
repair. Source identities must also be checked by the checkout/CI workflow.
Only the three historical V46 development seeds may be executed.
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
BASELINE_PAIRS = (
    ('source_feedback', 'pretrained_baseline'),
    ('scratch_feedback', 'scratch_baseline'),
)
EXPECTED_FACTORS = 4
EXPECTED_TEST_ROWS = 128
EXPECTED_NEW = 640


def _factor_audit_complete(audit):
    """A diagnostic *up-to-sign* check, not test-set sign orientation."""
    return (isinstance(audit, dict)
            and audit.get('joint_full_state') is True
            and type(audit.get('possible_each')) is int
            and audit['possible_each'] == EXPECTED_TEST_ROWS
            and type(audit.get('individual_correct_up_to_sign')) is list
            and len(audit['individual_correct_up_to_sign']) == EXPECTED_FACTORS
            and all(type(n) is int and n == EXPECTED_TEST_ROWS
                    for n in audit['individual_correct_up_to_sign']))


def _chain_complete(run):
    return (run.get('complete_chain') is True
            and run.get('new_correct') == EXPECTED_NEW
            and run.get('new_covered') == EXPECTED_NEW
            and run.get('possible_new') == EXPECTED_NEW
            and isinstance(run.get('stages'), list)
            and len(run['stages']) == 6
            and all(s.get('coverage') == EXPECTED_TEST_ROWS
                    and s.get('right', 0) >= 122 for s in run['stages']))


def _baseline_match(v46_run, v47_run):
    """Compare *all six task stages* as well as aggregate behavioral outputs.

    Ignore nonbehavioral metadata (CPU seconds, factor optimizer bookkeeping).
    Task-stage coefficient, coverage, score, and abstentions must all agree.
    """
    keys = ('complete_chain', 'new_correct', 'new_covered', 'possible_new', 'stages')
    return all(k in v46_run and k in v47_run and v46_run[k] == v47_run[k]
               for k in keys)


def audit_graph_provenance(transitions, feedback, anchors, train_rows,
                           heldout_states, state_of, allowed, toggle):
    """Read-only teacher audit of graph *training* origins and transformations.

    This must only be used in tests/preflight. Hidden factor states must never
    be passed to the factor learner, action sampler, readout or optimizer.
    """
    original = {tuple(row.tokens()):row for row in train_rows}
    forbidden = {tuple(x) for x in heldout_states}
    if not original or not transitions or not feedback:
        raise AssertionError('GRAPH_PROVENANCE_EMPTY')
    all_sources=set()
    transformed=set()

    def check(row):
        if tuple(state_of(row)) in forbidden or not allowed(row):
            raise AssertionError('GRAPH_FORBIDDEN_FACTOR_STATE')

    for rec in transitions:
        if len(rec)!=4 or type(rec[3]) is not int or rec[3] not in range(4):
            raise AssertionError('GRAPH_BAD_TRANSITION')
        b,a,c,j=rec
        before, after, restored=tuple(b),tuple(a),tuple(c)
        base=original.get(before)
        if base is None:
            raise AssertionError('GRAPH_TRANSITION_NOT_FROM_TRAIN')
        check(base)
        moved=toggle(base,j)
        if tuple(moved.tokens())!=after or restored!=before:
            raise AssertionError('GRAPH_TRANSFORMATION_NOT_FROM_SOURCE')
        check(moved)
        transformed.add(after)
        all_sources.update((before,after,restored))
    for rec in feedback:
        if len(rec)!=4:
            raise AssertionError('GRAPH_BAD_FEEDBACK')
        a,b,j,eq=rec
        if type(j) is not int or j not in range(4) or type(eq) is not int or eq not in (0,1):
            raise AssertionError('GRAPH_BAD_FEEDBACK')
        left,right=tuple(a),tuple(b)
        if left not in original or right not in original:
            raise AssertionError('GRAPH_VERIFIER_NOT_FROM_TRAIN')
        check(original[left]);check(original[right])
        all_sources.update((left,right))
    anchored=set()
    for factor in anchors:
        for row,orientation in factor.anchors:
            if tuple(row) not in all_sources:
                raise AssertionError('GRAPH_ANCHOR_NOT_FROM_TRAIN_OR_TRANSFORM')
            if orientation not in (0,1):
                raise AssertionError('GRAPH_BAD_PSEUDOLABEL')
            anchored.add(tuple(row))
    return {'checked_source_vertices':len(all_sources),
            'checked_transformed_vertices':len(transformed),
            'checked_anchored_vertices':len(anchored),
            'checked_records':len(transitions)+len(feedback),
            'excluded_factor_states':len(forbidden)}


def run_gate(output_dir: Path, seeds=DEV_SEEDS, *, v46_study_seed=None,
             v47_run_development_seed=None):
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
        # Both methods independently train their native source for this seed.
        original = v46_study_seed(seed, arms=ARMS_V46)
        if not original['source_qualified']:
            raise AssertionError('V46_SOURCE_NOT_QUALIFIED')
        o = {arm: {name: original['runs'][arm][name] for name in
                   ('complete_chain', 'new_correct', 'new_covered',
                    'possible_new', 'stages')}
             for arm in ARMS_V46}
        partial = {'seed': seed, 'exact_v46': o,
                   'v46_source_test_correct': original['source_test_correct'],
                   'v46_source_val_correct': original['source_val_correct']}
        (output_dir / f'v46_{seed}.json').write_text(
            json.dumps(partial, indent=2, sort_keys=True) + '\n')

        repaired = v47_run_development_seed(seed, arms=ARMS_V47)
        if not repaired['source_digest_unchanged'] or not repaired['source_qualified']:
            raise AssertionError('V47_SOURCE_RETENTION_OR_MASTERY_FAILURE')
        r = {arm: {
            'complete_chain': repaired['results'][arm]['complete_chain'],
            'new_correct': repaired['results'][arm]['new_five_correct'],
            'new_covered': repaired['results'][arm]['new_five_covered'],
            'possible_new': repaired['results'][arm]['possible_new'],
            'stages': repaired['results'][arm]['stages'],
            'factor_audit': repaired['results'][arm]['factor_accuracy'],
            'factor_training_cost': repaired['results'][arm]['factor_training_cost'],
        } for arm in ARMS_V47}
        baseline = {f'{a}=={b}': _baseline_match(o[a],r[b])
                    for a,b in BASELINE_PAIRS}
        source_match = (original['source_test_correct'] == repaired['source_test_correct']
                        and original['source_val_correct'] == repaired['source_validation_correct'])
        factor = {a: _factor_audit_complete(r[a].get('factor_audit'))
                  for a in ('pretrained_repaired','scratch_repaired')}
        chain = {a: _chain_complete(r[a])
                 for a in ('pretrained_repaired','scratch_repaired')}
        partial.update({'exact_v47':r,
                        'v47_source_test_correct':repaired['source_test_correct'],
                        'v47_source_val_correct':repaired['source_validation_correct'],
                        'baseline_behavior_matches':baseline,
                        'source_behavior_matches':source_match,
                        'factor_recovery_up_to_sign':factor,
                        'chain_recovery':chain})
        (output_dir / f'exact_{seed}.json').write_text(
            json.dumps(partial, indent=2, sort_keys=True) + '\n')
        records.append(partial)
        print(f'EXACT_REPO_DEV_SEED_{seed}: '+json.dumps({
            'baseline':baseline, 'source_equal':source_match,
            'factor':factor, 'chain':chain}, sort_keys=True),flush=True)

    def sum_arms(key, arms):
        return {arm: {
            'new_correct': sum(x[key][arm]['new_correct'] for x in records),
            'new_covered': sum(x[key][arm]['new_covered'] for x in records),
            'complete_chains': sum(int(x[key][arm]['complete_chain']) for x in records),
        } for arm in arms}
    totals = sum_arms('exact_v47',ARMS_V47)
    v46_totals = sum_arms('exact_v46',ARMS_V46)
    historical = (v46_totals['source_feedback'] ==
                  {'new_correct':0,'new_covered':0,'complete_chains':0}
                  and v46_totals['scratch_feedback'] ==
                  {'new_correct':1920,'new_covered':1920,'complete_chains':3})
    baseline = all(x['source_behavior_matches']
                   and all(x['baseline_behavior_matches'].values()) for x in records)
    p_factor = all(x['factor_recovery_up_to_sign']['pretrained_repaired'] for x in records)
    s_factor = all(x['factor_recovery_up_to_sign']['scratch_repaired'] for x in records)
    p_chain = all(x['chain_recovery']['pretrained_repaired'] for x in records)
    s_chain = all(x['chain_recovery']['scratch_repaired'] for x in records)
    manifest = {
        'status':'EXACT_REPO_DEV_ONLY', 'seeds':list(seeds),
        'v46':v46_totals, 'v47':totals,
        'historical_v46_reference': {
            'source_feedback':{'new_correct':0,'new_covered':0,'complete_chains':0},
            'scratch_feedback':{'new_correct':1920,'new_covered':1920,'complete_chains':3}},
        'matches_historical_v46':historical,
        'v46_v47_baseline_equivalent':baseline,
        'v47_pretrained_four_factors_all_seeds':p_factor,
        'v47_scratch_four_factors_all_seeds':s_factor,
        'v47_full_recovery':p_chain and p_factor,
        'v47_scratch_recovery':s_chain and s_factor,
        'per_seed_gates':[{'seed':x['seed'],
                           'baseline_behavior_matches':x['baseline_behavior_matches'],
                           'source_behavior_matches':x['source_behavior_matches'],
                           'factor_recovery_up_to_sign':x['factor_recovery_up_to_sign'],
                           'chain_recovery':x['chain_recovery']} for x in records],
        'no_sealed_seeds_used':True,
        'interpretation':'All four factors assessed up to independent sign; this is not test-informed sign selection or positive forward transfer'}
    (output_dir/'summary.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print('EXACT_V47_SUMMARY '+json.dumps(manifest,sort_keys=True),flush=True)
    if not historical:
        raise AssertionError('EXACT_V46_REPRODUCTION_MISMATCH_SEE_ARTIFACTS')
    if not baseline:
        raise AssertionError('V46_V47_BASELINE_MISMATCH_SEE_PER_SEED_STAGE_ARTIFACTS')
    if not p_factor:
        raise AssertionError('V47_PRETRAINED_FACTOR_RECOVERY_FAILED')
    if not p_chain:
        raise AssertionError('V47_EXACT_REPAIR_NOT_REPLICATED_SEE_ARTIFACTS')
    if not s_factor:
        raise AssertionError('V47_SCRATCH_FACTOR_RECOVERY_FAILED')
    if not s_chain:
        raise AssertionError('V47_SCRATCH_REPAIR_NOT_REPLICATED_SEE_ARTIFACTS')
    return manifest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    run_gate(args.output_dir)


if __name__=='__main__':
    main()
