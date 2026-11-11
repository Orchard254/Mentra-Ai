"""V56 post-hoc, development-only equal-skill-portfolio cost audit.

Never claim transfer from success of a scratch NEW-only learner that lacks the
old skill. The scratch portfolio must preserve a separately trained AGENT
model, so both portfolios pay the source skill's 200 training updates.

This is a READ-ONLY analysis; it neither imports Mentra nor trains models.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

DEVELOPMENT_SEEDS = (64701, 64702, 64703)
EXPECTED_ARMS = ('pretrained', 'scratch')
SOURCE_STEPS = 200
FACTOR_BITS = 512
ACTION_RECORDS = 512


class InvalidV56Evidence(ValueError):
    pass


def _record_check(record, seed):
    if (not isinstance(record, dict) or type(record.get('seed')) is not int
            or record['seed'] != seed or record.get('source_qualified') is not True
            or record.get('source_preserved_by_freezing') is not True
            or type(record.get('source_old_test_correct')) is not int
            or record['source_old_test_correct'] < 122
            or set(record.get('outcomes', {})) != set(EXPECTED_ARMS)):
        raise InvalidV56Evidence('OLD_SKILL_NOT_VERIFIED_OR_RECORD_INCOMPLETE')
    supervision = record.get('factor_supervision', {})
    if (supervision.get('action_triplets') != ACTION_RECORDS
            or supervision.get('verifier_bits') != FACTOR_BITS
            or supervision.get('direct_factor_state_labels') != 0):
        raise InvalidV56Evidence('SUPERVISION_MISMATCH')
    source_seconds = record.get('source_pretraining_seconds')
    if (type(source_seconds) not in (int, float) or source_seconds < 0):
        raise InvalidV56Evidence('MISSING_SOURCE_CPU_CHARGE')
    completed = {}
    for arm in EXPECTED_ARMS:
        checkpoints = record['outcomes'][arm].get('checkpoints')
        if not isinstance(checkpoints, list) or not checkpoints:
            raise InvalidV56Evidence('MISSING_CHECKPOINTS')
        previous = -1
        first = None
        for row in checkpoints:
            if not isinstance(row, dict):
                raise InvalidV56Evidence('BAD_CHECKPOINT')
            step = row.get('factor_steps')
            if type(step) is not int or step <= previous:
                raise InvalidV56Evidence('OUT_OF_ORDER_OR_REPEATED_CHECKPOINT')
            previous = step
            cost = row.get('cost', {})
            expected_source = SOURCE_STEPS if arm == 'pretrained' else 0
            if (cost.get('source_optimizer_steps') != expected_source
                    or cost.get('factor_optimizer_steps') != step
                    or cost.get('total_optimizer_steps') != expected_source + step
                    or cost.get('action_triplet_requests') != ACTION_RECORDS
                    or cost.get('verifier_one_bit_requests') != FACTOR_BITS
                    or cost.get('factor_state_truth_labels_supplied_to_optimizer') != 0
                    or cost.get('old_task_labeled_rehearsal') != 0):
                raise InvalidV56Evidence('HIDDEN_COST_OR_REHEARSAL')
            measured_cpu = cost.get('measured_partial_pipeline_cpu_seconds')
            if (type(measured_cpu) not in (float, int) or measured_cpu < 0
                    or (arm == 'pretrained' and measured_cpu < source_seconds)):
                raise InvalidV56Evidence('MISSING_PARTIAL_PIPELINE_CPU')
            if (type(row.get('new_correct')) is not int
                    or type(row.get('new_covered')) is not int
                    or type(row.get('new_possible')) is not int
                    or row['new_possible'] != 640
                    or not 0 <= row['new_correct'] <= row['new_covered'] <= 640
                    or type(row.get('complete_chain')) is not bool):
                raise InvalidV56Evidence('BAD_OUTCOME_COUNTS')
            if row['complete_chain'] and first is None:
                first = row
        completed[arm] = first
    return completed


def analyze(study):
    if (not isinstance(study, dict)
            or study.get('experiment') != 'V56_NATIVE_PRETRAINED_VS_SCRATCH_ACQUISITION_CURVES'
            or study.get('status') != 'development_only'):
        raise InvalidV56Evidence('NOT_THE_ORIGINAL_DEVELOPMENT_STUDY')
    seeds = study.get('seeds')
    if (not isinstance(seeds, list) or not seeds
            or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or s not in DEVELOPMENT_SEEDS for s in seeds)):
        raise InvalidV56Evidence('PROTECTED_OR_DUPLICATE_SEED')
    records = study.get('records')
    if not isinstance(records, list) or len(records) != len(seeds):
        raise InvalidV56Evidence('MISSING_SEED_RECORD')
    results = []
    for seed, record in zip(seeds, records):
        complete = _record_check(record, seed)
        a, b = complete['pretrained'], complete['scratch']
        pretrained_factor = a['factor_steps'] if a is not None else None
        scratch_factor = b['factor_steps'] if b is not None else None
        # Equal portfolios each include the old AGENT skill, with no replay.
        # Scratch retains a separate original source model; pretrained shares
        # its frozen native representation. Memory cost has NOT been measured.
        p_cpu = (a['cost']['measured_partial_pipeline_cpu_seconds']
                 if a is not None else None)
        s_cpu = (record['source_pretraining_seconds'] + b['cost']['measured_partial_pipeline_cpu_seconds']
                 if b is not None else None)
        results.append({
            'seed': seed,
            'pretrained_first_mastery_factor_steps': pretrained_factor,
            'scratch_first_mastery_factor_steps': scratch_factor,
            'pretrained_old_plus_new_portfolio_steps':
                SOURCE_STEPS + pretrained_factor if a is not None else None,
            'scratch_old_plus_new_portfolio_steps':
                SOURCE_STEPS + scratch_factor if b is not None else None,
            'pretrained_old_plus_new_portfolio_partial_cpu_seconds': p_cpu,
            'scratch_old_plus_new_portfolio_partial_cpu_seconds': s_cpu,
            'pretrained_new_only_steps_conditioned_on_source': pretrained_factor,
            'scratch_new_only_steps_without_old_skill': scratch_factor,
            'both_portfolios_preserve_old_skill': True,
            'shared_weight_plasticity_demonstrated': False,
            'portfolio_memory_bytes_measured': False,
            'checkpoint_selection_uses_development_test': True,
        })
    return {
        'analysis': 'V56_EQUAL_OLD_PLUS_NEW_SKILL_PORTFOLIO_DEVELOPMENT_ONLY',
        'seeds': seeds,
        'records': results,
        'interpretation': [
            'Scratch-factor-only has NO old skill and cannot by itself be called an equal-skill portfolio control',
            'Both equal-skill portfolios charge 200 AGENT source optimizer updates and 256 old training plus 96 validation labels',
            'The scratch portfolio retains a separate frozen original AGENT model; model memory was NOT measured',
            'Portfolio partial-CPU includes 200-step old-source training for both arms, excluding initial data generation and process overhead',
            'The pretrained portfolio reuses the same frozen native model for the old skill and new readout',
            'Checkpoint mastery is measured on development test and is NOT a prospective validation-selected confirmation',
            'Fixed 512 action records and 512 verifier bits per arm do NOT demonstrate declining label budgets',
            'No original shared-weight neural parameters change during the new skill learner; retention is architectural',
            'The output only summarizes existing native evidence; it is NOT a replacement for running the authentic benchmark'
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.input).read_text())
    result = analyze(payload)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'seeds': result['seeds'], 'records': result['records']}, indent=2))


if __name__ == '__main__':
    main()
