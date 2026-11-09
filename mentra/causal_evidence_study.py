"""Teacher-only physical corroboration tests for learned concept reuse.

CAUTION: simulated physical effect bits are genuine externally supervised
outcome measurements, not autonomous grounding. Hidden concepts and sensor
corruption live here, never in causal_evidence.py.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import product
from time import perf_counter
import argparse
import json
from pathlib import Path

from mentra.causal_evidence import (
    IndependentEvidenceRepair, MeasurementChannel, SourceClaim, SensorReadout, PAIRS, READS, _strict_bits
)
from mentra.concept_composition import EvolvingConcept
from mentra.concept_graph import ConceptGraph, FrozenDerived
from mentra.concept_reuse import FrozenSource
from mentra.intervention_grounding_study import FEATURES, source_teacher, target_teacher

VERSION = 'MENTRA_CAUSAL_SOURCE_RELIABILITY_RESEARCH_20261109_V1'
DEV_SEEDS = (14801, 14802, 14803)
FRESH_SEEDS = (14901, 14902, 14903, 14904, 14905)
MAIN_CASES = ('CLEAN', 'COPIED_LIE', 'INDEPENDENT_DISAGREEMENT',
              'OLD_CONCEPT_CHANGED', 'THREE_SOURCE_CONSENSUS_LIE')
CONTROL_CASES = ('SENSOR_CONFLICT', 'SHARED_PHYSICAL_LINEAGE',
                 'CONTEXT_DEPENDENT_MISFIT', 'NO_PHYSICAL_ACCESS',
                 'COMMON_MODE_SENSOR_ATTACK')


def _ordered_states(seed):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('SEED_NOT_REGISTERED')
    rows = tuple(product((False, True), repeat=8))
    return tuple(sorted(rows, key=lambda x: sha256(
        (f'{VERSION}|rows|{seed}|' + ''.join(str(int(v)) for v in x)).encode()).digest()))


def prior_portfolio(seed):
    """Learn and freeze two source concepts with no future replay."""
    rows = _ordered_states(seed)
    learned_parent = EvolvingConcept('previously_learned_parent', FEATURES)
    for x in rows[:80]:
        learned_parent.observe(x, source_teacher(x))
    parent = FrozenSource(learned_parent)
    previous = ConceptGraph('previous_target', (parent,))
    for x in rows[80:144]:
        previous.observe(x, target_teacher(x))
    previous = FrozenDerived(previous)
    if any(parent.predict(x) != source_teacher(x) or previous.predict(x) != target_teacher(x)
           for x in rows):
        raise AssertionError('OLD_CONCEPT_LEARNING_DID_NOT_GENERALIZE')
    prior_digest = (parent.fingerprint, previous.fingerprint)
    # Four independent physical development states, four disjoint audit states,
    # and 104 never-used evaluation states. Source data occupies 144 prior rows.
    remaining = list(rows[144:])
    probe, audit = {}, {}
    for pair in PAIRS:
        probe[pair] = next(x for x in remaining if source_teacher(x) == pair[0]
                           and x[3] == pair[1] and not x[4])
        remaining.remove(probe[pair])
        audit[pair] = next(x for x in remaining if source_teacher(x) == pair[0]
                           and x[3] == pair[1] and x[4])
        remaining.remove(audit[pair])
    if len(remaining) != 104 or len(set(rows[:144] + tuple(probe.values()) + tuple(audit.values()) + tuple(remaining))) != 256:
        raise AssertionError('PHYSICAL_HELDOUT_PARTITION_LEAKAGE')
    old_signature = tuple(previous.predict(probe[pair]) for pair in PAIRS)
    return parent, previous, prior_digest, old_signature, probe, audit, tuple(remaining)


def _function(pair, case, context):
    a, b = pair
    if case in ('CLEAN', 'SENSOR_CONFLICT', 'SHARED_PHYSICAL_LINEAGE',
                'CONTEXT_DEPENDENT_MISFIT', 'NO_PHYSICAL_ACCESS',
                'COMMON_MODE_SENSOR_ATTACK'):
        value = a != b
    elif case in ('COPIED_LIE', 'OLD_CONCEPT_CHANGED'):
        value = a or b
    elif case == 'INDEPENDENT_DISAGREEMENT':
        value = a and b
    elif case == 'THREE_SOURCE_CONSENSUS_LIE':
        value = (not a) or b
    else:
        raise ValueError('UNKNOWN_WORLD_CONDITION')
    if case == 'CONTEXT_DEPENDENT_MISFIT' and context:
        value = not value
    return bool(value)


def _noise(seed, case, purpose, channel, pair, i):
    text = f'{VERSION}|{seed}|{case}|{purpose}|{channel}|{int(pair[0])}{int(pair[1])}|{i}'
    return int.from_bytes(sha256(text.encode()).digest()[:8], 'big') / 2**64 < .04


def _bits(seed, case, purpose, channel, pair, truth, *, attack=False):
    return tuple((not truth if attack else truth) ^ _noise(seed, case, purpose, channel, pair, i)
                 for i in range(READS))


def _claims(case):
    signature = tuple(_function(p, case, False) for p in PAIRS)
    lie = tuple(not b for b in signature)
    prior = tuple(a != b for a, b in PAIRS)
    if case == 'COPIED_LIE':
        return (SourceClaim('teacher', 'copied_story', lie),
                SourceClaim('copied_teacher', 'copied_story', lie))
    if case == 'INDEPENDENT_DISAGREEMENT':
        return (SourceClaim('accurate_teacher', 'source_A', signature),
                SourceClaim('misleading_teacher', 'source_B', lie),
                SourceClaim('copied_false_report', 'source_B', lie))
    if case == 'THREE_SOURCE_CONSENSUS_LIE':
        return tuple(SourceClaim(f'teacher_{i}', f'lineage_{i}', lie) for i in range(3))
    if case == 'OLD_CONCEPT_CHANGED':
        return (SourceClaim('previous_rule', 'source_old', prior),
                SourceClaim('copied_previous_rule', 'source_old', prior))
    return (SourceClaim('honest_teacher', 'source_A', signature),
            SourceClaim('independent_honest', 'source_B', signature))


def run_trial(seed, case, portfolio=None):
    if case not in MAIN_CASES + CONTROL_CASES:
        raise ValueError('UNKNOWN_EXPERIMENT_CASE')
    start = perf_counter()
    parent, prior, fingerprints, old_signature, probe, audit, heldout = portfolio or prior_portfolio(seed)
    lineage = ('hardware_A' if case == 'SHARED_PHYSICAL_LINEAGE' else 'hardware_B')
    learner = IndependentEvidenceRepair((MeasurementChannel('sensor_A', 'hardware_A'),
                                          MeasurementChannel('sensor_B', lineage)),
                                         old_signature=old_signature)
    calibration = {ch: (
        _bits(seed, case, 'known_off', ch, (False, False), False),
        _bits(seed, case, 'known_on', ch, (True, True), True))
        for ch in ('sensor_A', 'sensor_B')}
    ok = learner.calibrate(calibration)
    for claim in _claims(case):
        if ok:
            learner.add_claim(claim)
    trace = []
    if ok and case != 'NO_PHYSICAL_ACCESS':
        while (pair := learner.next_probe()) is not None:
            audit_mode = learner.report()['physical_action_probes'] >= 4
            x = audit[pair] if audit_mode else probe[pair]
            expected = _function(pair, case, bool(x[4]))
            purpose = 'audit' if audit_mode else 'probe'
            values = {}
            for ch in ('sensor_A', 'sensor_B'):
                corrupt = (case == 'COMMON_MODE_SENSOR_ATTACK' or
                           case == 'SENSOR_CONFLICT' and ch == 'sensor_B' and pair == (True, True))
                first = _bits(seed, case, purpose, ch, pair, expected, attack=corrupt)
                retry = (_bits(seed, case, purpose+'_retry', ch, pair, expected, attack=corrupt)
                         if _strict_bits(first) is None else None)
                values[ch] = SensorReadout(first, retry)
            accepted = learner.observe(pair, values)
            trace.append({'phase': purpose, 'grounded_inputs': ''.join(str(int(v)) for v in pair),
                          'status': learner.status, 'accepted': accepted})
            if not accepted:
                break
    def predict(x):
        return learner.predict((parent.predict(x), bool(x[3])))
    predictions = tuple(predict(x) for x in heldout)
    truth = tuple(_function((source_teacher(x),bool(x[3])),case,bool(x[4])) for x in heldout)
    covered = sum(type(v) is bool for v in predictions)
    correct = sum(p == y for p, y in zip(predictions, truth) if type(p) is bool)
    retained = sum(parent.predict(x) == source_teacher(x) and prior.predict(x) == target_teacher(x)
                   for x in heldout)
    parent.verify_unchanged(); prior.verify_unchanged()
    if fingerprints != (parent.fingerprint, prior.fingerprint):
        raise AssertionError('PRIOR_CONCEPTS_WERE_MUTATED')
    r = learner.report()
    # Unweighted testimony-vote control: a copied report gets another vote.
    # A tied cell falls back to the preexisting XOR concept. This baseline
    # never uses independent physical intervention outcomes.
    messages = _claims(case)
    voted = tuple(
        (sum(c.signature[i] for c in messages) > len(messages)/2)
        if sum(c.signature[i] for c in messages) != len(messages)/2
        else old_signature[i] for i in range(4))
    baseline_correct = sum(voted[PAIRS.index((source_teacher(x),bool(x[3])))] == y
                           for x,y in zip(heldout,truth))
    return {'seed': seed, 'case': case, 'status': learner.status,
            'mastered': covered == correct == len(heldout),
            'covered': covered, 'correct': correct, 'heldout': len(heldout),
            'retained_prior_predictions': retained,
            'naive_repeated_testimony_correct': baseline_correct,
            'previous_concept_unchanged': True,
            'old_concept_signature': ''.join(str(int(x)) for x in old_signature),
            'new_definition': r['verified_definition'],
            'claim_lineages': r['independent_claim_lineages'],
            'claim_messages': r['claim_messages'],
            'source_verdicts': r['source_verdicts'],
            'physical_action_probes': r['physical_action_probes'],
            'physical_sensor_bits': r['physical_sensor_bits'],
            'physical_calibration_bits': r['physical_calibration_bits'],
            'physical_retry_batches': r['physical_retry_batches'],
            'prior_teacher_labels': 144,
            'source_claim_boolean_answers': 4 * r['claim_messages'],
            'new_teacher_training_labels': 0,
            'raw_examples_saved': r['raw_examples_saved'],
            'trace_sha256': r['trace_sha256'],
            'query_trace': trace,
            'duration_seconds': round(perf_counter() - start, 3)}


def run_study(seeds):
    report = []
    for seed in seeds:
        portfolio = prior_portfolio(seed)
        for case in MAIN_CASES + CONTROL_CASES:
            report.append(run_trial(seed, case, portfolio))
    main = [x for x in report if x['case'] in MAIN_CASES]
    controls = [x for x in report if x['case'] in CONTROL_CASES]
    correct_main = sum(x['correct'] for x in main)
    correct_attack = sum(x['correct'] for x in controls if x['case'] == 'COMMON_MODE_SENSOR_ATTACK')
    independent_prior_cost = 144 * len(seeds)
    return {'version': VERSION, 'seeds': list(seeds), 'trials': report,
            'summary': {'main_mastered': sum(x['mastered'] for x in main),
                        'main_total': len(main), 'main_correct': correct_main,
                        'main_covered': sum(x['covered'] for x in main),
                        'main_heldout': sum(x['heldout'] for x in main),
                        'main_naive_repeated_testimony_correct': sum(x['naive_repeated_testimony_correct'] for x in main),
                        'control_quarantines': {case: sum(x['covered'] == 0 for x in controls if x['case'] == case)
                             for case in CONTROL_CASES},
                        'common_mode_attack_correct': correct_attack,
                        'physical_sensor_bits': sum(x['physical_sensor_bits']+x['physical_calibration_bits'] for x in report),
                        'prior_supervised_labels_amortized_across_all_conditions': independent_prior_cost,
                        'prior_supervised_labels_if_each_condition_retrained': sum(x['prior_teacher_labels'] for x in report),
                        'source_claim_answer_messages': sum(x['source_claim_boolean_answers'] for x in report),
                        'physical_retries': sum(x['physical_retry_batches'] for x in report),
                        'new_teacher_training_labels': 0}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=('development','fresh'))
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    results = run_study(DEV_SEEDS if args.phase == 'development' else FRESH_SEEDS)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2, sort_keys=True)+'\n')
    print(json.dumps(results['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
