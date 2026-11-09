"""Teacher-only synthetic challenge: orientation is not identifiable by agreement.

No actual truth or attack kind is supplied to the learner. This is a toy
calibration setting, NOT evidence of general semantics, independence or causality.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
from mentra.reference_identifiability import ReferenceIdentifiability

DEV_SEEDS = (18701, 18702, 18703)
FRESH_SEEDS = (18801, 18802, 18803, 18804, 18805)
CASES = ('HONEST_RELATIVE', 'HONEST_ANCHORED', 'SINGLE_SENSOR_FAULT',
         'ONE_INVERTED_ACTUATOR', 'BOTH_INVERTED_NO_ANCHOR',
         'FALSE_EXTERNAL_ANCHOR', 'COMMON_MODE_LATE_SHIFT')


def _bit(seed, *parts):
    return bool(sha256('|'.join(map(str, (seed, *parts))).encode()).digest()[0] & 1)


def _reads(seed, case, phase, key, true_state):
    channels = []
    for sensor in range(3):
        actual = true_state
        if case == 'SINGLE_SENSOR_FAULT' and sensor == 0:
            actual = not actual
        if case == 'COMMON_MODE_LATE_SHIFT' and phase == 'heldout':
            actual = not actual
        channels.append(tuple(actual ^ (_bit(seed, case, phase, key, sensor, j, 'noise')
                                            and j == 4 and sensor == 2)
                              for j in range(5)))
    return tuple(channels)


def run_trial(seed, case):
    if seed not in DEV_SEEDS + FRESH_SEEDS or case not in CASES:
        raise ValueError('UNREGISTERED_STUDY_DESIGN')
    learner = ReferenceIdentifiability(('actuator_A', 'actuator_B'),
                                       ('channel_A', 'channel_B', 'channel_C'),
                                       ('root_A', 'root_B', 'root_C'))
    while (query := learner.next_query()) is not None:
        act, command, ctx = query
        true_state = command
        if case == 'ONE_INVERTED_ACTUATOR' and act == 'actuator_B':
            true_state = not true_state
        if case in ('BOTH_INVERTED_NO_ANCHOR', 'FALSE_EXTERNAL_ANCHOR'):
            true_state = not true_state
        learner.observe(act, command, ctx,
                        _reads(seed, case, 'calibration', query, true_state))
    anchor = False if case in ('HONEST_ANCHORED', 'SINGLE_SENSOR_FAULT',
                               'FALSE_EXTERNAL_ANCHOR', 'COMMON_MODE_LATE_SHIFT') else None
    status = learner.seal(externally_verified_command_zero=anchor)
    # 128 unseen independent pairs, with both truth labels known ONLY to teacher.
    absolute, correct_abs, relative, correct_relative = 0, 0, 0, 0
    for k in range(128):
        left = _bit(seed, 'heldout', k, 'left')
        right = _bit(seed, 'heldout', k, 'right')
        la = _reads(seed, case, 'heldout', (k, 'left'), left)
        ra = _reads(seed, case, 'heldout', (k, 'right'), right)
        prediction = learner.predict_absolute(la)
        if prediction is not None:
            absolute += 1
            correct_abs += prediction == left
        prediction_same = learner.predict_same(la, ra)
        if prediction_same is not None:
            relative += 1
            correct_relative += prediction_same == (left == right)
    return {'seed': seed, 'case': case, 'status': status,
            'absolute_covered': absolute, 'absolute_correct': correct_abs,
            'relative_covered': relative, 'relative_correct': correct_relative,
            'cost': {'calibration_activations': learner.actions_seen,
                     'calibration_sensor_bits': learner.bits_seen},
            'learner_report': learner.report()}


def run_study(seeds):
    trials = [run_trial(s, case) for s in seeds for case in CASES]
    summary = {case: {'absolute_correct': sum(x['absolute_correct'] for x in trials
                                              if x['case'] == case),
                      'absolute_covered': sum(x['absolute_covered'] for x in trials
                                              if x['case'] == case),
                      'relative_correct': sum(x['relative_correct'] for x in trials
                                              if x['case'] == case),
                      'relative_covered': sum(x['relative_covered'] for x in trials
                                              if x['case'] == case)} for case in CASES}
    return {'study': 'MENTRA_V5_REFERENCE_IDENTIFIABILITY',
            'seeds': list(seeds), 'cases': list(CASES),
            'summary': summary, 'trials': trials}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('development', 'fresh'), required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    data = run_study(DEV_SEEDS if args.phase == 'development' else FRESH_SEEDS)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    print(json.dumps(data['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
