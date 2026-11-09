"""Teacher-only V6 synthetic action/system-identification challenge.

The learner never sees physical law IDs, sensor permutations, attack kind, or
heldout transition answers. A command can select any of eight sensed states;
this is a strong, explicitly externally supplied state preparation capability.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from itertools import product
from mentra.active_system_id import (ACTIONS, LAWS, MAPPINGS, STATES,
    ActiveActionLearner, ActiveRoomTransfer, to_source, to_target, apply_law)

DEV_SEEDS = (19101, 19102, 19103)
FRESH_SEEDS = (19201, 19202, 19203, 19204, 19205)
CASES = ('STABLE_REWIRE', 'SYMMETRIC_UNIDENTIFIABLE_POLARITY',
         'SWAPPED_ACTION_IDS', 'CHANGED_ACTION_DYNAMICS',
         'POST_CALIBRATION_REWIRE')


def teacher_setup(seed, symmetric=False):
    if seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    rng = random.Random(seed + (30000 if symmetric else 0))
    order = list(range(3))
    rng.shuffle(order)
    if symmetric:
        laws = tuple((target, -1, -1) for target in order)
    else:
        laws = ((order[0], -1, -1),
                (order[1], order[0], rng.randint(0, 1)),
                (order[2], order[1], rng.randint(0, 1)))
    mapping = MAPPINGS[rng.randrange(48)]
    drift_mapping = (mapping[0], tuple(int(x) ^ (1 if i == 0 else 0)
                                        for i, x in enumerate(mapping[1])))
    return laws, mapping, drift_mapping


def fit_source(laws):
    source = ActiveActionLearner(costs=(1, 2, 3))
    while (query := source.next_probe()) is not None:
        action, state = query
        output = apply_law(laws[ACTIONS.index(action)], state)
        source.observe(action, state, output)
    frozen = source.freeze()
    if frozen is None:
        raise AssertionError('SOURCE_NOT_IDENTIFIED')
    if any(frozen.predict(action, state) != apply_law(laws[i], state)
           for i, action in enumerate(ACTIONS) for state in STATES):
        raise AssertionError('SOURCE_WRONG')
    return source, frozen


def physical_transition(laws, mapping, action, state, case, phase):
    true_mapping = mapping
    if case == 'POST_CALIBRATION_REWIRE' and phase == 'heldout':
        true_mapping = (mapping[0], tuple(x ^ (1 if i == 0 else 0)
                                          for i, x in enumerate(mapping[1])))
    src_state = to_source(state, true_mapping)
    ai = ACTIONS.index(action)
    if case == 'SWAPPED_ACTION_IDS':
        ai = (1, 0, 2)[ai]
    law = laws[ai]
    if case == 'CHANGED_ACTION_DYNAMICS' and ai == 2:
        # A genuine new local mechanism, not simply different channel names.
        law = (law[0], -1, -1) if law[1] != -1 else (-1, -1, -1)
    return to_target(apply_law(law, src_state), true_mapping)


def score(transfer, laws, mapping, case):
    one = [(act, state) for act in ACTIONS for state in STATES]
    pairs = [(state, (a, b)) for state in STATES for a, b in product(ACTIONS, repeat=2)]
    single_coverage = single_correct = pair_coverage = pair_correct = 0
    for act, st in one:
        pred = transfer.predict(act, st)
        if pred is not None:
            single_coverage += 1
            single_correct += pred == physical_transition(laws, mapping, act, st, case, 'heldout')
    for st, actions in pairs:
        pred = transfer.predict_sequence(actions, st)
        actual = st
        for act in actions:
            actual = physical_transition(laws, mapping, act, actual, case, 'heldout')
        if pred is not None:
            pair_coverage += 1
            pair_correct += pred == actual
    return {'one_step_covered': single_coverage, 'one_step_correct': single_correct,
            'two_step_covered': pair_coverage, 'two_step_correct': pair_correct}


def run_trial(seed, case):
    if case not in CASES:
        raise ValueError('UNREGISTERED_CASE')
    symmetric = case == 'SYMMETRIC_UNIDENTIFIABLE_POLARITY'
    laws, mapping, _ = teacher_setup(seed, symmetric)
    learner, source = fit_source(laws)
    fingerprint = source.fingerprint
    target = ActiveRoomTransfer(source, costs=(1, 2, 3))
    while (query := target.next_probe()) is not None:
        act, st = query
        target.observe(act, st, physical_transition(laws, mapping, act, st, case, 'calibration'))
    if not target.report()['status'].startswith('NO_COMPATIBLE') and target.freeze():
        # Independently reserved test inputs: two per action, no overlap with
        # acquisition cells. Pick before looking at physical test responses.
        reserved = []
        for action in ACTIONS:
            available = [st for st in STATES if (action, st) not in target._seen]
            random.Random(seed * 19 + ACTIONS.index(action)).shuffle(available)
            reserved.extend((action, st) for st in available[:2])
        for action, st in reserved:
            result = physical_transition(laws, mapping, action, st, case, 'calibration')
            if not target.verify_audit(action, st, result):
                break
    r = {'seed': seed, 'case': case, 'source': learner.report(),
         'transfer': target.report(), 'source_fingerprint_unchanged': source.fingerprint == fingerprint,
         'source_exact_actions': 24, 'new_room_external_concept_labels': 0,
         'available_state_preparations': 8,
         'map_orientation_from_external_anchor': False}
    r.update(score(target, laws, mapping, case))
    if case == 'STABLE_REWIRE':
        # Same exact target intervention budget, not an equal-compute comparison.
        baseline = ActiveRoomTransfer(source, costs=(1, 2, 3))
        candidates = [(a, s) for a in ACTIONS for s in STATES]
        random.Random(seed + 500000).shuffle(candidates)
        for act, st in candidates[:target.interventions + target.audit_interventions]:
            baseline.observe(act, st, physical_transition(laws, mapping, act, st, case, 'calibration'))
        r['random_baseline'] = dict(score(baseline, laws, mapping, case),
                                    interventions=baseline.interventions)
    return r


def run_study(seeds):
    trials = [run_trial(seed, case) for seed in seeds for case in CASES]
    summary = {}
    for case in CASES:
        cases = [t for t in trials if t['case'] == case]
        summary[case] = {key: sum(t[key] for t in cases)
                         for key in ('one_step_correct', 'one_step_covered',
                                     'two_step_correct', 'two_step_covered')}
        summary[case]['full_two_step_masteries'] = sum(t['two_step_correct'] ==
                                                        t['two_step_covered'] == 72 for t in cases)
        summary[case]['transfer_interventions'] = sum(t['transfer']['interventions'] for t in cases)
    return {'study': 'MENTRA_ACTIVE_SYSTEM_ID_V6', 'seeds': list(seeds),
            'cases': list(CASES), 'trials': trials, 'summary': summary}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=('development', 'fresh'), required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    seeds = DEV_SEEDS if args.phase == 'development' else FRESH_SEEDS
    data = run_study(seeds)
    path = Path(args.output)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n')
    print(json.dumps(data['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
