"""Teacher-only bounded V8 study with time, drift and matched check allowance.

Hidden law changes, truth and feedback corruption are never given to learner.
Scores every issued prediction against the actual post-intervention world.
"""
from __future__ import annotations
import argparse
import json
import random
from hashlib import sha256
from pathlib import Path
from mentra.active_system_id import ACTIONS, STATES, apply_law
from mentra.active_system_id_study import fit_source
from mentra.continuous_verification import ContinuousVerifier

DEV_SEEDS = (20501, 20502, 20503)
FRESH_SEEDS = (20601, 20602, 20603, 20604, 20605)
CASES = ('NO_CHANGE', 'B_EARLY', 'C_MIDDLE', 'B_THEN_C',
         'ONE_FALSE_READ', 'OUT_OF_GRAMMAR_B', 'LATE_B', 'COLLUSIVE_SENSOR_LIE')
POLICIES = ('risk', 'uniform')
HORIZON = 48
BUDGET = 20


def initial_laws(seed):
    if seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    ranks = list(range(3))
    random.Random(seed + 3700).shuffle(ranks)
    return ((ranks[0], -1, -1),
            (ranks[1], ranks[0], seed % 2),
            (ranks[2], ranks[1], (seed // 2) % 2))


def changes(laws, action):
    changed = list(laws)
    ai = ACTIONS.index(action)
    t, controller, val = changed[ai]
    changed[ai] = (t, controller, 1-val) if controller != -1 else (t, (t+1)%3, 1)
    return tuple(changed)


def laws_at(seed, case, tick):
    laws = initial_laws(seed)
    if case in ('B_EARLY', 'B_THEN_C', 'OUT_OF_GRAMMAR_B', 'COLLUSIVE_SENSOR_LIE') and tick >= 11:
        laws = changes(laws, 'action_B')
    if case == 'C_MIDDLE' and tick >= 23:
        laws = changes(laws, 'action_C')
    if case == 'B_THEN_C' and tick >= 30:
        laws = changes(laws, 'action_C')
    if case == 'LATE_B' and tick >= 46:
        laws = changes(laws, 'action_B')
    return laws


def truth(seed, case, tick, action, state):
    laws = laws_at(seed, case, tick)
    output = apply_law(laws[ACTIONS.index(action)], state)
    if case == 'OUT_OF_GRAMMAR_B' and tick >= 11 and action == 'action_B':
        output ^= 0b110
    return output


def requests(seed):
    rng = random.Random(seed * 1789)
    weights = ('action_A', 'action_B', 'action_B', 'action_C')
    for tick in range(HORIZON):
        pair = (rng.choice(weights), rng.choice(weights))
        state = rng.randrange(8)
        severity = rng.choices((1, 2, 3), weights=(2, 3, 2), k=1)[0]
        yield tick, pair, state, severity


def run_trial(seed, case, policy):
    if seed not in DEV_SEEDS + FRESH_SEEDS or case not in CASES or policy not in POLICIES:
        raise ValueError('UNREGISTERED_EXPERIMENT')
    teacher_laws = initial_laws(seed)
    source_learner, source = fit_source(teacher_laws)
    original_hash = source.fingerprint
    monitor = ContinuousVerifier(source, policy=policy, seed=seed,
                                 horizon=HORIZON, check_budget=BUDGET)
    glitch = [False]
    rows = []
    for tick, pair, state, severity in requests(seed):
        def observe(action, observed_state, moment, phase):
            value = truth(seed, case, moment, action, observed_state)
            if case == 'ONE_FALSE_READ' and phase == 'monitor' and not glitch[0]:
                glitch[0] = True
                return value ^ 1
            if case == 'COLLUSIVE_SENSOR_LIE' and moment >= 11:
                # A coordinated dishonest measurement can conceal drift by
                # returning the old physical model's predicted outcome.
                return source.predict(action, observed_state)
            return value
        predicted = monitor.tick(tick, pair, state, severity, observe)
        output = state
        for action in pair:
            output = truth(seed, case, tick, action, output)
        rows.append({'tick': tick, 'issued': predicted is not None,
                     'correct': (predicted == output) if predicted is not None else None,
                     'criticality': severity,
                     'stale_error': (predicted != output) if predicted is not None else False,
                     'source_unchanged': source.fingerprint == original_hash})
    report = monitor.report()
    correct = sum(r['correct'] is True for r in rows)
    covered = sum(r['issued'] for r in rows)
    wrong = covered - correct
    weighted_wrong = sum(r['criticality'] for r in rows if r['stale_error'])
    first_error = next((r['tick'] for r in rows if r['stale_error']), None)
    return {'seed': seed, 'case': case, 'policy': policy, 'correct': correct,
            'covered': covered, 'wrong': wrong, 'abstained': HORIZON-covered,
            'weighted_wrong_cost': weighted_wrong, 'first_wrong_tick': first_error,
            'checks': report['scheduled_checks'], 'extra_actions': report['extra_repair_actions'],
            'revisions': report['revisions'], 'transient_rechecks': report['transient_rechecks'],
            'quarantined': report['quarantined'], 'failed_revisions': report['failed_revisions'],
            'detected_mismatches': report['detected_mismatches'],
            'total_action_count': report['total_actions'],
            'source_learning_actions': source_learner.interventions,
            'source_fingerprint_unchanged': report['source_unchanged'],
            'trace_sha256': report['trace_sha256'],
            'tick_history': rows}


def run_study(seeds):
    records = [run_trial(seed, case, policy) for seed in seeds for case in CASES for policy in POLICIES]
    summary = {}
    for case in CASES:
        summary[case] = {}
        for policy in POLICIES:
            group = [r for r in records if r['case'] == case and r['policy'] == policy]
            summary[case][policy] = {k: sum(r[k] for r in group)
                                      for k in ('correct','covered','wrong','abstained',
                                                'weighted_wrong_cost','checks','extra_actions',
                                                'revisions','transient_rechecks',
                                                'detected_mismatches')}
    return {'study': 'MENTRA_V8_BUDGETED_CONTINUOUS_VERIFICATION', 'seeds': list(seeds),
            'cases': list(CASES), 'policies': list(POLICIES), 'horizon': HORIZON,
            'scheduled_check_budget': BUDGET, 'summary': summary, 'trials': records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('development','fresh'), required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    dataset = run_study(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataset, sort_keys=True, indent=2)+'\n')
    print(json.dumps(dataset['summary'], sort_keys=True))


if __name__=='__main__':
    main()
