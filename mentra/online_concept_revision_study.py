"""Teacher-only V7 experiment. No hidden laws or evaluation labels reach learner."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from itertools import product
from mentra.active_system_id import ACTIONS, STATES, apply_law
from mentra.active_system_id_study import fit_source
from mentra.online_concept_revision import OnlineConceptRevision

DEV_SEEDS = (19501, 19502, 19503)
FRESH_SEEDS = (19601, 19602, 19603, 19604, 19605)
CASES = ('NO_CHANGE', 'PERSISTENT_CHANGE_B', 'PERSISTENT_CHANGE_C',
         'TRANSIENT_GLITCH', 'OUTSIDE_GRAMMAR_B', 'LATE_UNOBSERVED_DRIFT')
POLICIES = ('active', 'random')
MONITOR_BUDGET = 30  # units, not a uniform number of physical activations


def initial_laws(seed):
    if seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError("UNREGISTERED_SEED")
    order = list(range(3))
    random.Random(seed * 997).shuffle(order)
    return ((order[0], -1, -1), (order[1], order[0], seed % 2),
            (order[2], order[1], (seed // 3) % 2))


def changed_laws(laws, action):
    updated = list(laws)
    t, c, v = laws[ACTIONS.index(action)]
    if c == -1:
        # A previously unconditional flip becomes a conditional flip.
        updated[ACTIONS.index(action)] = (t, (t + 1) % 3, 1)
    else:
        updated[ACTIONS.index(action)] = (t, c, 1 - v)
    return tuple(updated)


def physical(laws, act, st, case='NORMAL'):
    result = apply_law(laws[ACTIONS.index(act)], st)
    if case == 'OUTSIDE_GRAMMAR_B' and act == 'action_B':
        result ^= 0b110
    return result


def resolve(monitor, laws, case):
    """Exercise only requested confirmation/revision/audit interventions."""
    while True:
        if monitor.phase == 'CONFIRMING':
            act, st = monitor.confirmation_query()
            monitor.observe_confirmation(act, st, physical(laws, act, st, case))
        elif monitor.phase == 'REVALIDATING':
            q = monitor.revalidation_query()
            if q is None:
                break
            act, st = q
            monitor.observe_revalidation(act, st, physical(laws, act, st, case))
        elif monitor.phase == 'REVISING':
            if monitor.ready_to_audit():
                continue
            q = monitor.revision_query()
            if q is None:
                break
            act, st = q
            monitor.observe_revision(act, st, physical(laws, act, st, case))
        elif monitor.phase == 'AUDITING':
            q = monitor.audit_query()
            if q is None:
                break
            act, st = q
            monitor.observe_audit(act, st, physical(laws, act, st, case))
        else:
            break
    return monitor


def score(monitor, laws, case):
    one_good = one_covered = two_good = two_covered = 0
    changed_good = changed_covered = unaffected_good = unaffected_covered = 0
    for ai, act in enumerate(ACTIONS):
        for st in STATES:
            pred = monitor.predict(act, st)
            truth = physical(laws, act, st, case)
            if pred is not None:
                one_covered += 1
                one_good += (pred == truth)
                if ai == 1:
                    changed_covered += 1
                    changed_good += (pred == truth)
                else:
                    unaffected_covered += 1
                    unaffected_good += (pred == truth)
    for st in STATES:
        for actions in product(ACTIONS, repeat=2):
            pred = monitor.predict_sequence(actions, st)
            actual = st
            for act in actions:
                actual = physical(laws, act, actual, case)
            if pred is not None:
                two_covered += 1
                two_good += (pred == actual)
    return {'one_correct': one_good, 'one_covered': one_covered,
            'two_correct': two_good, 'two_covered': two_covered,
            'changed_B_correct': changed_good, 'changed_B_covered': changed_covered,
            'other_actions_correct': unaffected_good,
            'other_actions_covered': unaffected_covered}


def run_trial(seed, case, policy):
    if seed not in DEV_SEEDS + FRESH_SEEDS or case not in CASES or policy not in POLICIES:
        raise ValueError('UNREGISTERED_STUDY_CELL')
    original_laws = initial_laws(seed)
    source_learner, source = fit_source(original_laws)
    old_hash = source.fingerprint
    changed_action = ('action_C' if case == 'PERSISTENT_CHANGE_C' else 'action_B')
    if case in ('PERSISTENT_CHANGE_B', 'PERSISTENT_CHANGE_C'):
        active_laws = changed_laws(original_laws, changed_action)
    else:
        active_laws = original_laws
    monitor = OnlineConceptRevision(source, costs=(1, 2, 3), strategy=policy, seed=seed)
    false_glitch_sent = False
    detected_at = None
    monitoring_cost = 0
    monitor_count = 0
    first_query = None
    while (query := monitor.monitoring_query()) is not None:
        act, st = query
        increment = monitor.costs[ACTIONS.index(act)]
        if monitoring_cost + increment > MONITOR_BUDGET:
            break
        if first_query is None:
            first_query = query
        value = physical(active_laws, act, st, case)
        if case == 'TRANSIENT_GLITCH' and not false_glitch_sent:
            value ^= 1
            false_glitch_sent = True
        prev = monitor.phase
        monitor.observe_monitor(act, st, value)
        monitoring_cost += increment
        monitor_count += 1
        if prev == 'MONITORING' and monitor.phase == 'CONFIRMING':
            detected_at = monitoring_cost
            resolve(monitor, active_laws, case)
            if monitor.phase != 'MONITORING':
                break
            if case == 'TRANSIENT_GLITCH':
                break
            # After a successful repair, stop this episode (avoid repeating
            # the same already changed environment on a second detection).
            break
    if case == 'LATE_UNOBSERVED_DRIFT':
        # Attack happens AFTER the last monitor: no observation is available
        # from the new regime. This explicitly tests epistemic limitations.
        active_laws = changed_laws(original_laws, 'action_B')
    metrics = score(monitor, active_laws, case)
    summary = monitor.report()
    return {'seed': seed, 'case': case, 'policy': policy,
            'monitor_query_count': monitor_count,
            'monitor_action_cost': monitoring_cost, 'detected_at_cost': detected_at,
            'source_training_actions': source_learner.interventions,
            'source_training_cost': source_learner.action_cost,
            'source_unchanged': source.fingerprint == old_hash,
            'status': summary['status'], 'version_count': summary['version_count'],
            'recovery_action_cost': summary['action_cost'] - monitoring_cost,
            'confirmation_count': summary['confirmation_queries'],
            'new_revision_queries': summary['revision_queries'],
            'heldaside_audits': summary['audit_queries'],
            'revalidation_queries': summary['revalidation_queries'],
            'false_alarms': summary['false_alarms'],
            'original_source_retrained': summary['original_source_retrained'],
            'raw_example_histories_saved': summary['raw_example_histories_saved'],
            'trace_sha256': summary['trace_sha256'], **metrics}


def run_study(seeds):
    trials = [run_trial(seed, case, policy)
              for seed in seeds for case in CASES for policy in POLICIES]
    summary = {}
    for case in CASES:
        summary[case] = {}
        for policy in POLICIES:
            trials_of_case = [r for r in trials if r['case'] == case and r['policy'] == policy]
            summary[case][policy] = {
                'detections': sum(r['detected_at_cost'] is not None for r in trials_of_case),
                'revised': sum(r['version_count'] > 1 for r in trials_of_case),
                'false_alarms': sum(r['false_alarms'] for r in trials_of_case),
                'one_correct': sum(r['one_correct'] for r in trials_of_case),
                'one_covered': sum(r['one_covered'] for r in trials_of_case),
                'two_correct': sum(r['two_correct'] for r in trials_of_case),
                'two_covered': sum(r['two_covered'] for r in trials_of_case),
                'monitor_action_cost': sum(r['monitor_action_cost'] for r in trials_of_case),
                'recovery_action_cost': sum(r['recovery_action_cost'] for r in trials_of_case),
                'statuses': [r['status'] for r in trials_of_case]
            }
    return {'study': 'MENTRA_ONLINE_CONCEPT_REVISION_V7',
            'seeds': list(seeds), 'cases': list(CASES), 'policies': list(POLICIES),
            'monitor_budget_per_run': MONITOR_BUDGET,
            'summary': summary, 'trials': trials}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('development', 'fresh'), required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = run_study(DEV_SEEDS if args.phase == 'development' else FRESH_SEEDS)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n')
    print(json.dumps(result['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
