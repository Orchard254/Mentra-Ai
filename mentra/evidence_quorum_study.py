"""V9 teacher-only synthesis: action-rule revision under witness failures.

Runs an unchanged V7 revision learner behind an evidence-quorum boundary.
The teacher alone knows true law, faulty channels, and hidden root ancestry.
False agreement is counted against the learner, never removed from results.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from mentra.active_system_id import ACTIONS, STATES, apply_law
from mentra.active_system_id_study import fit_source
from mentra.evidence_quorum import EvidenceQuorum, Instrument
from mentra.online_concept_revision import OnlineConceptRevision

DEV_SEEDS = (21101, 21102, 21103)
FRESH_SEEDS = (21201, 21202, 21203, 21204, 21205)
CASES = ('HONEST_CHANGE', 'ONE_FAULTY_ROOT', 'TWO_FAULTY_ROOTS',
         'DECLARED_ROOT_DUPLICATE', 'HIDDEN_CORRELATED_ROOT',
         'ALL_SENSORS_COLLUSIVE', 'CONTRADICTORY_READOUTS',
         'OUT_OF_GRAMMAR_CHANGE', 'AFTER_VERIFICATION_DRIFT')
POLICIES = ('three_fast', 'five_strong')
READ_COSTS = (1, 1, 1, 1, 1)


def laws(seed):
    if seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    roots = list(range(3))
    random.Random(seed + 42).shuffle(roots)
    return ((roots[0], -1, -1), (roots[1], roots[0], seed % 2),
            (roots[2], roots[1], (seed // 2) % 2))


def new_laws(old):
    updated = list(old)
    target, controller, bit = updated[1]
    updated[1] = (target, controller, 1 - bit)
    return tuple(updated)


def truth(old, action, state, case, *, phase):
    ai = ACTIONS.index(action)
    changed = new_laws(old)
    if case == 'AFTER_VERIFICATION_DRIFT' and phase != 'evaluation':
        changed = old
    value = apply_law(changed[ai], state)
    if case == 'OUT_OF_GRAMMAR_CHANGE' and ai == 1:
        value ^= 0b110
    return value


def instruments(case):
    # Identical declared root makes five-root certification impossible.
    roots = ('r0', 'r0', 'r2', 'r3', 'r4') if case == 'DECLARED_ROOT_DUPLICATE' else (
        'r0', 'r1', 'r2', 'r3', 'r4')
    return tuple(Instrument(f'w{i}', roots[i], READ_COSTS[i]) for i in range(5))


def observation(quorum, old, case, action, state, phase):
    actual = truth(old, action, state, case, phase=phase)
    old_answer = apply_law(old[ACTIONS.index(action)], state)
    # All adversarial responses are physically plausible 3-bit state values.
    reports = {}
    for name in quorum.selected_names:
        idx = int(name[1:])
        if case == 'ONE_FAULTY_ROOT' and idx == 0:
            value = old_answer
        elif case == 'TWO_FAULTY_ROOTS' and idx in (0, 1):
            value = old_answer
        elif case == 'HIDDEN_CORRELATED_ROOT' and idx in (0, 1, 2):
            value = old_answer
        elif case == 'ALL_SENSORS_COLLUSIVE':
            value = old_answer
        elif case == 'CONTRADICTORY_READOUTS':
            # 5 distinct values ensures no 3-of-5 decision. In fast 3 mode
            # three distinct readings ensure no 2-of-3 decision.
            value = (actual + idx) % 8
        else:
            value = actual
        reports[name] = value
    return quorum.decode(reports)


def _drive(learner, quorum, old, case):
    """Independently run V7 state machine. Any unverifiable read fails closed."""
    uncertified = False
    for _ in range(24):
        query = learner.monitoring_query()
        if query is None or learner.phase != 'MONITORING':
            break
        action, state = query
        value = observation(quorum, old, case, action, state, 'monitor')
        if value is None:
            uncertified = True
            break
        learner.observe_monitor(action, state, value)
        while (query := learner.confirmation_query()) is not None:
            action, state = query
            value = observation(quorum, old, case, action, state, 'confirm')
            if value is None:
                uncertified = True
                break
            learner.observe_confirmation(action, state, value)
        if uncertified:
            break
        while (query := learner.revalidation_query()) is not None:
            action, state = query
            value = observation(quorum, old, case, action, state, 'revalidate')
            if value is None:
                uncertified = True
                break
            learner.observe_revalidation(action, state, value)
        if uncertified:
            break
        while (query := learner.revision_query()) is not None:
            action, state = query
            value = observation(quorum, old, case, action, state, 'revision')
            if value is None:
                uncertified = True
                break
            learner.observe_revision(action, state, value)
        if uncertified:
            break
        if learner.ready_to_audit():
            while (query := learner.audit_query()) is not None:
                action, state = query
                value = observation(quorum, old, case, action, state, 'audit')
                if value is None:
                    uncertified = True
                    break
                learner.observe_audit(action, state, value)
        if uncertified:
            break
    return uncertified


def run_trial(seed, case, policy):
    if seed not in DEV_SEEDS + FRESH_SEEDS or case not in CASES or policy not in POLICIES:
        raise ValueError('UNREGISTERED_EXPERIMENT')
    old = laws(seed)
    trained, source = fit_source(old)
    original_hash = source.fingerprint
    fault_budget = 1 if policy == 'three_fast' else 2
    quorum = EvidenceQuorum(instruments(case), fault_budget=fault_budget)
    learner = OnlineConceptRevision(source, seed=seed, strategy='active')
    blocked = _drive(learner, quorum, old, case)
    # If insufficient evidence, entire portfolio is unverified. V7's own
    # quarantine continues to apply independently for a changed action.
    correct = covered = incorrect = unaffected_correct = unaffected_covered = 0
    for action in ACTIONS:
        for state in STATES:
            pred = None if blocked else learner.predict(action, state)
            if pred is not None:
                covered += 1
                right = pred == truth(old, action, state, case, phase='evaluation')
                correct += int(right)
                incorrect += int(not right)
                if action != 'action_B':
                    unaffected_covered += 1
                    unaffected_correct += int(right)
    two_correct = two_covered = 0
    for action in ACTIONS:
        for next_action in ACTIONS:
            for state in STATES:
                pred = None if blocked else learner.predict_sequence((action, next_action), state)
                if pred is not None:
                    actual = truth(old, action, state, case, phase='evaluation')
                    actual = truth(old, next_action, actual, case, phase='evaluation')
                    two_covered += 1
                    two_correct += int(pred == actual)
    return {'seed': seed, 'case': case, 'policy': policy,
            'frozen_source_unchanged': original_hash == source.fingerprint,
            'source_learning_activations': trained.interventions,
            'source_learning_cost': trained.action_cost,
            'evidence_blocked': blocked,
            'learner_phase': learner.phase,
            'revision_versions': len(learner.versions),
            'one_step_correct': correct, 'one_step_covered': covered,
            'one_step_wrong': incorrect, 'two_step_correct': two_correct,
            'two_step_covered': two_covered,
            'unaffected_correct': unaffected_correct,
            'unaffected_covered': unaffected_covered,
            'action_interventions': quorum.probes,
            'physical_sensor_reads': quorum.sensor_reads,
            'sensor_read_cost_units': quorum.read_cost,
            'quorum': quorum.report(),
            'old_training_examples_replayed': 0}


def run_study(seeds):
    records = [run_trial(seed, case, policy) for seed in seeds
               for case in CASES for policy in POLICIES]
    summary = {}
    for case in CASES:
        summary[case] = {}
        for policy in POLICIES:
            r = [v for v in records if v['case'] == case and v['policy'] == policy]
            summary[case][policy] = {k: sum(v[k] for v in r)
                                      for k in ('one_step_correct','one_step_covered','one_step_wrong',
                                                'two_step_correct','two_step_covered',
                                                'action_interventions','physical_sensor_reads',
                                                'sensor_read_cost_units')}
            summary[case][policy]['blocked_cases'] = sum(v['evidence_blocked'] for v in r)
    return {'study': 'MENTRA_V9_ASSUMPTION_BOUNDED_EVIDENCE',
            'seeds': list(seeds), 'cases': list(CASES), 'policies': list(POLICIES),
            'summary': summary, 'trials': records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('development', 'fresh'), required=True)
    parser.add_argument('--output', required=True)
    a = parser.parse_args()
    data = run_study(DEV_SEEDS if a.phase == 'development' else FRESH_SEEDS)
    p = Path(a.output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n')
    print(json.dumps(data['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
