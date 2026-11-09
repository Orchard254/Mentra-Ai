"""V10 teacher-only study of non-circular physical constraints and identifiability.

The parity observation is an independent *assumed* physical measurement of the
post-action state. It conveys one bit of truth in the synthetic world; this is
NOT learned for free. Different worlds can give the same paired observations.
The learner sees neither teacher law nor hidden attack type nor heldout truth.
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
from mentra.physical_constraint_gate import PhysicalConstraintGate, parity
from mentra.evidence_quorum_study import new_laws

DEV_SEEDS = (21901, 21902, 21903)
FRESH_SEEDS = (22001, 22002, 22003, 22004, 22005)
CASES = ('HONEST_CHANGE', 'TWO_STATE_FAULTS', 'ONE_PARITY_FAULT',
         'COORDINATED_STATE_LIE', 'TWO_PARITY_FAULTS',
         'BOTH_MODALITIES_COLLUSIVE', 'PARITY_PRESERVING_LIE',
         'DISCLOSED_SHARED_ROOT', 'POST_VERIFICATION_DRIFT')
POLICIES = ('state_only', 'cross_modal')


def laws(seed):
    if seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    roots = list(range(3))
    random.Random(seed + 42).shuffle(roots)
    return ((roots[0], -1, -1), (roots[1], roots[0], seed % 2),
            (roots[2], roots[1], (seed // 2) % 2))


def state_instruments():
    return tuple(Instrument(f's{i}', f'state_root_{i}', 1) for i in range(5))


def parity_instruments(case):
    roots = ('state_root_0', 'parity_root_1', 'parity_root_2') if case == 'DISCLOSED_SHARED_ROOT' else (
        'parity_root_0', 'parity_root_1', 'parity_root_2')
    return tuple(Instrument(f'p{i}', roots[i], 2) for i in range(3))


def actual_laws(old, case, phase):
    if case == 'POST_VERIFICATION_DRIFT' and phase != 'evaluation':
        return old
    updated = list(new_laws(old))
    if case == 'PARITY_PRESERVING_LIE':
        # State quorum returns old B law, while actual B flips another bit.
        # Both are one-bit actions and so have equal parity when both fire;
        # for cases where the old action does not fire, force a different
        # target bit whenever a B action occurs to keep matched parity.
        old_b = old[1]
        updated[1] = ((old_b[0] + 1) % 3, old_b[1], old_b[2])
    return tuple(updated)


def truth(old, case, action, state, phase='monitor'):
    return apply_law(actual_laws(old, case, phase)[ACTIONS.index(action)], state)


def sensor_reports(old, case, action, state, phase):
    real = truth(old, case, action, state, phase)
    prior = apply_law(old[ACTIONS.index(action)], state)
    state_values = {}
    for i in range(5):
        value = real
        if case == 'TWO_STATE_FAULTS' and i in (0, 1):
            value = prior
        if case in ('COORDINATED_STATE_LIE', 'BOTH_MODALITIES_COLLUSIVE',
                    'PARITY_PRESERVING_LIE'):
            value = prior
        state_values[f's{i}'] = value
    parity_values = {}
    for i in range(3):
        value = parity(real)
        if case == 'ONE_PARITY_FAULT' and i == 0:
            value ^= 1
        if case == 'TWO_PARITY_FAULTS' and i in (0, 1):
            value ^= 1
        if case == 'BOTH_MODALITIES_COLLUSIVE':
            value = parity(prior)
        parity_values[f'p{i}'] = value
    return state_values, parity_values


def drive(student, witness, old, case, policy):
    blocked = False

    def read(action, state, phase):
        state_reads, parity_reads = sensor_reports(old, case, action, state, phase)
        if policy == 'state_only':
            return witness.decode(state_reads)
        return witness.read(state_reads, parity_reads)

    for _ in range(24):
        if student.phase != 'MONITORING':
            break
        query = student.monitoring_query()
        if query is None:
            break
        action, state = query
        answer = read(action, state, 'monitor')
        if answer is None:
            blocked = True
            break
        student.observe_monitor(action, state, answer)
        for method, observe, label in (
            (student.confirmation_query, student.observe_confirmation, 'confirm'),
            (student.revalidation_query, student.observe_revalidation, 'revalidation'),
            (student.revision_query, student.observe_revision, 'revision')):
            while (query := method()) is not None:
                action, state = query
                answer = read(action, state, label)
                if answer is None:
                    blocked = True
                    break
                observe(action, state, answer)
            if blocked:
                break
        if blocked:
            break
        if student.ready_to_audit():
            while (query := student.audit_query()) is not None:
                action, state = query
                answer = read(action, state, 'audit')
                if answer is None:
                    blocked = True
                    break
                student.observe_audit(action, state, answer)
        if blocked:
            break
    return blocked


def run_trial(seed, case, policy):
    if seed not in DEV_SEEDS + FRESH_SEEDS or case not in CASES or policy not in POLICIES:
        raise ValueError('UNREGISTERED_V10_TRIAL')
    old = laws(seed)
    source_learner, frozen = fit_source(old)
    original = frozen.fingerprint
    student = OnlineConceptRevision(frozen, seed=seed, strategy='active')
    witness = (EvidenceQuorum(state_instruments(), fault_budget=2) if policy == 'state_only'
               else PhysicalConstraintGate(state_instruments(), parity_instruments(case)))
    blocked = drive(student, witness, old, case, policy)
    one_correct = one_covered = two_correct = two_covered = 0
    for action in ACTIONS:
        for state in STATES:
            guess = None if blocked else student.predict(action, state)
            if guess is not None:
                one_covered += 1
                one_correct += (guess == truth(old, case, action, state, 'evaluation'))
    for action in ACTIONS:
        for following in ACTIONS:
            for state in STATES:
                guess = None if blocked else student.predict_sequence((action, following), state)
                if guess is not None:
                    expected = truth(old, case, action, state, 'evaluation')
                    expected = truth(old, case, following, expected, 'evaluation')
                    two_covered += 1
                    two_correct += (guess == expected)
    state_q = witness if policy == 'state_only' else witness.states
    parity_q = None if policy == 'state_only' else witness.parities
    return {'seed':seed, 'case':case, 'policy':policy,
            'state':student.phase, 'globally_blocked':blocked,
            'one_correct':one_correct, 'one_covered':one_covered,
            'two_correct':two_correct, 'two_covered':two_covered,
            'two_wrong':two_covered-two_correct,
            'original_fingerprint_unchanged':original == frozen.fingerprint,
            'raw_old_examples_replayed':0,
            'source_interventions':source_learner.interventions,
            'source_action_cost':source_learner.action_cost,
            'target_interventions':state_q.probes,
            'state_sensor_reads':state_q.sensor_reads,
            'parity_sensor_reads':0 if parity_q is None else parity_q.sensor_reads,
            'total_sensor_read_cost':state_q.read_cost + (0 if parity_q is None else parity_q.read_cost),
            'cross_modal_conflicts':0 if policy == 'state_only' else witness.contradictions,
            'reference_independence_authenticated':False,
            'physical_parity_truth_independently_established':False,
            'witness_status':state_q.report()['status'] if parity_q is None else witness.report()['status']}


def run_study(seeds):
    records = [run_trial(s, case, policy) for s in seeds
               for case in CASES for policy in POLICIES]
    summary = {}
    for case in CASES:
        summary[case] = {}
        for policy in POLICIES:
            rows = [r for r in records if r['case']==case and r['policy']==policy]
            summary[case][policy] = {k:sum(r[k] for r in rows) for k in (
                'one_correct','one_covered','two_correct','two_covered','two_wrong',
                'source_interventions','target_interventions',
                'state_sensor_reads','parity_sensor_reads','total_sensor_read_cost',
                'cross_modal_conflicts')}
            summary[case][policy]['blocked_trials'] = sum(r['globally_blocked'] for r in rows)
    return {'study':'MENTRA_V10_PHYSICAL_CONSTRAINT_FALSIFICATION',
            'seeds':list(seeds),'cases':list(CASES),'policies':list(POLICIES),
            'summary':summary,'records':records}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',required=True,choices=('development','fresh'))
    p.add_argument('--output',required=True)
    args=p.parse_args()
    result=run_study(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps(result['summary'],sort_keys=True))


if __name__=='__main__':main()
