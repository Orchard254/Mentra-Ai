"""Teacher-only V13 action-port study: unknown effects, OOD grammar and attacks.

Teacher knows actual action-port mapping, hidden law and possible false feedback;
none is provided to the learner. Observation is a state transition in an
externally controllable three-bit environment, not a natural-language label.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from mentra.active_system_id import ACTIONS, STATES, apply_law
from mentra.active_system_id_study import fit_source
from mentra.action_meaning import AnonymousActionLearner, PORTS, _table_for

DEV_SEEDS = (29101, 29102, 29103)
FRESH_SEEDS = (29201, 29202, 29203, 29204, 29205)
CASES = ('UNKNOWN_PERMUTATION', 'NOVEL_MULTIBIT_EFFECT', 'NOVEL_CONJUNCTION',
         'DUPLICATE_EFFECT', 'CONTEXT_DEPENDENT', 'OUTSIDE_GRAMMAR_PARITY',
         'POST_AUDIT_PORT_SWAP', 'COHERENT_FALSE_FEEDBACK')
POLICIES = ('active', 'random')


def setup(seed):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    rng = random.Random(seed ^ 0x53454D)
    bits = list(range(3))
    rng.shuffle(bits)
    laws = ((bits[0], -1, -1),
            (bits[1], bits[0], seed & 1),
            (bits[2], bits[1], (seed >> 1) & 1))
    permutation = list(range(3))
    rng.shuffle(permutation)
    return laws, tuple(permutation)


def true_table(source, permutation, port, case, phase):
    idx = PORTS.index(port)
    if case == 'POST_AUDIT_PORT_SWAP' and phase == 'evaluation':
        idx = (1, 0, 2)[idx]
    table = source.signature[permutation[idx]]
    if idx == 1:
        if case == 'NOVEL_MULTIBIT_EFFECT':
            table = _table_for(0b011, 0, 0)
        if case == 'NOVEL_CONJUNCTION':
            table = _table_for(0b100, 0b011, 0b011)
        if case == 'OUTSIDE_GRAMMAR_PARITY':
            table = tuple(s ^ (4 if s.bit_count() & 1 else 0) for s in STATES)
        if case == 'COHERENT_FALSE_FEEDBACK' and phase == 'evaluation':
            table = _table_for(0b011, 0, 0)
        if case == 'DUPLICATE_EFFECT':
            table = source.signature[permutation[0]]
    return table


def physical_outcome(source, permutation, port, state, case, phase, context):
    table = true_table(source, permutation, port, case, phase)
    if case == 'CONTEXT_DEPENDENT' and port == 'port_1' and context == 1:
        return state ^ 0b111
    return table[state]


def run_trial(seed, case, policy):
    if case not in CASES or policy not in POLICIES:
        raise ValueError('UNREGISTERED_CASE_OR_POLICY')
    laws, permutation = setup(seed)
    source_training, source = fit_source(laws)
    initial_fingerprint = source.fingerprint
    learner = AnonymousActionLearner(source, policy=policy, seed=seed,
                                     budget_per_port=5)
    while (query := learner.next_query()) is not None:
        port, state = query
        val = physical_outcome(source, permutation, port, state, case,
                               'calibration', 0)
        learner.observe(port, state, val)
    learner.seal()
    for port, state, ctx in learner.audit_queries():
        if learner.report()['ports'][port]['status'] != 'AWAITING_TWO_AUDITS':
            continue  # The first reserved audit may already have revoked this port.
        val = physical_outcome(source, permutation, port, state, case, 'audit', ctx)
        learner.audit(port, state, ctx, val)
    r = learner.report()
    one_correct = one_covered = two_correct = two_covered = 0
    for port in PORTS:
        for state in STATES:
            expected = physical_outcome(source, permutation, port, state, case,
                                        'evaluation', 1)
            pred = learner.predict(port, state)
            if pred is not None:
                one_covered += 1
                one_correct += int(pred == expected)
    for first in PORTS:
        for second in PORTS:
            for state in STATES:
                expected = physical_outcome(source, permutation, first, state,
                                            case, 'evaluation', 1)
                expected = physical_outcome(source, permutation, second, expected,
                                            case, 'evaluation', 1)
                pred = learner.predict_sequence((first, second), state)
                if pred is not None:
                    two_covered += 1
                    two_correct += int(pred == expected)
    # Teacher-only diagnostics. No role/port permutation given to the learner.
    aliases_correct = 0
    for idx, port in enumerate(PORTS):
        ids = r['ports'][port]['source_action_matches']
        if ACTIONS[permutation[idx]] in ids:
            aliases_correct += 1
    return {'seed': seed, 'case': case, 'policy': policy,
            'one_correct': one_correct, 'one_covered': one_covered,
            'one_wrong': one_covered - one_correct,
            'two_correct': two_correct, 'two_covered': two_covered,
            'two_wrong': two_covered - two_correct,
            'source_training_activations': source_training.interventions,
            'source_training_action_cost': source_training.action_cost,
            'frozen_source_unchanged': initial_fingerprint == source.fingerprint,
            'old_example_history_replayed': 0,
            'teacher_only_source_alias_matches': aliases_correct,
            'calibration_actions': r['calibration_actions'],
            'audit_actions': r['audit_actions'], 'learner': r}


def run_study(seeds):
    records = [run_trial(s, case, policy) for s in seeds
               for case in CASES for policy in POLICIES]
    keys = ('one_correct','one_covered','one_wrong','two_correct','two_covered',
            'two_wrong','source_training_activations','source_training_action_cost',
            'calibration_actions','audit_actions')
    summary = {case:{policy:{k:sum(r[k] for r in records if r['case']==case
                                          and r['policy']==policy) for k in keys}
                     for policy in POLICIES} for case in CASES}
    return {'study':'MENTRA_V13_ANONYMOUS_ACTION_MEANING',
            'seeds':list(seeds),'cases':list(CASES),'policies':list(POLICIES),
            'summary':summary,'records':records}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('development','fresh'),required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    result=run_study(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    path=Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result['summary'],sort_keys=True))


if __name__=='__main__':main()
