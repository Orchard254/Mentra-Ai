"""V23 teacher-independent input partitions for blind certification experiments.

This module intentionally has no imports from teacher, rule, label, or model
modules. The partition must be fixed BEFORE any hidden rule/case is selected.
It cannot prove honest sampling by an external caller; its input is only seed.
"""
from __future__ import annotations

from hashlib import sha256
import random

STATES = tuple(range(64))


def blind_partition(seed):
    """Return reproducible, disjoint 12 ordinary / 40 probe / 12 future states.

    The seed is the only input. The witness set is not filtered for positives,
    rule coverage, teacher-label outcomes, or favorable future-request states.
    """
    if type(seed) is not int or seed < 0 or seed >= 2**63:
        raise ValueError('INVALID_SPLIT_SEED')
    permutation = list(STATES)
    random.Random(f'MENTRA_V23_BLIND_SPLIT|{seed}').shuffle(permutation)
    ordinary = tuple(permutation[:12])
    witness = tuple(permutation[12:52])
    future = tuple(permutation[52:])
    return {'seed':seed, 'ordinary_states':ordinary,
            'witness_states':witness, 'future_request_states':future,
            'permutation_sha256':sha256(bytes(permutation)).hexdigest(),
            'selection_inputs':('seed',),
            'teacher_rule_used':False, 'teacher_labels_used':False,
            'future_request_used_for_witness_selection':False}
