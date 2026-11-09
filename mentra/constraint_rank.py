"""V11 finite physical-constraint identifiability, not an absolute truth oracle.

Independent linear constraints are more informative than repeated dependent ones.
All instrument roots and constraint semantics are DECLARED, never authenticated.
In rank 2, a unique nearest state is accepted ONLY on an assumed <=1-bit error.
Rank 3 can reconstruct a state ONLY if all independent constraints are truthful.
Systematically dishonest constraints can yield confidently wrong results.
"""
from __future__ import annotations

from hashlib import sha256
from mentra.active_system_id import STATES, _valid_state
from mentra.evidence_quorum import EvidenceQuorum, Instrument

MASKS = {
    'one': (0b111,),
    'two': (0b011, 0b110),
    'redundant_three': (0b011, 0b110, 0b011),
    'three': (0b011, 0b110, 0b111),
}


def parity_mask(state: int, mask: int) -> int:
    _valid_state(state)
    if type(mask) is not int or mask not in range(1, 8):
        raise ValueError('INVALID_CONSTRAINT_MASK')
    return (state & mask).bit_count() & 1


def binary_rank(masks: tuple[int, ...]) -> int:
    if type(masks) is not tuple or any(type(x) is not int or x not in range(1, 8) for x in masks):
        raise ValueError('INVALID_MASKS')
    basis: dict[int, int] = {}
    for mask in masks:
        row = mask
        while row:
            pivot = row.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = row
                break
            row ^= basis[pivot]
    return len(basis)


class ConstraintRankGate:
    """Take declared independent root quorums for full state and each constraint.

    It retains masks, a bounded trace hash and counters, NOT example histories.
    The full-state quorum assumes <=2 faulty independent state roots. Each
    3-meter parity quorum assumes <=1 faulty independent meter root.
    """

    def __init__(self, policy: str):
        if policy not in MASKS:
            raise ValueError('UNKNOWN_CONSTRAINT_POLICY')
        self.policy = policy
        self.masks = MASKS[policy]
        self.rank = binary_rank(self.masks)
        self.state_q = EvidenceQuorum(tuple(Instrument(f's{i}', f'sr{i}', 1)
                                               for i in range(5)), fault_budget=2)
        self.check_q = tuple(EvidenceQuorum(tuple(Instrument(f'c{k}_{i}', f'cr{k}_{i}', 2)
                                                       for i in range(3)), fault_budget=1)
                             for k in range(len(self.masks)))
        self._digest = sha256(b'MENTRA_CONSTRAINT_RANK_V11')
        self.status = 'NOT_OBSERVED'
        self.abstentions = 0
        self.mismatches = 0
        self.repairs = 0
        self.readings = 0

    def read(self, states: dict[str, int], checks: tuple[dict[str, int], ...]):
        if (type(checks) is not tuple or len(checks) != len(self.masks)):
            raise ValueError('INCORRECT_CONSTRAINT_BATCH')
        if (type(states) is not dict or set(states) != set(self.state_q.selected_names) or
                any(type(v) is not int or v not in STATES for v in states.values())):
            raise ValueError('INVALID_STATE_BATCH')
        for q, data in zip(self.check_q, checks):
            if (type(data) is not dict or set(data) != set(q.selected_names) or
                    any(type(v) is not int or v not in (0, 1) for v in data.values())):
                raise ValueError('INVALID_CONSTRAINT_READOUT')
        reported_state = self.state_q.decode(states)
        observed = tuple(q.decode(data) for q, data in zip(self.check_q, checks))
        self.readings += 5 + 3 * len(self.masks)
        self._digest.update(f'{reported_state}:{observed};'.encode())
        if reported_state is None or any(bit is None for bit in observed):
            self.status = 'NO_QUORUM_ABSTAIN'
            self.abstentions += 1
            return None
        compatible = tuple(state for state in STATES if all(
            parity_mask(state, mask) == bit for mask, bit in zip(self.masks, observed)))
        if not compatible:
            self.status = 'INCOHERENT_CONSTRAINTS_ABSTAIN'
            self.abstentions += 1
            return None
        if reported_state in compatible:
            self.status = 'CONSTRAINT_MATCH_UNDER_ASSUMPTIONS'
            return reported_state
        self.mismatches += 1
        if self.rank == 3 and len(compatible) == 1:
            self.status = 'FULL_RANK_RECONSTRUCTION_ASSUMED_TRUTHFUL'
            self.repairs += 1
            return compatible[0]
        if self.rank == 2:
            nearest = tuple(state for state in compatible if (state ^ reported_state).bit_count() == 1)
            if len(nearest) == 1:
                self.status = 'ONE_BIT_REPAIR_ASSUMED_MAX_ONE_ERROR'
                self.repairs += 1
                return nearest[0]
        self.status = 'NON_IDENTIFIABLE_ABSTAIN'
        self.abstentions += 1
        return None

    def report(self):
        return {'policy': self.policy, 'constraint_masks': list(self.masks),
                'independent_constraint_rank': self.rank,
                'unanchored_solution_count': 1 << (3 - self.rank),
                'last_status': self.status,
                'physical_checks': self.state_q.probes,
                'state_reads': self.state_q.sensor_reads,
                'constraint_reads': sum(q.sensor_reads for q in self.check_q),
                'sensor_read_cost': self.state_q.read_cost + sum(q.read_cost for q in self.check_q),
                'mismatches': self.mismatches, 'repairs': self.repairs,
                'abstentions': self.abstentions,
                'declared_independence_authenticated': False,
                'constraint_truth_independently_verified': False,
                'one_bit_error_bound_authenticated': False,
                'raw_history_saved': 0,
                'trace_sha256': self._digest.hexdigest()}
