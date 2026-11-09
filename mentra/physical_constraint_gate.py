"""V10 research: conditional cross-modality check, NOT an absolute truth oracle.

A five-root full-state quorum is compared with a separate three-root parity
measurement of the physical post-action state. The two modalities have declared
root independence (not authenticated). Truth of the parity modality and its
physics are external assumptions, not inferred. A parity match supplies only
one bit of constraint, never uniquely identifies the true three-bit state.
"""
from __future__ import annotations
from hashlib import sha256
from mentra.evidence_quorum import EvidenceQuorum, Instrument
from mentra.active_system_id import _valid_state


def parity(state: int) -> int:
    _valid_state(state)
    return state.bit_count() & 1


class PhysicalConstraintGate:
    """Cross-check only, fail closed on unresolved or contradictory evidence.

    Costs apply to *both* modalities on every valid observation. No sensor or
    action ancestry is authenticated, and majority fault limits are assumed.
    """
    def __init__(self, state_instruments: tuple[Instrument, ...],
                 parity_instruments: tuple[Instrument, ...]):
        self.states = EvidenceQuorum(state_instruments, fault_budget=2)
        self.parities = EvidenceQuorum(parity_instruments, fault_budget=1)
        state_roots = {v.declared_root for v in self.states.instruments}
        parity_roots = {v.declared_root for v in self.parities.instruments}
        if set(self.states.selected_names) & set(self.parities.selected_names):
            raise ValueError('MODALITY_NAMES_MUST_BE_DISJOINT')
        self._supported = (self.states.supported and self.parities.supported and
                           not state_roots.intersection(parity_roots))
        self._reason = 'NOT_OBSERVED'
        self.contradictions = 0
        self.abstentions = 0
        self._trace = sha256(b'MENTRA_V10_PHYSICAL_CONSTRAINT_GATE')

    def read(self, state_reports: dict[str, int], parity_reports: dict[str, int]):
        # Validate both *before* spending on either quorum. Avoid bool-as-int.
        if (type(state_reports) is not dict or
                set(state_reports) != set(self.states.selected_names) or
                type(parity_reports) is not dict or
                set(parity_reports) != set(self.parities.selected_names)):
            raise ValueError('MISSING_OR_UNREQUESTED_MODALITY_READOUT')
        for v in state_reports.values():
            _valid_state(v)
        for v in parity_reports.values():
            if type(v) is not int or v not in (0, 1):
                raise ValueError('INVALID_PARITY_METER_READING')
        reported_state = self.states.decode(state_reports)
        reported_parity = self.parities.decode(parity_reports)
        self._trace.update(f'{reported_state}:{reported_parity};'.encode())
        if not self._supported:
            self._reason = 'UNAUTHENTICATED_OR_SHARED_DECLARED_ROOTS'
            self.abstentions += 1
            return None
        if reported_state is None or reported_parity is None:
            self._reason = 'MODALITY_NO_QUORUM'
            self.abstentions += 1
            return None
        if parity(reported_state) != reported_parity:
            self._reason = 'CROSS_MODAL_CONSERVATION_CONTRADICTION'
            self.contradictions += 1
            self.abstentions += 1
            return None
        self._reason = 'PARITY_CONSISTENT_UNDER_DECLARED_ASSUMPTIONS'
        return reported_state

    def report(self):
        return {'status': self._reason,
                'state_quorum': self.states.report(),
                'parity_quorum': self.parities.report(),
                'cross_modal_contradictions': self.contradictions,
                'abstentions': self.abstentions,
                'all_declared_roots_separate': self._supported,
                'physical_parity_law_independently_proven': False,
                'independence_authenticated': False,
                'absolute_physical_truth_certified': False,
                'state_sensor_reads': self.states.sensor_reads,
                'parity_meter_reads': self.parities.sensor_reads,
                'total_read_cost': self.states.read_cost + self.parities.read_cost,
                'raw_examples_saved': 0,
                'trace_sha256': self._trace.hexdigest()}
