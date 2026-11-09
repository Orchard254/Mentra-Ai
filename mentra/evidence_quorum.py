"""V9: assumption-labelled, root-diverse physical evidence for concept revision.

A quorum is a *conditional* certificate: at most f independently rooted
instruments can be dishonest. Declared provenance is not authenticated. A
majority does NOT prove truth if more roots are compromised or ancestry is
misreported. This module does not infer an absolute semantic reference.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

from mentra.active_system_id import _valid_state


@dataclass(frozen=True)
class Instrument:
    name: str
    declared_root: str
    read_cost: int

    def __post_init__(self):
        if (type(self.name) is not str or not self.name.isidentifier() or
                type(self.declared_root) is not str or not self.declared_root.isidentifier() or
                type(self.read_cost) is not int or self.read_cost < 1):
            raise ValueError('INVALID_INSTRUMENT')


class EvidenceQuorum:
    """Five devices; use the cheapest 2*f+1 disjoint declared roots.

    Each observation returns a 3-bit *physical* transition state from each
    selected device. No ground truth, corruption identity, or teacher law is
    visible to the learner. Abstention is a result, not a wrong label.
    """
    def __init__(self, instruments: tuple[Instrument, ...], *, fault_budget: int,
                 max_read_cost: int | None = None):
        if (type(instruments) is not tuple or len(instruments) < 3 or
                len(instruments) > 12 or
                any(type(item) is not Instrument for item in instruments) or
                len({item.name for item in instruments}) != len(instruments)):
            raise ValueError('INVALID_INSTRUMENT_PORTFOLIO')
        if type(fault_budget) is not int or fault_budget not in (1, 2):
            raise ValueError('INVALID_FAULT_BUDGET')
        if max_read_cost is not None and (type(max_read_cost) is not int or max_read_cost < 1):
            raise ValueError('INVALID_READ_COST_BUDGET')
        self.fault_budget = fault_budget
        self.max_read_cost = max_read_cost
        # Select the cheapest representative from each *declared* root.
        representative = {}
        for item in sorted(instruments, key=lambda i: (i.read_cost, i.name)):
            representative.setdefault(item.declared_root, item)
        selected = sorted(representative.values(), key=lambda i: (i.read_cost, i.name))
        self.instruments = tuple(selected[:2 * fault_budget + 1])
        self.supported = len(self.instruments) == 2 * fault_budget + 1
        self._cost_per_probe = sum(item.read_cost for item in self.instruments)
        if max_read_cost is not None and self._cost_per_probe > max_read_cost:
            self.supported = False
        self._trace = sha256(b'MENTRA_V9_EVIDENCE_QUORUM')
        self.probes = 0
        self.sensor_reads = 0
        self.read_cost = 0
        self.abstentions = 0
        self.conflicts = 0
        self._last_reason = None

    @property
    def selected_names(self):
        return tuple(item.name for item in self.instruments)

    def decode(self, readouts: dict[str, int]):
        """Prevalidate selected readouts before adding costs or mutating state."""
        if type(readouts) is not dict or set(readouts) != set(self.selected_names):
            raise ValueError('WRONG_SELECTED_READOUTS')
        for value in readouts.values():
            _valid_state(value)
        self.probes += 1
        self.sensor_reads += len(readouts)
        self.read_cost += self._cost_per_probe
        self._trace.update(json.dumps(tuple(sorted(readouts.items())),
                                     separators=(',', ':')).encode())
        if not self.supported:
            self.abstentions += 1
            self._last_reason = 'INSUFFICIENT_DECLARED_ROOTS_OR_BUDGET'
            return None
        counts = {}
        for value in readouts.values():
            counts[value] = counts.get(value, 0) + 1
        agreement = max(counts.values())
        if agreement < len(self.instruments) - self.fault_budget:
            self.abstentions += 1
            self.conflicts += 1
            self._last_reason = 'NO_FAULT_BOUNDED_QUORUM'
            return None
        candidates = [value for value, n in counts.items()
                      if n >= len(self.instruments) - self.fault_budget]
        if len(candidates) != 1:
            self.abstentions += 1
            self.conflicts += 1
            self._last_reason = 'NON_UNIQUE_QUORUM'
            return None
        self._last_reason = 'CONDITIONAL_QUORUM'
        return candidates[0]

    def report(self):
        return {'status': self._last_reason or 'UNOBSERVED',
                'assumed_max_faulty_declared_roots': self.fault_budget,
                'declared_roots_authenticated': False,
                'physical_reference_authenticated': False,
                'roots_selected': [item.declared_root for item in self.instruments],
                'selected_names': list(self.selected_names),
                'probe_count': self.probes,
                'sensor_reads': self.sensor_reads,
                'sensor_read_cost': self.read_cost,
                'abstentions': self.abstentions,
                'conflicts': self.conflicts,
                'raw_sensor_examples_saved': 0,
                'trace_sha256': self._trace.hexdigest()}
