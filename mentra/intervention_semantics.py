"""V12: falsify declared parity constraints through differential interventions.

No absolute truth comes from observing sensor differences. If a physical action
really toggles precisely named bit j, a truthful parity sensor with mask m
must change by m[j], independent of starting state or output polarity.
Two independently declared actuation mechanisms and two nuisance contexts can
expose *some* erroneous interpretations. Neither mechanism independence nor
actuator identity is authenticated here. Coordinated deception can pass.
The model stores only bounded delta bits, not before/after examples.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from typing import Final

NUM_BITS: Final = 3
VALID_MASKS: Final = tuple(range(1, 8))


@dataclass(frozen=True)
class Meter:
    name: str
    declared_mask: int
    declared_root: str

    def __post_init__(self):
        if (type(self.name) is not str or not self.name.isidentifier() or
                type(self.declared_root) is not str or not self.declared_root.isidentifier() or
                type(self.declared_mask) is not int or self.declared_mask not in VALID_MASKS):
            raise ValueError('INVALID_METER_SPEC')


class InterventionSemantics:
    """Finite three-bit semantic challenge, two protocols and explicit abstention.

    `single` assumes the first named actuator and context are representative.
    `replicated` challenges each bit with two declared independent mechanisms
    in two contexts. This costs four times more actions; no cost win claimed.
    A challenge determines only which *relative changes* a meter registers,
    never whether its absolute parity orientation or roots are truthful.
    """
    def __init__(self, meters: tuple[Meter, ...], *, protocol: str):
        if (type(meters) is not tuple or len(meters) != 3 or
                any(type(x) is not Meter for x in meters) or
                len({m.name for m in meters}) != 3 or
                len({m.declared_root for m in meters}) != 3):
            raise ValueError('THREE_DECLARED_INDEPENDENT_METERS_REQUIRED')
        if protocol not in ('single', 'replicated') or type(protocol) is not str:
            raise ValueError('INVALID_INTERVENTION_PROTOCOL')
        self.meters = meters
        self.protocol = protocol
        self._lookup = {m.name: m for m in meters}
        self._samples: dict[tuple[str, int, str, int], bool] = {}
        self._models: dict[str, int | None] = {}
        self._status: dict[str, str] = {}
        self._sealed = False
        self._digest = sha256(b'MENTRA_INTERVENTION_SEMANTICS_V12')
        self.action_activations = 0
        self.meter_reads = 0
        self.external_absolute_labels = 0

    def required_queries(self):
        variants = ('primary',) if self.protocol == 'single' else ('primary', 'secondary')
        contexts = (0,) if self.protocol == 'single' else (0, 1)
        return tuple((meter.name, bit, variant, ctx)
                     for meter in self.meters for bit in range(NUM_BITS)
                     for variant in variants for ctx in contexts)

    def next_query(self):
        if self._sealed:
            return None
        return next((q for q in self.required_queries() if q not in self._samples), None)

    def observe(self, meter: str, bit: int, variant: str, context: int,
                before: bool, after: bool):
        if self._sealed:
            raise ValueError('SEALED_CHALLENGE')
        key = (meter, bit, variant, context)
        if key not in self.required_queries():
            raise ValueError('UNSCHEDULED_CHALLENGE')
        if type(before) is not bool or type(after) is not bool:
            raise ValueError('INVALID_SENSOR_BITS')
        if key in self._samples:
            raise ValueError('DUPLICATE_CHALLENGE')
        difference = before != after
        self._samples[key] = difference
        self._digest.update(f'{meter}:{bit}:{variant}:{context}:{int(difference)};'.encode())
        self.action_activations += 1
        self.meter_reads += 2

    def seal(self):
        if self._sealed:
            raise ValueError('ALREADY_SEALED')
        self._sealed = True
        required = set(self.required_queries())
        for spec in self.meters:
            keys = {key for key in required if key[0] == spec.name}
            if not keys <= self._samples.keys():
                self._models[spec.name] = None
                self._status[spec.name] = 'INCOMPLETE_ABSTAIN'
                continue
            mask = 0
            if any(len({self._samples[q] for q in keys if q[1] == bit}) != 1
                   for bit in range(NUM_BITS)):
                self._models[spec.name] = None
                self._status[spec.name] = 'ACTION_OR_CONTEXT_CONFLICT_ABSTAIN'
                continue
            for bit in range(NUM_BITS):
                if self._samples[(spec.name, bit, 'primary', 0)]:
                    mask |= (1 << bit)
            if mask == 0:
                self._models[spec.name] = None
                self._status[spec.name] = 'NON_DISCRIMINATIVE_ABSTAIN'
            else:
                self._models[spec.name] = mask
                self._status[spec.name] = ('SUPPORTED_DECLARED_MASK' if mask == spec.declared_mask
                                           else 'REVISED_FUNCTIONAL_MASK')
        return self.report()

    def predict_delta(self, meter: str, bit_changes: int):
        if meter not in self._lookup:
            raise ValueError('UNKNOWN_METER')
        if type(bit_changes) is not int or bit_changes not in range(8):
            raise ValueError('INVALID_CHANGE_SIGNATURE')
        if not self._sealed:
            return None
        mask = self._models[meter]
        if mask is None:
            return None
        return bool((mask & bit_changes).bit_count() & 1)

    def report(self):
        return {'protocol': self.protocol, 'sealed': self._sealed,
                'meter_status': dict(self._status),
                'inferred_masks': dict(self._models),
                'claimed_masks': {m.name:m.declared_mask for m in self.meters},
                'action_activations': self.action_activations,
                'meter_bit_reads': self.meter_reads,
                'retained_delta_cells': len(self._samples),
                'raw_before_after_history_saved': 0,
                'external_absolute_labels': self.external_absolute_labels,
                'actuator_identity_authenticated': False,
                'actuator_roots_authenticated': False,
                'meter_roots_authenticated': False,
                'absolute_parity_orientation_identifiable': False,
                'coherent_collusion_excluded': False,
                'trace_sha256': self._digest.hexdigest()}
