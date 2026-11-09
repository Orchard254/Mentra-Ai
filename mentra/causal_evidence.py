"""Independent-evidence checks for a compact learned two-input relationship.

Research prototype, NOT an oracle for truth or malicious intent. The caller
supplies two previously calibrated physical measurement lineages. The model
never receives the teacher's true rule, and copied testimony does not count
as independent corroboration. A shared physical fault can still defeat it.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json

PAIRS = tuple(product((False, True), repeat=2))
READS = 7
QUORUM = 5
GRAMMAR = {0: 'NEVER', 6: 'XOR', 8: 'AND', 9: 'XNOR', 11: 'IMPLIES',
           14: 'OR', 15: 'ALWAYS'}


def _strict_bits(bits):
    if type(bits) is not tuple or len(bits) != READS or any(type(x) is not bool for x in bits):
        raise ValueError('SEVEN_BINARY_READINGS_REQUIRED')
    n = sum(bits)
    if n >= QUORUM:
        return True
    if READS - n >= QUORUM:
        return False
    return None


def _pair(pair):
    return type(pair) is tuple and len(pair) == 2 and all(type(v) is bool for v in pair)


def _sha(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class SensorReadout:
    first: tuple[bool, ...]
    retry: tuple[bool, ...] | None = None


@dataclass(frozen=True)
class MeasurementChannel:
    name: str
    lineage: str

    def __post_init__(self):
        if not self.name or not self.lineage or not self.name.isidentifier():
            raise ValueError('INVALID_PHYSICAL_CHANNEL_IDENTITY')


@dataclass(frozen=True)
class SourceClaim:
    source: str
    lineage: str
    signature: tuple[bool, bool, bool, bool]

    def __post_init__(self):
        if not self.source or not self.lineage or not self.source.isidentifier():
            raise ValueError('INVALID_SOURCE_IDENTITY')
        if (type(self.signature) is not tuple or len(self.signature) != 4 or
                any(type(x) is not bool for x in self.signature)):
            raise ValueError('FOUR_BINARY_CLAIMS_REQUIRED')


class IndependentEvidenceRepair:
    """Fail-closed four-cell experimental verification with held-out audit.

    Prior learned concepts are inputs, not edited.  Four physical *probe*
    contexts infer a generic two-input truth function, and four separate
    physical *audit* contexts test its stability under changed nuisance state.
    Every physical reading is counted, with no stored raw object examples.

    Independence is asserted by provided sensor lineage metadata, NOT proven
    cryptographically. Two correlated compromised sensors can both lie.
    """
    def __init__(self, channels: tuple[MeasurementChannel, MeasurementChannel],
                 *, old_signature: tuple[bool, bool, bool, bool] | None = None):
        if (type(channels) is not tuple or len(channels) != 2 or
                any(type(c) is not MeasurementChannel for c in channels)):
            raise ValueError('TWO_PHYSICAL_CHANNELS_REQUIRED')
        if (old_signature is not None and
                (type(old_signature) is not tuple or len(old_signature) != 4 or
                 any(type(v) is not bool for v in old_signature))):
            raise ValueError('INVALID_OLD_CONCEPT_SIGNATURE')
        self.channels = channels
        self.old_signature = old_signature
        self._fault = None
        self._calibrated = False
        self._claims: list[SourceClaim] = []
        self._probe = {}
        self._audit = {}
        self._raw_sensor_bits = 0
        self._calibration_bits = 0
        self._physical_retries = 0
        self._journal = sha256(b'MENTRA_CAUSAL_EVIDENCE_V1')
        if channels[0].name == channels[1].name or channels[0].lineage == channels[1].lineage:
            self._fault = 'PHYSICAL_INDEPENDENCE_NOT_ESTABLISHED'

    def _quarantine(self, reason):
        self._fault = reason
        return False

    def calibrate(self, controls: dict[str, tuple[tuple[bool, ...], tuple[bool, ...]]]):
        """Check both sensors against externally known OFF and ON stimuli.

        This calibrates ordinary polarity/noise, not targeted common-mode fraud.
        """
        if self._fault:
            return False
        if self._calibrated or type(controls) is not dict or set(controls) != {c.name for c in self.channels}:
            raise ValueError('INVALID_OR_REPEATED_CALIBRATION')
        for channel in self.channels:
            pair = controls[channel.name]
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError('OFF_ON_CALIBRATION_REQUIRED')
            off = _strict_bits(pair[0])
            on = _strict_bits(pair[1])
            self._calibration_bits += 2 * READS
            if off is not False or on is not True:
                return self._quarantine('PHYSICAL_CHANNEL_FAILED_CALIBRATION')
        self._calibrated = True
        return True

    def add_claim(self, claim: SourceClaim):
        if self._fault or not self._calibrated or self._probe:
            raise RuntimeError('CLAIMS_CLOSED_OR_UNCALIBRATED')
        if type(claim) is not SourceClaim or any(c.source == claim.source for c in self._claims):
            raise ValueError('DUPLICATE_OR_INVALID_SOURCE_CLAIM')
        self._claims.append(claim)

    def next_probe(self):
        if self._fault or not self._calibrated:
            return None
        if len(self._probe) < 4:
            # Prioritize disagreement between independent testimony lineages.
            lineages = {}
            for c in self._claims:
                lineages.setdefault(c.lineage, set()).add(c.signature)
            independent = [next(iter(v)) for v in lineages.values() if len(v) == 1]
            def score(p):
                i = PAIRS.index(p)
                disagreement = len(set(sig[i] for sig in independent))
                old_disagreement = sum(sig[i] != self.old_signature[i]
                                       for sig in independent) if self.old_signature else 0
                return (-disagreement, -old_disagreement, i)
            return min((p for p in PAIRS if p not in self._probe), key=score)
        if len(self._audit) < 4:
            return next(p for p in PAIRS if p not in self._audit)
        return None

    def _measure(self, pair, readings):
        if not _pair(pair) or pair != self.next_probe():
            raise ValueError('UNSCHEDULED_PHYSICAL_QUESTION')
        if type(readings) is not dict or set(readings) != {c.name for c in self.channels}:
            raise ValueError('BOTH_PHYSICAL_MEASUREMENTS_REQUIRED')
        # Validate BOTH channels before any counters or fault state are changed.
        validated = []
        for channel in self.channels:
            input_data = readings[channel.name]
            if type(input_data) is SensorReadout:
                first, retry = input_data.first, input_data.retry
            else:
                first, retry = input_data, None
            decision = _strict_bits(first)
            if retry is not None:
                _strict_bits(retry)
            if decision is not None and retry is not None:
                raise ValueError('UNNECESSARY_PHYSICAL_RETRY')
            validated.append((first, retry, decision))
        votes = []
        for first, retry, decision in validated:
            self._raw_sensor_bits += READS
            if decision is None:
                if retry is None:
                    self._quarantine('PHYSICAL_READING_NEEDS_BOUNDED_RETRY')
                    return None
                self._raw_sensor_bits += READS
                self._physical_retries += 1
                yes = sum(first) + sum(retry)
                decision = True if yes >= 9 else False if 14-yes >= 9 else None
            votes.append(decision)
        a, b = votes
        if a is None or b is None:
            self._quarantine('PHYSICAL_EVIDENCE_AMBIGUOUS')
            return None
        if a != b:
            self._quarantine('INDEPENDENT_PHYSICAL_CHANNELS_CONTRADICT')
            return None
        self._journal.update(f'{int(pair[0])}{int(pair[1])}:{int(a)};'.encode())
        return a

    def observe(self, pair, readings):
        if self._fault or not self._calibrated:
            raise RuntimeError('PHYSICAL_VERIFICATION_UNAVAILABLE')
        is_audit = len(self._probe) == 4
        value = self._measure(pair, readings)
        if value is None:
            return False
        if is_audit:
            if self._probe[pair] != value:
                return self._quarantine('MODEL_MISFIT_OR_MEASUREMENT_DRIFT')
            self._audit[pair] = value
        else:
            self._probe[pair] = value
        return True

    @property
    def status(self):
        if self._fault:
            return self._fault
        if not self._calibrated:
            return 'NEEDS_PHYSICAL_CALIBRATION'
        if len(self._probe) < 4:
            return 'NEEDS_CAUSAL_PROBES'
        if len(self._audit) < 4:
            return 'NEEDS_HELDOUT_CAUSAL_AUDITS'
        return 'PHYSICALLY_CORROBORATED_WITHIN_GRAMMAR'

    def predict(self, pair):
        if not _pair(pair):
            raise ValueError('INVALID_GROUNDED_INPUTS')
        if self.status != 'PHYSICALLY_CORROBORATED_WITHIN_GRAMMAR':
            return None
        return self._probe[pair]

    def definition(self):
        if self.status != 'PHYSICALLY_CORROBORATED_WITHIN_GRAMMAR':
            return None
        code = sum((1 << i) for i, p in enumerate(PAIRS) if self._probe[p])
        return {'two_input_rule': GRAMMAR.get(code, f'FOUR_BIT_BOOLEAN_FUNCTION_{code:04b}'),
                'code': code, 'old_concept_retained':
                self.old_signature == tuple(self._probe[p] for p in PAIRS)}

    def source_verdicts(self):
        if self.status != 'PHYSICALLY_CORROBORATED_WITHIN_GRAMMAR':
            return {}  # No source is confirmed or contradicted without audited physical evidence.
        groups = {}
        for claim in self._claims:
            groups.setdefault(claim.lineage, []).append(claim)
        truth = tuple(self._probe[p] for p in PAIRS)
        out = {}
        for lineage, members in groups.items():
            signatures = {c.signature for c in members}
            verdict = ('INCONSISTENT_COPIED_TESTIMONY' if len(signatures) != 1
                       else 'CONSISTENT_WITH_PHYSICAL_CHECKS' if next(iter(signatures)) == truth
                       else 'CONTRADICTED_BY_PHYSICAL_CHECKS')
            for member in members:
                out[member.source] = {'lineage': lineage, 'verdict': verdict}
        return out

    def report(self):
        groups = {c.lineage for c in self._claims}
        return {'status': self.status,
                'physical_sensor_bits': self._raw_sensor_bits,
                'physical_calibration_bits': self._calibration_bits,
                'physical_retry_batches': self._physical_retries,
                'physical_action_probes': len(self._probe)+len(self._audit),
                'independent_claim_lineages': len(groups),
                'claim_messages': len(self._claims),
                'physical_lineages_asserted': [c.lineage for c in self.channels],
                'raw_examples_saved': 0,
                'bounded_rule_parameters': 4,
                'verified_definition': self.definition(),
                'source_verdicts': self.source_verdicts(),
                'trace_sha256': self._journal.hexdigest(),
                'correlated_sensor_compromise_ruled_out': False,
                'sensor_identity_authenticity_established': False,
                'independent_ontology_grounding_proven': False}
