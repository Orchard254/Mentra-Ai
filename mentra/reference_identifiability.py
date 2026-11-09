"""V5 research: learn invariant relations while refusing unidentifiable labels.

Two independently declared actuators must agree across two contexts. Three
independently declared sensor roots permit a one-bad-sensor majority, but root
claims are not authenticated. Nothing here proves a reference is truthful.
Without an EXTERNAL, physically justified absolute anchor the learner may
report only equality/inequality of observations, never true/false semantics.
"""
from __future__ import annotations
from hashlib import sha256
import json


class ReferenceIdentifiability:
    """Constant-size calibration and a polarity-aware prediction contract."""

    def __init__(self, actuators: tuple[str, str], sensors: tuple[str, str, str],
                 declared_roots: tuple[str, str, str]):
        if (type(actuators) is not tuple or len(actuators) != 2 or
                any(type(s) is not str or not s.isidentifier() for s in actuators) or
                len(set(actuators)) != 2):
            raise ValueError('TWO_VALID_ACTUATORS_REQUIRED')
        if (type(sensors) is not tuple or len(sensors) != 3 or
                any(type(s) is not str or not s.isidentifier() for s in sensors) or
                len(set(sensors)) != 3):
            raise ValueError('THREE_VALID_SENSORS_REQUIRED')
        if (type(declared_roots) is not tuple or len(declared_roots) != 3 or
                any(type(x) is not str or not x.isidentifier() for x in declared_roots) or
                len(set(declared_roots)) != 3):
            raise ValueError('THREE_DISTINCT_DECLARED_ROOTS_REQUIRED')
        self.actuators, self.sensors = actuators, sensors
        self._roots = declared_roots
        self._cells: dict[tuple[str, bool, int], bool] = {}
        self._trace = sha256(b'MENTRA_REFERENCE_IDENTIFIABILITY_V5')
        self._status = 'COLLECTING'
        self._zero_read: bool | None = None
        self._anchor: bool | None = None
        self.bits_seen = 0
        self.actions_seen = 0

    @staticmethod
    def _decode(readings: tuple[tuple[bool, ...], ...]) -> bool:
        if (type(readings) is not tuple or len(readings) != 3 or
                any(type(row) is not tuple or len(row) != 5 or
                    any(type(bit) is not bool for bit in row) for row in readings)):
            raise ValueError('THREE_FIVE_BIT_SENSOR_BATCHES_REQUIRED')
        channel_votes = [sum(row) >= 3 for row in readings]
        return sum(channel_votes) >= 2

    def next_query(self):
        if self._status != 'COLLECTING':
            return None
        return next(((name, command, context)
                     for command in (False, True)
                     for context in (0, 1)
                     for name in self.actuators
                     if (name, command, context) not in self._cells), None)

    def observe(self, actuator: str, command: bool, context: int,
                readings: tuple[tuple[bool, ...], ...]):
        if self._status != 'COLLECTING':
            raise ValueError('CALIBRATION_SEALED')
        if (actuator not in self.actuators or type(command) is not bool or
                type(context) is not int or context not in (0, 1)):
            raise ValueError('INVALID_CALIBRATION_QUERY')
        key = (actuator, command, context)
        if key in self._cells:
            raise ValueError('DUPLICATE_CELL')
        decoded = self._decode(readings)
        self._cells[key] = decoded
        self._trace.update(f'{actuator}:{int(command)}:{context}:{int(decoded)};'.encode())
        self.bits_seen += 15
        self.actions_seen += 1

    def seal(self, *, externally_verified_command_zero: bool | None = None):
        """The optional anchor is NOT inferred from reports: caller must verify it.

        A false supplied anchor can make absolute predictions confidently wrong.
        """
        if self._status != 'COLLECTING':
            raise ValueError('ALREADY_SEALED')
        if (externally_verified_command_zero is not None and
                type(externally_verified_command_zero) is not bool):
            raise ValueError('INVALID_EXTERNAL_ANCHOR')
        if len(self._cells) != 8:
            self._status = 'INCOMPLETE_ABSTAIN'
            return self._status
        for cmd in (False, True):
            observed = {self._cells[(act, cmd, ctx)]
                        for act in self.actuators for ctx in (0, 1)}
            if len(observed) != 1:
                self._status = 'REFERENCE_CONFLICT_ABSTAIN'
                return self._status
        zero = self._cells[(self.actuators[0], False, 0)]
        one = self._cells[(self.actuators[0], True, 0)]
        if zero == one:
            self._status = 'NONDISCRIMINATIVE_ABSTAIN'
            return self._status
        self._zero_read = zero
        self._anchor = externally_verified_command_zero
        self._status = ('ANCHORED_UNDER_EXTERNAL_ASSUMPTION' if self._anchor is not None
                        else 'RELATIVE_ONLY_UNIDENTIFIED')
        return self._status

    def predict_absolute(self, readings: tuple[tuple[bool, ...], ...]):
        decoded = self._decode(readings)
        if self._status != 'ANCHORED_UNDER_EXTERNAL_ASSUMPTION':
            return None
        return self._anchor if decoded == self._zero_read else not self._anchor

    def predict_same(self, a: tuple[tuple[bool, ...], ...],
                     b: tuple[tuple[bool, ...], ...]):
        da, db = self._decode(a), self._decode(b)
        if self._status not in ('RELATIVE_ONLY_UNIDENTIFIED',
                                'ANCHORED_UNDER_EXTERNAL_ASSUMPTION'):
            return None
        return da == db

    def report(self):
        return {'status': self._status, 'calibration_cells': len(self._cells),
                'sensor_bits_seen': self.bits_seen, 'actuator_uses': self.actions_seen,
                'retained_scalar_cells': len(self._cells), 'raw_examples_saved': 0,
                'declared_sensor_roots': self._roots,
                'declared_roots_authenticated': False,
                'external_anchor_supplied': self._anchor is not None,
                'external_anchor_truth_independently_verified': False,
                'sensor_majority_assumes_at_most_one_bad_root': True,
                'calibration_sha256': self._trace.hexdigest()}
