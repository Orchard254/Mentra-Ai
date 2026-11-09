"""Strict inference-only tensor boundary for Mentra's prospective V2 study.

The model receives only demonstrations and a query. Training targets are kept
separate. Reconstruct cases from immutable public sources before conversion;
never trust caller-provided labels or unvalidated rule/phase metadata.

This module cannot train a model and performs no optimizer steps. It is NOT a
Foundation V1 runner or authorization mechanism.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from mentra.relation_study_v2 import Case, make_case


@dataclass(frozen=True)
class InferenceBatch:
    demonstrations: object
    queries: object
    _targets: object

    def model_inputs(self) -> tuple[object, object]:
        """Explicit allowlist for SharedRelationalStudent.forward."""
        return self.demonstrations, self.queries

    def reference_targets(self):
        """For read-only comparisons only; no loss/optimizer here."""
        return self._targets


def make_inference_batch(cases: Sequence[Case], phase: str) -> InferenceBatch:
    if phase not in ('train', 'selection'):
        raise PermissionError('RESERVED_OR_UNREGISTERED_PHASE_FORBIDDEN')
    if not isinstance(cases, (list, tuple)) or not cases:
        raise ValueError('EMPTY_OR_INVALID_CASE_COLLECTION')
    if not isinstance(cases[0], Case) or cases[0].phase != phase:
        raise PermissionError('UNTRUSTED_OR_CROSS_PHASE_CASE')
    count = len(cases[0].demonstrations)
    if count not in (3, 6):
        raise ValueError('INVALID_DEMONSTRATION_COUNT')
    inputs, queries, targets = [], [], []
    for row in cases:
        if not isinstance(row, Case) or row.phase != phase:
            raise PermissionError('UNTRUSTED_OR_CROSS_PHASE_CASE')
        if len(row.demonstrations) != count:
            raise ValueError('MIXED_DEMONSTRATION_COUNTS')
        canonical = make_case(row.phase, row.coefficients, row.geometry_id, count)
        if canonical != row:
            raise AssertionError('TAMPERED_OR_NONCANONICAL_RELATION_CASE')
        student = row.learner_payload()
        if set(student) != {'demonstrations', 'query', 'target'}:
            raise AssertionError('EXTRANEOUS_MODEL_FEATURE')
        inputs.append(student['demonstrations'])
        queries.append(student['query'])
        targets.append(student['target'])
    import torch
    return InferenceBatch(torch.tensor(inputs, dtype=torch.long),
                          torch.tensor(queries, dtype=torch.long),
                          torch.tensor(targets, dtype=torch.long))
