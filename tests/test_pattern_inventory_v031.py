"""Read-only guards for the V0.31 pattern/skill baseline inventory."""
import copy
import pytest

from mentra.pattern_inventory_v031 import (
    PREFIXES, COPY_INDICES, ORDER_INDICES, cases,
    protocol, verify, sha_json, CHECKPOINTS,
)


def test_distinct_historical_diagnostic_subsets():
    assert not set(ORDER_INDICES).intersection(range(0, 96, 3))
    assert not set(COPY_INDICES).intersection(range(12))
    assert len(ORDER_INDICES) == 32 and len(COPY_INDICES) == 24


def test_no_context_overflow_and_actual_case_sizes():
    qa, order, copying = cases()
    assert len(qa) == 3 and len(PREFIXES) == 3
    assert all(len(rows) == 12 for group in qa.values() for rows in group.values())
    assert all(len(rows) == 32 for rows in order.values())
    assert len(copying) == 24


def test_frozen_code_source_and_digest():
    p = protocol()
    assert len(CHECKPOINTS) == 2
    verify(p)
    assert p['protocol_sha256'] == sha_json({k: v for k, v in p.items() if k != 'protocol_sha256'})
    assert p['no_training'] and p['no_final_test'] and p['no_promotion']
    bad = copy.deepcopy(p)
    bad['qa_items_per_role_per_variant'] += 1
    with pytest.raises(ValueError):
        verify(bad)
