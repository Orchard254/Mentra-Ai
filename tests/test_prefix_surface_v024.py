"""Guardrails for the V0.24b research diagnostic; no final set access."""
import copy
import json
from pathlib import Path

import pytest

from mentra.prefix_surface_v024 import (
    ARMS, EVAL, SEEDS, STEPS, TRAIN_LENGTHS,
    define_protocol, experiment_specs, hash_json, verify_protocol,
    verify_splits, cases, run,
)
from mentra.order_curriculum import NEW_SKILLS


def test_frozen_protocol_roundtrips_and_rejects_mutation():
    saved = json.loads(Path('BENCHMARK_V0.24b_PREFIX_SURFACE_PROTOCOL.json').read_text())
    verify_protocol(saved)
    assert hash_json(saved) == hash_json(define_protocol())
    modified = copy.deepcopy(saved)
    modified['train_prefix_lengths'][1] = 6
    with pytest.raises(ValueError):
        verify_protocol(modified)


def test_matched_batch_schedule_and_diversity():
    assert len(SEEDS) == 3 and len(ARMS) == 2 and STEPS == 80
    assert TRAIN_LENGTHS == (0, 1, 2, 3)
    for seed in SEEDS:
        specs = experiment_specs(seed)
        assert len(specs) == 80
        assert [kind for kind, _ in specs].count('new') == 56
        assert [kind for kind, _ in specs].count('old_order') == 12
        assert [kind for kind, _ in specs].count('old_qa') == 8
        assert [kind for kind, _ in specs].count('copy') == 4
        assert specs == experiment_specs(seed)
        # Prefix symbols do not change which example/role/length is selected.
        assert all(len(rows) == 16 for _, rows in specs)
        assert any(x[-1] == 0 for kind, rows in specs if kind == 'new' for x in rows)
        assert any(x[-1] == 1 for kind, rows in specs if kind == 'new' for x in rows)


def test_four_distinct_targets_and_heldout_exact_sentences():
    assert verify_splits()
    for label, pairs, symbol, length in EVAL:
        d = cases(pairs, symbol * length)
        assert set(d) == set(NEW_SKILLS)
        assert all(len(d[s]) == 4 for s in NEW_SKILLS)
        for i in range(4):
            rows = [d[skill][i] for skill in NEW_SKILLS]
            assert len(set(row.sentence for row in rows)) == 1
            assert len(set(row.answer for row in rows)) == 4


def test_diagnostic_refuses_overwrite(tmp_path):
    output = tmp_path / 'exists.json'
    output.write_text('must remain unchanged')
    with pytest.raises(FileExistsError):
        run(define_protocol(), output)
    assert output.read_text() == 'must remain unchanged'
