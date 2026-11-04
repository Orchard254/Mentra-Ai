"""Non-training tests of V0.26 protocol integrity and matched curricula."""
import copy
import json
from pathlib import Path
import pytest

from mentra.lexical_bridge_v026 import (
    ARMS, SEEDS, STEPS, auxiliary_batch, data_integrity, new_task_batches, protocol, verify, run,
)


def test_data_integrity():
    assert data_integrity()
    for seed in SEEDS:
        a,b=(new_task_batches(seed, arm) for arm in ARMS)
        assert len(a)==len(b)==120
        assert sum('was not' in row.sentence for batch in b for row in batch)==24*16
        assert sum('was not' in row.sentence for batch in a for row in batch)==0


def test_frozen_protocol_is_self_consistent():
    p=protocol()
    assert json.loads(json.dumps(p))==p
    assert p['no_final_test'] and p['no_promotion'] and p['no_weights_saved']
    verify(p)
    modified=copy.deepcopy(p)
    modified['seeds']=[999]
    with pytest.raises(ValueError):
        verify(modified)


def test_refuses_overwrite(tmp_path):
    p=tmp_path/'exists.json'
    p.write_text('untouched')
    with pytest.raises(FileExistsError):
        run(protocol(),p)
    assert p.read_text()=='untouched'


def test_auxiliary_is_short_and_omits_target_pattern():
    for seed in SEEDS:
        for arm in ARMS:
            batch=auxiliary_batch(seed,0,arm)
            assert all(' by ' not in e.sentence for e in batch)
            assert all(e.answer=='yes' for e in batch)
