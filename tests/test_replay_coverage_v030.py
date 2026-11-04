"""V0.30 data and protocol guards; fast tests without training."""
from pathlib import Path
import pytest

from mentra.replay_coverage_v030 import (
    ARMS, MAX_STEPS, NEW_SKILLS, SEEDS, SENTINEL_SPAN, order_draws,
    report_coverage, validate_data, protocol, verify, run,
)


def test_no_old_order_role_sampling_difference():
    assert validate_data()
    for seed in SEEDS:
        for step in (16, 17, 36, 37, 236, 237):
            narrow = order_draws(seed, step, 'first12')
            wide = order_draws(seed, step, 'full840')
            assert [r for r,_ in narrow] == [r for r,_ in wide]
            assert all(i < 12 for _,i in narrow)
            assert all(i < 840 for _,i in wide)


def test_full_rehearsal_coverage_increases_all_roles():
    for seed in SEEDS:
        first = report_coverage(seed,'first12')
        full = report_coverage(seed,'full840')
        for r in NEW_SKILLS:
            assert first[r]['unique_examples'] <= 12
            assert full[r]['unique_examples'] > first[r]['unique_examples']
            assert first[r]['samples'] == full[r]['samples']
    assert len(SENTINEL_SPAN) == 32


def test_frozen_protocol_refuses_edit():
    p = protocol()
    verify(p)
    altered = dict(p)
    altered['steps']=1
    with pytest.raises(ValueError):
        verify(altered)


def test_no_overwrite_without_training(tmp_path: Path):
    p=tmp_path/'existing.json'
    p.write_text('keep')
    with pytest.raises(FileExistsError):
        run(protocol(),p)
    assert p.read_text() == 'keep'


def test_bad_training_step_rejected():
    with pytest.raises(ValueError):
        order_draws(SEEDS[0], 1, 'first12')
    with pytest.raises(ValueError):
        order_draws(SEEDS[0], 16, 'unknown')
