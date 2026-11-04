"""V0.25 semantic-factor curriculum integrity and reproducibility tests."""
import copy
import json

import pytest

from mentra.semantic_factors_v025 import (
    ACTORS, BATCH, ROLES, SEEDS, STEPS, TRAIN_FORMS, FORMS,
    count_rows, pairs, protocol, rows, schedule, validate_splits,
    verify, run,
)


def test_train_heldout_counterfactual_and_lexeme_coverage():
    assert validate_splits()
    train, heldout = pairs()
    assert len(train) == 16 and len(heldout) == 24
    assert set(ACTORS) == {x for a,p,_ in train for x in (a,p)}
    for e in train + heldout:
        assert (e[1], e[0], e[2]) in (train if e in train else heldout)


def test_semantics_and_polarity_are_consistent_across_voice():
    e = pairs()[0][0]
    answer_sets = [[x.answer for x in rows(e, form)] for form in FORMS]
    assert answer_sets[0][:3] == answer_sets[1][:3] == answer_sets[2][:3] == answer_sets[3][:3]
    assert answer_sets[0][-1] == answer_sets[1][-1] == 'no'
    assert answer_sets[2][-1] == answer_sets[3][-1] == 'yes'
    assert 'passive_negative' not in TRAIN_FORMS
    assert all(len(x.prompt+x.answer+'\n') <= 65 for form in FORMS for x in rows(e, form))


def test_matched_multiset_and_all_schedules():
    for seed in SEEDS:
        paired = schedule(seed, 'paired')
        shuffled = schedule(seed, 'shuffled')
        assert len(paired) == len(shuffled) == STEPS*15//20
        assert all(len(b) == BATCH for b in paired+shuffled)
        assert count_rows(paired) == count_rows(shuffled)


def test_frozen_protocol_and_no_overwrite(tmp_path):
    frozen = json.loads(json.dumps(protocol()))
    verify(frozen)
    broken = copy.deepcopy(frozen)
    broken['steps_per_arm'] += 1
    with pytest.raises(ValueError):
        verify(broken)
    dst = tmp_path/'keep.json'
    dst.write_text('do not replace')
    with pytest.raises(FileExistsError):
        run(frozen,dst)
    assert dst.read_text() == 'do not replace'
