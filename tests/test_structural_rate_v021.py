"""V0.21 split integrity, strict selection and fixed-spec checkpoint guards."""
import copy
import json
from pathlib import Path

import pytest

from mentra.structural_rate_v021 import (
    RATES, SEEDS, CHECKS, STEPS, VAL_FORMS, FINAL_FORMS,
    check_splits, heldout_pairs, manifest, protocol, verify, qualifies,
    rank, run, validation_sets,
)
from mentra.format_transfer_v019 import _semantics, PAIRS, VAL_PAIRS, FINAL_PAIRS
from mentra.recombination_v018 import CROSS_PAIRS
from mentra.order_curriculum import NEW_SKILLS


def test_semantic_lexical_collision_guards():
    val, final = check_splits()
    assert val == heldout_pairs()[0] and final == heldout_pairs()[1]
    assert len(val) == len(final) == 4
    earlier = _semantics((*PAIRS, *CROSS_PAIRS, *VAL_PAIRS, *FINAL_PAIRS))
    assert not (_semantics(val) | _semantics(final)) & earlier
    assert not _semantics(val) & _semantics(final)


def test_unseen_structures_and_balanced_four_answers():
    assert len(set(VAL_FORMS + FINAL_FORMS)) == 4
    cases = validation_sets()
    assert set(cases) == {'recombined_familiar', 'seen_novel', 'recombined_novel', 'training'}
    for key, length in [('recombined_familiar', 8), ('seen_novel', 8),
                        ('recombined_novel', 16), ('training', 16)]:
        groups = cases[key]
        assert sum(len(role['first_who']) for role in groups.values()) == length
        for group in groups.values():
            assert set(group) == set(NEW_SKILLS)
            for i in range(len(group['first_who'])):
                rows = [group[role][i] for role in NEW_SKILLS]
                assert len(set(r.sentence for r in rows)) == 1
                assert len(set(r.answer for r in rows)) == 4
                assert all(len((r.prompt + r.answer + '\n').encode()) <= 65 for r in rows)


def test_reproducible_matched_training_schedule():
    assert len(SEEDS) == len(RATES) == 2
    assert CHECKS == (40, 80, 120) and STEPS == 120
    for seed in SEEDS:
        assert manifest(seed) == manifest(seed)
        assert manifest(seed)['new'] == 72
        assert manifest(seed)['replay'] == 48


def test_gate_rejects_missing_family_or_old_role_loss():
    def record(first, second):
        return {'recombined_novel':{'complete':{'correct': first+second},
                'per_format':{'form_0':{'correct':first},'form_1':{'correct':second}}},
                'seen_novel':{'complete':{'correct':0}},
                'recombined_familiar':{'complete':{'correct':0}}}
    assert not qualifies(record(1, 1), False)
    assert not qualifies(record(2, 0), True)
    assert qualifies(record(1, 1), True)
    assert rank(record(3, 1)) > rank(record(1, 1))


def test_protocol_is_immutable():
    p = protocol()
    verify(p)
    assert p == json.loads(json.dumps(p))
    assert p['independent_final_novel_sentences'] == 24
    assert p['no_weights_saved'] and p['no_official_promotion']
    modified = copy.deepcopy(p)
    modified['learning_rates']['reduced'] = 0.005
    with pytest.raises(ValueError):
        verify(modified)


def test_refuse_overwriting_output_before_training(tmp_path):
    p=tmp_path/'existing.json'
    p.write_text('keep me')
    with pytest.raises(FileExistsError):
        run(protocol(), p)
    assert p.read_text() == 'keep me'
