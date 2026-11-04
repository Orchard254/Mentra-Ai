"""Fast integrity checks for Mentra V0.27; no model training in tests."""
import copy

import pytest

from mentra.relational_records_v027 import (
    ARMS, FORMS, ROLES, decode_facts, encode_facts, make_example,
    make_sentence, matched_schedule, question_catalog, split_events,
    validate_data, protocol, verify, answer_catalog, SOURCE_SHA,
)


def test_splits_and_context_integrity():
    assert validate_data()
    train, heldout, novel = split_events()
    assert (len(train), len(heldout), len(novel)) == (24, 20, 8)
    assert len(set(train).intersection(heldout)) == 0


def test_all_forms_preserve_abstract_roles_and_polarity():
    for e in split_events()[0][:4]:
        for form in FORMS:
            sent, truth = make_sentence(e, form)
            assert decode_facts(encode_facts(truth)) == truth
            assert truth['negated'] == ('yes' if 'negative' in form else 'no')
            for arm in ARMS:
                for role in ROLES:
                    row = make_example(e, form, arm, role)
                    assert row.sentence == sent
                    assert len((row.prompt + row.answer + '\n').encode()) <= 65


def test_unknown_not_entailed_and_resolver_coverage():
    _, truth = make_sentence(split_events()[0][0], 'passive_negative')
    questions = question_catalog(truth)
    assert len(questions) == 7
    assert questions[-1] == {'question': 'What color was the patient?', 'answer': 'not stated', 'status': 'unknown'}
    assert answer_catalog(truth, truth) == {'correct': 7, 'total': 7, 'coverage': 1}
    assert answer_catalog(None, truth) == {'correct': 0, 'total': 7, 'coverage': 0}
    assert decode_facts('garbage') is None


def test_matched_schedule_and_immutable_protocol():
    for s in (2701, 2702):
        a = matched_schedule(s)
        assert a == matched_schedule(s)
        assert len(a) == 160
        assert sum(x['type'] == 'new' for x in a) == 120
    frozen = protocol()
    assert frozen['source_sha256'] == SOURCE_SHA
    verify(frozen)
    bad = copy.deepcopy(frozen)
    bad['learning_rate'] *= 10
    with pytest.raises(ValueError):
        verify(bad)
