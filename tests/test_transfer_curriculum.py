"""V0.12 protocol, no-leakage and paired-curriculum tests (no checkpoint needed)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mentra.order_curriculum import NEW_SKILLS
from mentra.transfer_curriculum import (
    PILOT_SEED, SEEDS, TRAIN_FORMATS, VALIDATION, FINAL,
    available_lexicons, check_formats, family_cases, make_pairs, protocol,
    qa_samples, samples_for_step, verify_protocol,
)


def test_format_collision_with_all_historical_templates():
    check_formats()
    assert len(TRAIN_FORMATS) == 8
    assert len(VALIDATION) == len(FINAL) == 4


def test_three_seed_lexicons_are_disjoint_and_unique():
    data=available_lexicons((PILOT_SEED,*SEEDS))
    vocab=[]
    for parts in data.values():
        for stage in ('train','val','test'):
            vocab.extend(parts[stage]['actors']+parts[stage]['actions'])
    assert len(vocab)==len(set(vocab))


def test_frozen_manifest_does_not_change_and_contains_all_splits(tmp_path):
    p=protocol()
    verify_protocol(json.loads(json.dumps(p)))
    p['train_formats'][0]='tampered'
    with pytest.raises(ValueError):verify_protocol(p)


def test_both_event_orderings_are_present_on_validation_and_final():
    vocab=available_lexicons((1212,))[1212]
    for stage in ('val','test'):
        rows=family_cases(vocab,1212,stage)
        assert set(rows)==set(VALIDATION)
        for family, skills in rows.items():
            assert all(len(skills[s])==32 for s in NEW_SKILLS)
            sentences=set(e.sentence for e in skills['first_who'])
            assert len(sentences)==32
            for i in range(0,32,2):
                assert skills['first_who'][i].answer == skills['last_who'][i+1].answer
                assert skills['last_action'][i].answer == skills['first_action'][i+1].answer


def test_no_prompt_overflow_for_all_stages_and_longest_word():
    for fmt in (*TRAIN_FORMATS,*VALIDATION.values(),*FINAL.values()):
        rows=qa_samples(fmt,'abcde','efghi','hgfed','dcbaa')
        assert {s:len((e.prompt+e.answer+'\n').encode()) for s,e in rows.items()}
        assert all(len((e.prompt+e.answer+'\n').encode())<=65 for e in rows.values())


def test_control_and_diverse_same_pairs_order_and_label():
    from random import Random
    words=available_lexicons((PILOT_SEED,))[PILOT_SEED]['train']
    pairs=make_pairs(words,seed=PILOT_SEED,stage='train',train_pairs=64)
    c=samples_for_step(Random(55),words,pairs,7,'restricted')
    d=samples_for_step(Random(55),words,pairs,7,'diverse')
    assert [(x.skill,x.answer) for x in c]==[(x.skill,x.answer) for x in d]
    assert len(set(x.sentence for x in c))>1
    assert any(x.sentence!=y.sentence for x,y in zip(c,d))
    assert all(x.prompt.endswith(('Who first? ','Who last? ','Action first? ','Action last? ')) for x in d)


def test_final_test_and_validation_exact_templates_never_same():
    assert set(VALIDATION.values()).isdisjoint(FINAL.values())
    assert set(TRAIN_FORMATS).isdisjoint(set(VALIDATION.values())|set(FINAL.values()))
