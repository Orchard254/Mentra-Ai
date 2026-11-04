"""V0.19: fixed/varied fairness, independent split and immutable protocol."""
import copy
import json
from pathlib import Path

import pytest

from mentra.format_transfer_v019 import (
    SEEDS, TRAIN_FORMS, VALIDATION_FORMS, FINAL_FORMS,
    PAIRS, VAL_PAIRS, FINAL_PAIRS, STEPS, CHECKS,
    _new_batch_specs, _render_new_batch, _rank, _semantics,
    check_data, pair_cases, protocol, verify_protocol, run)
from mentra.order_curriculum import NEW_SKILLS


def test_split_oracle_and_no_previous_format_reuse():
    samples=check_data()
    assert [len(samples[k]) for k in ('train','val','test')]==[16,16,16]
    assert all(samples[a].isdisjoint(samples[b]) for a,b in (
        ('train','val'),('train','test'),('val','test')))
    assert not _semantics(PAIRS)&_semantics(VAL_PAIRS)
    assert not _semantics(PAIRS)&_semantics(FINAL_PAIRS)
    assert not _semantics(VAL_PAIRS)&_semantics(FINAL_PAIRS)


def test_four_correct_oracle_per_counterfactual_sentence():
    cases=pair_cases(FINAL_PAIRS,FINAL_FORMS)
    assert len(cases)==2
    for group in cases.values():
        assert set(group)==set(NEW_SKILLS)
        assert all(len(group[s])==8 for s in NEW_SKILLS)
        for i in range(8):
            rows=[group[skill][i] for skill in NEW_SKILLS]
            assert all(r.sentence==rows[0].sentence for r in rows)
            assert all(len((r.prompt+r.answer+'\n').encode())<=65 for r in rows)
            assert rows[0].answer!=rows[1].answer
            assert rows[2].answer!=rows[3].answer


def test_matched_batches_differ_only_by_format():
    for seed in SEEDS:
        specs=_new_batch_specs(seed)
        assert len(specs)==STEPS
        assert sum(b is not None for b in specs)==72
        for batch in (specs[0],specs[20],specs[31]):
            fixed=_render_new_batch(batch,'fixed')
            varied=_render_new_batch(batch,'varied')
            assert len(fixed)==len(varied)==16
            assert all(a.answer==b.answer and a.skill==b.skill
                       for a,b in zip(fixed,varied))
            assert all(a.sentence.startswith(('abcde:', 'bcdef:', 'cdefg:', 'defgh:')) for a in fixed)
        assert specs==_new_batch_specs(seed)


def test_validation_rank_prefers_complete_answers():
    x={'families':{'one':{'complete_sentences':{'correct':1,'accuracy':0.25}},
                   'two':{'complete_sentences':{'correct':0,'accuracy':0.0}}},
       'aggregate':{'roles':{s:{'accuracy':0.2} for s in NEW_SKILLS}}}
    assert _rank(x)==(1,0.0,0.2)


def test_protocol_frozen_and_tamper_guard():
    p=protocol();verify_protocol(p)
    assert p==json.loads(json.dumps(p))
    assert p['steps_per_arm']==120 and p['checkpoints']==list(CHECKS)
    bad=copy.deepcopy(p);bad['final_forms'][0]='tampered'
    with pytest.raises(ValueError):verify_protocol(bad)


def test_report_existing_refused_before_model_run(tmp_path):
    path=tmp_path/'keep.json';path.write_text('keep')
    with pytest.raises(FileExistsError):run(protocol(),path)
    assert path.read_text()=='keep'


def test_no_overlapping_train_and_final_forms():
    assert set(TRAIN_FORMS).isdisjoint(FINAL_FORMS)
    assert set(TRAIN_FORMS).isdisjoint(VALIDATION_FORMS)
    assert set(FINAL_FORMS).isdisjoint(VALIDATION_FORMS)
