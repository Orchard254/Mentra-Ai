"""V0.18: dataset isolation, oracle, context, and protocol guards."""
import copy
import json
import pytest

from mentra.recombination_v018 import (CROSS_PAIRS,NEW_FORMATS,FORMAT,PAIRS,holdout_sets,
                                        validate_sets,protocol,verify_protocol,run,TRAINING_STEPS)
from mentra.learnability_v017 import dataset as training_data
from mentra.qa_data import QAExample


def test_unique_disjoint_train_and_holdouts():
    groups=holdout_sets();train={x.sentence for x in training_data()}
    seen=set()
    for key,rows in groups.items():
        s={r.sentence for r in rows}
        assert len(rows)==4*len(s)
        assert s.isdisjoint(train|seen)
        seen|=s
    assert len(seen)==32


def test_heldout_recombination_and_format_isolation():
    groups=holdout_sets();trainwords={x.answer for x in training_data()}
    assert all(r.answer in trainwords for rows in groups.values() for r in rows)
    assert len(NEW_FORMATS)==2 and FORMAT not in NEW_FORMATS
    assert {r.sentence for r in groups['recombined_same_format']} != {r.sentence for r in training_data()}
    assert len(CROSS_PAIRS)==4 and len(PAIRS)==2


def test_swap_labels_and_all_four_roles():
    groups=holdout_sets()
    for rows in groups.values():
        by_sentence={}
        for r in rows:
            by_sentence.setdefault(r.sentence,{})[r.skill]=r.answer
        assert all(len(roles)==4 for roles in by_sentence.values())
        assert all(len((r.prompt+r.answer+'\n').encode())<=65 for r in rows)


def test_bad_answer_or_duplicate_is_rejected():
    groups=holdout_sets();copy_groups={k:list(v) for k,v in groups.items()}
    r=copy_groups['trained_pairs_new_format'][0]
    copy_groups['trained_pairs_new_format'][0]=QAExample(r.prompt,'abcde' if r.answer!='abcde' else 'bcdef',r.skill,r.sentence)
    with pytest.raises(ValueError,match='Oracle mismatch'):validate_sets(copy_groups)
    copy_groups={k:list(v) for k,v in groups.items()}
    copy_groups['recombined_same_format'][1]=copy_groups['recombined_same_format'][0]
    with pytest.raises(ValueError,match='Duplicate'):validate_sets(copy_groups)


def test_frozen_payload_and_tamper():
    p=protocol()
    assert json.loads(json.dumps(p))==p
    verify_protocol(p)
    assert p['train_steps']==TRAINING_STEPS
    changed=copy.deepcopy(p);changed['train_steps']=999
    with pytest.raises(ValueError):verify_protocol(changed)


def test_report_not_overwritten(tmp_path):
    output=tmp_path/'exists.json';output.write_text('DO NOT CHANGE')
    with pytest.raises(FileExistsError):run(protocol(),output)
    assert output.read_text()=='DO NOT CHANGE'
