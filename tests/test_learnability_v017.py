"""V0.17 tiny fit diagnostic data/label/protocol and measure invariants."""
import copy
import json
from pathlib import Path

import pytest
import torch

from mentra.learnability_v017 import (
    dataset, validate_dataset, protocol, verify_protocol, measure, EXPECTED_SENTENCES,
    EXPECTED_EXAMPLES, NEW_SKILLS, PAIRS, FORMAT, CONTEXT_REQUIRED,
)
from mentra.qa_data import QAExample
from mentra.teach import qa_batch
from mentra.tokenizer import ByteTokenizer


def test_exactly_four_distinct_sentences_with_all_roles():
    rows=dataset()
    assert len(rows)==EXPECTED_EXAMPLES
    groups={r.sentence for r in rows}
    assert len(groups)==EXPECTED_SENTENCES
    assert set(r.skill for r in rows)==set(NEW_SKILLS)
    assert all(len((r.prompt+r.answer+'\n').encode())<=CONTEXT_REQUIRED+1 for r in rows)


def test_swap_reverses_both_actor_and_action_roles():
    rows=dataset()
    by_sentence={}
    for r in rows:by_sentence.setdefault(r.sentence,{})[r.skill]=r.answer
    for a1,a2,b1,b2 in PAIRS:
        initial=FORMAT.format(a1=a1,a2=a2,b1=b1,b2=b2)
        swapped=FORMAT.format(a1=a2,a2=a1,b1=b2,b2=b1)
        assert by_sentence[initial]['first_who']==by_sentence[swapped]['last_who']
        assert by_sentence[initial]['first_action']==by_sentence[swapped]['last_action']


def test_wrong_label_is_rejected():
    rows=dataset();bad=rows[:]
    bad[0]=QAExample(rows[0].prompt,'wrong',rows[0].skill,rows[0].sentence)
    with pytest.raises(ValueError,match='oracle'):validate_dataset(bad)


def test_duplicate_role_is_rejected():
    rows=dataset();bad=rows[:];bad[1]=bad[0]
    with pytest.raises(ValueError,match='Duplicate role'):validate_dataset(bad)


def test_answer_byte_masking_covers_no_prompt_bytes():
    tok=ByteTokenizer();rows=dataset();x,y=qa_batch(rows,tok,'cpu')
    assert len(rows)==x.shape[0]
    for i,r in enumerate(rows):
        prompt_bytes=len(tok.encode(r.prompt))
        assert torch.all(y[i,:prompt_bytes-1]==-100)
        target=tok.encode(r.answer+'\n')
        assert y[i,prompt_bytes-1:prompt_bytes-1+len(target)].tolist()==target


def test_frozen_protocol_digest_and_tampering():
    frozen=protocol();verify_protocol(frozen)
    assert json.loads(json.dumps(frozen))==frozen
    tampered=copy.deepcopy(frozen);tampered['optimization_steps']+=1
    with pytest.raises(ValueError):verify_protocol(tampered)


def test_measure_returns_both_teacher_forced_and_greedy():
    from mentra.compositional_curriculum import load_model
    from mentra.learnability_v017 import SOURCE
    torch.set_num_threads(2)
    m=load_model(SOURCE,'cpu');r=dataset();t=ByteTokenizer()
    ans=measure(m,r,t,qa_batch(r,t,'cpu'))
    assert 0<=ans['teacher_forced_byte_accuracy']<=1
    assert 0<=ans['greedy_question_correct']<=EXPECTED_EXAMPLES
    assert 0<=ans['complete_sentences_correct']<=EXPECTED_SENTENCES
    assert ans['teacher_forced_correct']<=ans['teacher_forced_total']


def test_no_overwrite_existing_report(tmp_path):
    from mentra.learnability_v017 import run
    target=tmp_path/'record.json';target.write_text('preserve')
    with pytest.raises(FileExistsError):run(protocol(),target)
    assert target.read_text()=='preserve'
