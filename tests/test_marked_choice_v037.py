"""Fast V0.37 protocol/split guards; do not train or open independent final."""
import json

import pytest

from mentra.marked_choice_v037 import (
    COUNT, SEEDS, SOURCE, cases, fresh_delimiter, integrity, protocol,
    qualifies, schedule, sha, split_triples,
)


def test_new_words_disjoint_and_counts():
    pool = split_triples()
    assert all(len(pool[k]) == n for k, n in COUNT.items())
    words = [{w for tri in pool[k] for w in tri} for k in COUNT]
    assert all(not words[i] & words[j] for i in range(3) for j in range(i + 1, 3))


def test_each_position_answer_is_enclosed_and_other_words_are_distractors():
    assert integrity()
    for cell, examples in cases('validation').items():
        assert len(examples) == COUNT['validation']
        for x in examples:
            wrap = f'[{x.answer}]' if cell.startswith('square') else f'({x.answer})'
            assert x.sentence.count(wrap) == 1
            assert len(x.answer) == 4


def test_sealed_final_requires_explicit_gate():
    with pytest.raises(PermissionError):
        cases('sealed_final')


def test_fixed_rehearsal_schedule_and_sources():
    for lineage, seed in SEEDS.items():
        assert lineage in SOURCE
        r = schedule(seed)
        assert len(r) == 640
        assert all(len(batch['indices']) == 16 for batch in r)
        assert {row['task'] for row in r} == {'new', 'old_delimiter', 'old_copy', 'old_qa', 'language'}
    assert len(fresh_delimiter()['square']) == COUNT['validation']


def test_mastery_rejects_position_failure_and_copy_forgetting():
    val = {key: {'correct':22,'total':24} for key in cases('validation')}
    base = {'historical_delimiter':{'wrapper1':{'correct':61},'wrapper2':{'correct':60}},
            'fresh_delimiter':{'square':{'correct':22},'round':{'correct':22}},
            'language':{'loss':0.3}}
    current = {'who':{'correct':12},'action':{'correct':11},'copy':{'correct':24},
               'historical_delimiter':{'wrapper1':{'correct':60},'wrapper2':{'correct':58}},
               'fresh_delimiter':{'square':{'correct':21},'round':{'correct':21}},
               'language':{'loss':0.32}}
    assert qualifies(val,current,base)
    val['round_middle']['correct']=21
    assert not qualifies(val,current,base)
    val['round_middle']['correct']=22
    current['fresh_delimiter']['round']['correct']=19
    assert not qualifies(val,current,base)


def test_frozen_protocol_is_json_stable():
    p = protocol()
    assert sha(p) == sha(json.loads(json.dumps(p)))
    assert p['protocol_sha256'] == sha({k:v for k,v in p.items() if k!='protocol_sha256'})
