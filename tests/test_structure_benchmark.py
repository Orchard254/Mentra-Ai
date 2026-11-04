"""V0.11b frozen protocol / paired-order, structure and lexeme isolation."""
from dataclasses import asdict
import copy
import json
from pathlib import Path

import pytest
import torch

from mentra.model import MentraLM, ModelConfig
from mentra.structure_benchmark import (
    FAMILIES, SEEDS, build_cases, fresh_lexicons_11, hash_json, protocol,
    verify_protocol, rank, readiness, score_stage, run,
)
from mentra.order_curriculum import (NEW_SKILLS, TRAIN_FORMATS as V09_TRAIN,
    VALIDATION_FORMATS as V09_VALID, TEST_FORMATS as V09_TEST)
from mentra.contrastive_curriculum import (VALIDATION_FORMATS as V10_VALID,
    FINAL_FORMATS as V10_TEST)
from mentra.tokenizer import ByteTokenizer


def test_protocol_frozen_and_tamper_rejected():
    p=protocol(3)
    verify_protocol(p)
    verify_protocol(json.loads(json.dumps(p)))
    assert p==protocol(3)
    assert len(p['protocol_sha256'])==64
    fake=copy.deepcopy(p)
    fake['families']['compact']['test']='changed {a1} {b1} {a2} {b2}'
    with pytest.raises(ValueError):
        verify_protocol(fake)
    fake=copy.deepcopy(p)
    fake['readiness_gates']['overall_complete']=0.1
    fake['protocol_sha256']=hash_json({k:v for k,v in fake.items() if k!='protocol_sha256'})
    with pytest.raises(ValueError):
        verify_protocol(fake)


def test_novel_templates_are_disjoint_and_context_fit():
    templates=[v[s] for v in FAMILIES.values() for s in ('val','test')]
    old=set(V09_TRAIN+V09_VALID+V09_TEST+V10_VALID+V10_TEST)
    assert len(templates)==8==len(set(templates))
    assert old.isdisjoint(templates)
    pool=fresh_lexicons_11(3)
    for seed in SEEDS:
        for stage in ('val','test'):
            cases=build_cases(pool[seed][stage],seed,stage,3)
            assert set(cases)==set(FAMILIES)
            for family,by_skill in cases.items():
                assert all(len(by_skill[s])==6 for s in NEW_SKILLS)
                for skill in NEW_SKILLS:
                    for e in by_skill[skill]:
                        assert e.answer in e.sentence
                        assert len((e.prompt+e.answer+'\n').encode())<=65
                        assert e.prompt.endswith('? ')


def test_global_lexical_isolation_across_splits_and_seeds():
    pools=fresh_lexicons_11(24)
    sets=[]
    for seed in SEEDS:
        for stage in ('val','test'):
            actors=set(pools[seed][stage]['actors'])
            actions=set(pools[seed][stage]['actions'])
            assert len(actors)==len(actions)==24
            assert actors.isdisjoint(actions)
            sets.extend((actors,actions))
    assert all(a.isdisjoint(b) for i,a in enumerate(sets) for b in sets[i+1:])
    from mentra.contrastive_curriculum import fresh_vocab_10
    historical={term for seed in (1010,1011,1012,1013) for split in fresh_vocab_10(seed).values()
                for role in ('actors','actions') for term in split[role]}
    assert all(a.isdisjoint(historical) for a in sets)
    with pytest.raises(ValueError):
        fresh_lexicons_11(1)
    with pytest.raises(ValueError):
        fresh_lexicons_11(49)


def test_order_swap_and_all_four_labels():
    words=fresh_lexicons_11(3)
    cases=build_cases(words[1112]['val'],1112,'val',3)
    for fam,by_skill in cases.items():
        for pair in range(3):
            j=2*pair
            e={skill:by_skill[skill][j] for skill in NEW_SKILLS}
            rev={skill:by_skill[skill][j+1] for skill in NEW_SKILLS}
            assert len({e[skill].sentence for skill in NEW_SKILLS})==1
            assert len({rev[skill].sentence for skill in NEW_SKILLS})==1
            assert e['first_who'].answer==rev['last_who'].answer
            assert e['last_who'].answer==rev['first_who'].answer
            assert e['first_action'].answer==rev['last_action'].answer
            assert e['last_action'].answer==rev['first_action'].answer
            assert e['first_who'].answer!=e['last_who'].answer


def test_rank_uses_worst_family_then_complete_and_gates():
    def summary(minfamily, allfour, role):
        return {'worst_family_complete':minfamily,
                'complete_sentences':{'accuracy':allfour},
                'roles':{s:{'accuracy':role} for s in NEW_SKILLS}}
    assert rank(summary(.2,.4,.7)) > rank(summary(.1,.95,.95))
    assert rank(summary(.2,.5,.6)) > rank(summary(.2,.4,.9))
    assert readiness(summary(.25,.5,.6))
    assert not readiness(summary(.24,.9,.9))
    assert not readiness(summary(.25,.49,.9))
    assert not readiness(summary(.25,.5,.59))


def test_small_model_scoring_no_new_weights():
    torch.manual_seed(42)
    model=MentraLM(ModelConfig(context_size=64,n_layers=1,n_heads=2,d_model=32))
    before={k:v.clone() for k,v in model.state_dict().items()}
    words=fresh_lexicons_11(3)[1112]
    result=score_stage(model,{**words,'seed':1112},'val',ByteTokenizer(),3)
    assert result['aggregate']['complete_sentences']['total']==24
    assert result['aggregate']['question_total']['total']==96
    assert all(score['complete_sentences']['total']==6 for score in result['families'].values())
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())


def test_complete_run_rejects_reuse_and_preserves_weights(tmp_path):
    torch.manual_seed(23)
    cfg=ModelConfig(context_size=64,n_layers=1,n_heads=2,d_model=32)
    model=MentraLM(cfg)
    ckpt=tmp_path/'model.pt'
    torch.save({'config':asdict(cfg),'model':model.state_dict(),
                'tokenizer':'utf8-bytes-v1'},ckpt)
    before=ckpt.read_bytes()
    sources={s:{'ordinary':str(ckpt),'contrastive':str(ckpt)} for s in SEEDS}
    dest=tmp_path/'report.json'
    report=run(protocol(3),sources,dest)
    assert dest.is_file()
    assert report['results']['1112']['ordinary']['final_test']['aggregate']['complete_sentences']['total']==24
    assert ckpt.read_bytes()==before
    with pytest.raises(FileExistsError):
        run(protocol(3),sources,dest)
