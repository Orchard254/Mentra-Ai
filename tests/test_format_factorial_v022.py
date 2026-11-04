"""V0.22 post-hoc formatting-factorial integrity checks."""
import copy
import json

import pytest

from mentra.format_factorial_v022 import (
    SEEDS, LR, STEPS, FEATURES, variants, features_for, diagnostic_cases,
    validate_design, differences, protocol, verify, run,
)
from mentra.order_curriculum import NEW_SKILLS


def test_all_eight_canonical_factorial_cases():
    f=variants()
    assert len(f)==len(set(f.values()))==8
    assert f['L0_S0_J0']=='{a1}:{b1} > {a2}:{b2}.'
    assert f['L1_S1_J1']=='A:{a1}/{b1}; B:{a2}/{b2}.'
    assert all(set(features_for(k))==set(FEATURES) for k in f)
    assert sum(features_for(k)['labels'] for k in f)==4


def test_train_only_four_roles_oracle_and_context():
    f=validate_design()
    assert set(f)==set(variants())|{f'train_{i}' for i in range(4)}
    assert len(SEEDS)==2 and LR==0.0001 and STEPS==120
    for family in f.values():
        assert set(family)==set(NEW_SKILLS)
        assert all(len(rows)==4 for rows in family.values())
        for i in range(4):
            rows=[family[r][i] for r in NEW_SKILLS]
            assert len({row.sentence for row in rows})==1
            assert len({row.answer for row in rows})==4
            assert all(len((row.prompt+row.answer+'\n').encode())<=65 for row in rows)


def test_matched_contrasts_are_exact_paired_changes():
    fake={key:{'complete':{'correct':sum(features_for(key).values())}} for key in variants()}
    d=differences(fake)
    assert set(d)==set(FEATURES)
    assert all(x['mean_count_delta_of_four']==1 for x in d.values())
    assert all(len(x['matched_deltas'])==4 for x in d.values())


def test_frozen_protocol_detects_edits():
    p=protocol();verify(p)
    assert json.loads(json.dumps(p))==p
    assert p['no_validation_or_final_scored'] and p['no_model_weights_saved']
    changed=copy.deepcopy(p);changed['training']['lr']=0.003
    with pytest.raises(ValueError):verify(changed)


def test_refuse_overwrite_before_loading_checkpoint(tmp_path):
    path=tmp_path/'prior.json';path.write_text('untouched')
    with pytest.raises(FileExistsError):run(protocol(),path)
    assert path.read_text()=='untouched'


def test_scorer_extracts_actual_order_evaluation_structure(monkeypatch):
    import mentra.format_factorial_v022 as v22
    fam = {'complete_sentences': {'correct': 2, 'total': 4, 'accuracy': 0.5}}
    fam.update({role: {'correct': 2, 'total': 4, 'accuracy': 0.5} for role in NEW_SKILLS})
    monkeypatch.setattr(v22, 'score_families', lambda model, cases, tok: {'families': {'x': fam}})
    result = v22._scores(None, {'x': {}}, None)
    assert result['x']['complete']['correct'] == 2
    assert set(result['x']['roles']) == set(NEW_SKILLS)
