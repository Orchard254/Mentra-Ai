"""Pure V0.20 protocol, fixed-pool and no-final guards."""
import copy
import json

import pytest
from mentra.learning_rate_v020 import (
    RATES, SEEDS, STEPS, CHECKS, SOURCE,
    describe_schedule, protocol, verify, run, training_families
)
from mentra.format_transfer_v019 import _new_batch_specs, _render_new_batch, PAIRS, TRAIN_FORMS
from mentra.order_curriculum import NEW_SKILLS


def test_identical_semantic_minibatch_schedule():
    assert set(RATES)=={'original','reduced'}
    assert RATES['original']>RATES['reduced']>0
    assert len(SEEDS)==2
    for seed in SEEDS:
        manifest=describe_schedule(seed)
        assert manifest['steps']==STEPS==80
        assert manifest['new_steps']==48 and manifest['old_steps']==32
        assert manifest==describe_schedule(seed)
        samples=_new_batch_specs(seed)[:STEPS]
        assert len(samples)==80
        # Changing the optimizer learning rate does not change these examples.
        for idx in (0,20,27,40,60):
            assert samples[idx] is not None
            new_rows=_render_new_batch(samples[idx],'varied')
            assert len(new_rows)==16
            assert all(row.skill in NEW_SKILLS for row in new_rows)


def test_all_four_oracle_and_context_for_train_only():
    cases=training_families()
    assert len(cases)==len(TRAIN_FORMS)==4
    for roles in cases.values():
        assert set(roles)==set(NEW_SKILLS)
        for skill in NEW_SKILLS:
            assert len(roles[skill])==len(PAIRS)*2
            assert all(len((r.prompt+r.answer+'\n').encode())<=65 for r in roles[skill])


def test_protocol_immutable_and_has_no_final_access():
    p=protocol()
    verify(p)
    assert p==json.loads(json.dumps(p))
    assert p['no_checkpoint_write'] and p['no_promotion']
    assert 'V0.19 sealed final remains unread' in p['data_access']
    assert p['checks']==list(CHECKS)
    bad=copy.deepcopy(p)
    bad['learning_rates']['reduced']=.01
    with pytest.raises(ValueError):verify(bad)


def test_existing_report_never_overwritten(tmp_path):
    dest=tmp_path/'existing.json'
    dest.write_text('preserve')
    with pytest.raises(FileExistsError):run(protocol(),dest)
    assert dest.read_text()=='preserve'
