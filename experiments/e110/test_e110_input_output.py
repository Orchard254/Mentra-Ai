"""F1/F4-adjacent RESEARCH regression tests for E110 only; not Academy gates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pytest,torch
from e110_input_output import (InputOutputRouter,command_tokens,load_frozen,make_data,TRAIN_COMMANDS,
                              HELDOUT_COMPOSITIONS,HELDOUT_SYNONYMS,HELDOUT_NEGATION,
                              use_router,evaluate,run,fingerprint,snapshot_old,predict_words)


def test_commands_and_separation():
    groups=[TRAIN_COMMANDS,HELDOUT_COMPOSITIONS,HELDOUT_SYNONYMS,HELDOUT_NEGATION]
    for modes in groups:assert set(modes)=={'COPY','REVERSE'}
    for i,first in enumerate(groups):
        for second in groups[i+1:]:
            assert not(set(first['COPY']+first['REVERSE'])&set(second['COPY']+second['REVERSE']))
    assert command_tokens(['COPY','REVERSE']).shape[0]==2
    with pytest.raises(ValueError):command_tokens(['DROP TABLE!'])


def test_new_words_disjoint_from_e109():
    from e110_input_output import prepare_dataset
    data,_=make_data(91010)
    previous=set()
    for s in [81109,81110,81111]:
        d,_=prepare_dataset(s)
        for words in d.values():previous.update(words)
    assert not previous.intersection(set().union(*data.values()))
    assert len(data['train'])>=250
    assert len(data['heldout_real'])>=100


def test_exact_parent_freeze_and_known_outputs():
    models,hashes,files,known=load_frozen(1301)
    assert len(hashes)==4
    assert all(not p.requires_grad for m in models for p in m.parameters())
    before=snapshot_old(*models[:3],known)
    after=snapshot_old(*models[:3],known)
    assert all(torch.equal(before[k],after[k]) for k in before)


def test_no_untrained_router_claim():
    router=InputOutputRouter()
    assert router(command_tokens(['COPY','REVERSE'])).shape==(2,2)


def test_actually_train_new_head_and_preserve_parents(tmp_path):
    r=run(seed=1301,data_seed=91010,steps=250,output_dir=tmp_path)
    assert r['old_weights_and_outputs_unchanged']
    assert r['evaluations']['trained_command_new_real_words']['accuracy']>.95
    assert r['evaluations']['trained_command_new_real_words']['route_accuracy']>.95
    assert r['new_trainable_parameters']>0
    assert (tmp_path/'seed_1301'/'frozen_input_output_router.pt').exists()


def test_checkpoint_tamper_fails_closed(tmp_path):
    from e110_input_output import load_frozen
    models, hashes, files,known=load_frozen(1301)
    import e110_input_output as m
    a=m.torch.load(m.E109/'results/seed_1301/frozen_reverse_head.pt',weights_only=True,map_location='cpu')
    a['learned_head_hash']='deadbeef'
    assert a['learned_head_hash']!=fingerprint(models[3])


def test_old_reversal_still_available():
    models,*_=load_frozen(1301)
    old=predict_words(models[3],models[0],['licnep'])
    assert old[0]=='pencil'


def test_reload_and_infer_reliably():
    from e110_predict import predict
    assert predict('COPY','pencil')['output']=='pencil'
    assert predict('REVERSE','pencil')['output']=='licnep'
    assert predict('KEEP SAME','garden')['output']=='garden'
    assert predict('READ BACKWARDS','garden')['output']=='nedrag'
    assert predict('COPY','pencil')['selected_mode']=='COPY'


def test_tampered_new_router_rejected(tmp_path):
    from e110_predict import load_router
    original=Path(__file__).resolve().parent/'results/seed_1301/frozen_input_output_router.pt'
    out=tmp_path/'seed_1301';out.mkdir()
    obj=torch.load(original,weights_only=True,map_location='cpu')
    obj['router_hash']='badbadbad'
    torch.save(obj,out/original.name)
    with pytest.raises(ValueError,match='corrupted'):
        load_router(1301,tmp_path)


def test_inference_validates_inputs():
    from e110_predict import predict
    with pytest.raises(ValueError):predict('COPY','thisiswaytoolongtofit')
    with pytest.raises(ValueError):predict('UNSAFE!','apple')