"""Research-only real-weight tests. No Academy qualification claims."""
from __future__ import annotations
import hashlib,sys,pytest,torch
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from e109_reverse_recovery import (E106,load_parent,prepare_dataset,run,ReversalPointer,
    fingerprint,tokenize_words,loss_from_pairs,exam,predict_words,snapshot_old)


def test_parent_is_actual_prior_frozen_model_and_pos():
    for seed in (1301,1302,1303):
        (source,recognizer,pos),expected,files,words=load_parent(seed)
        assert len(words)==110 and all(len(x)==64 for x in [source.encoder(tokenize_words(['pencil']))[0]])
        assert fingerprint(source)==expected['source']
        assert fingerprint(recognizer)==expected['recognizer']
        assert fingerprint(pos)==expected['pos']
        assert len(files)==3 and all(len(value)==64 for value in files.values())
        assert not any(p.requires_grad for m in (source,recognizer,pos) for p in m.parameters())


def test_train_dev_final_word_type_disjoint_and_variable_length():
    for ds in (81109,81110,81111):
        dataset,meta=prepare_dataset(ds)
        a,b,c,d=[set(dataset[k]) for k in ('train','development','heldout_real','heldout_nonce')]
        assert (len(a),len(b),len(c),len(d))==(560,90,135,135)
        assert not (a&b or a&c or a&d or b&c or b&d or c&d)
        assert set(map(len,d))==set(range(4,13))
        assert all(w.isalpha() and w.islower() for w in a|b|c|d)
        # No final target itself in training. Train on reversed variants only.
        assert not {w[::-1] for w in c|d}&a


def test_only_new_head_receives_training_gradients():
    (source,recognizer,pos),original,_,_=load_parent(1301)
    head=ReversalPointer();opt=torch.optim.Adam(head.parameters(),lr=.008)
    x=tokenize_words(['licnep','nedrag','elppa']);y=tokenize_words(['pencil','garden','apple'])
    before=[p.detach().clone() for p in head.parameters()]
    loss=loss_from_pairs(head,source,x,y)
    opt.zero_grad();loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in head.parameters())
    assert all(p.grad is None for m in (source,recognizer,pos) for p in m.parameters())
    opt.step()
    assert any(not torch.equal(a,b) for a,b in zip(before,head.parameters()))
    assert (fingerprint(source),fingerprint(recognizer),fingerprint(pos))==tuple(original.values())


def test_three_saved_experiments_exact_weights_and_retention():
    for seed,ds in ((1301,81109),(1302,81110),(1303,81111)):
        folder=HERE/'results'/f'seed_{seed}'
        if not (folder/'report.json').exists():pytest.skip('Requires saved E109 research checkpoints')
        import json
        report=json.loads((folder/'report.json').read_text())
        (source,recognizer,pos),parents,_,words=load_parent(seed)
        checkpoint=torch.load(folder/'frozen_reverse_head.pt',weights_only=True,map_location='cpu')
        assert checkpoint['parent_state_hashes']==parents
        head=ReversalPointer();head.load_state_dict(checkpoint['state_dict'],strict=True)
        assert fingerprint(head)==checkpoint['learned_head_hash']==report['new_head_sha']
        assert report['older_predictions_exactly_unchanged'] is True
        assert report['older_probe_words']==130
        assert report['evaluation']['heldout_real']['accuracy']>=.99
        assert report['evaluation']['heldout_nonce']['accuracy']>=.95
        assert len(report['evaluation']['heldout_real']['failures'])<=1


def test_saved_head_predictions_are_word_order_recovery_not_word_identity_lookup():
    (source,old,pos),_,_,_=load_parent(1301)
    payload=torch.load(HERE/'results/seed_1301/frozen_reverse_head.pt',weights_only=True)
    head=ReversalPointer();head.load_state_dict(payload['state_dict'],strict=True)
    assert predict_words(head,source,['licnep','nedrag','elppa','etaluclac'])==['pencil','garden','apple','calculate']
    # Learned reversal also works on examples beyond original E106 word list.
    assert predict_words(head,source,['esoh','netsil'])==['hose','listen']


def test_wrong_checkpoint_fails_closed(tmp_path):
    p=E106/'results/seed_1301/frozen_source.pt'
    obj=torch.load(p,weights_only=True)
    obj['state_dict']['encoder.chars.weight'][1,0]+=1
    dst=tmp_path/'parents'/'seed_1301';dst.mkdir(parents=True)
    torch.save(obj,dst/'frozen_source.pt')
    original=E106/'results/seed_1301/frozen_head.pt'
    (dst/'frozen_head.pt').write_bytes(original.read_bytes())
    with pytest.raises(ValueError,match='checksum mismatch'):
        load_parent(1301,parent_root=tmp_path/'parents')


def test_invalid_inputs_and_out_of_scope_length_are_rejected():
    (source,old,pos),_,_,_=load_parent(1301)
    head=ReversalPointer()
    with pytest.raises(ValueError):predict_words(head,source,['with-hyphen'])
    with pytest.raises(ValueError):predict_words(head,source,['averyverylongtoken'])


def test_negative_untrained_control_not_already_solving_task():
    torch.manual_seed(74013)
    fresh=ReversalPointer()
    (source,old,pos),_,_,_=load_parent(1301)
    data,_=prepare_dataset(81109)
    assert exam(fresh,source,data['heldout_real'],show=0)['accuracy']<.10