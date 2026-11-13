"""Focused E93 regression tests: no official Mentra curriculum modifications."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'experiments'))
import torch
from emergent_composition_e93 import (ABC,PAD,make_case,make_pairs,make_quads,
                                      learn_symbols,digest,run,run_reverse_control,
                                      run_budget_probe,Pointer,exact_accuracy)


def test_foundational_symbols_trained_and_frozen():
    network=learn_symbols(20261113)
    assert all(not p.requires_grad for p in network.parameters())
    letters=torch.arange(len(ABC))
    assert (network(letters).argmax(-1)==letters).all()


def test_labeled_io_task_and_order_control():
    x,ll,rr,y=make_case('A','M')
    assert x==[0,PAD,12,PAD]
    assert (ll,rr)==(1,1)
    assert y[:2]==[0,12]
    _,_,_,flipped=make_case('A','M','MA')
    assert flipped[:2]==[12,0]
    assert make_case('MA','MA')[3]==[12,0,12,0]


def test_train_development_test_disjoint_and_quads_held_out():
    train,dev,test=make_pairs(20261113)
    assert (len(train),len(dev),len(test))==(460,100,116)
    assert not (set(train)&set(dev) or set(train)&set(test) or set(dev)&set(test))
    qtrain,qtest,probes=make_quads(20261113,test)
    assert (len(qtrain),len(qtest))==(72,200)
    assert not set(qtrain)&set(qtest)
    assert ('MA','MA') in probes and ('MA','MA') not in qtrain


def test_discover_join_from_outputs_and_keep_old_weights_frozen():
    summary=run(20261113)
    assert summary['stage1_letters_accuracy']==1
    assert summary['stage1_unchanged']
    assert summary['stage2_weights_unchanged_at_stage3']
    assert summary['stage2_heldout_pair_exact']>=.95
    assert summary['stage3_test_n']==200
    assert summary['stage3_adapter_frozen_after_validation']
    assert summary['new_trainable_parameters_stage2']>0
    assert summary['new_trainable_parameters_stage3_adapter']<summary['new_trainable_parameters_stage3_scratch']
    assert summary['sample_predictions']['frozen_join_plus_adapter']['MA+MA']=='MAMA'


def test_architecture_not_hardcoded_to_left_then_right():
    report=run_reverse_control(20261113)
    assert report['heldout_reverse_pair_exact']>=.95
    assert report['rule_label_provided'] is False


def test_earlier_knowledge_reuse_compared_to_from_scratch_with_same_labels():
    report=run_budget_probe(20261113, sizes=(4,8,16),steps=120)
    assert report['old_weights_unchanged']
    assert [row['examples'] for row in report['sample_efficiency']]==[4,8,16]
    for row in report['sample_efficiency']:
        assert 0<=row['transfer_heldout_exact']<=1
        assert 0<=row['scratch_heldout_exact']<=1
        assert row['transfer_trainable_parameters']<row['scratch_trainable_parameters']
