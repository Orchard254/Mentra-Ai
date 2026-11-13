"""Focused, independent toy experiment checks for E94 (not official Mentra gates)."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'experiments'))
import torch
import pytest
from emergent_recursive_composition_e94 import (
    ALPHABET,SEP,GAP,learn_alphabet,hash_parameters,encode,pairs,
    SharedNeuralTransducer,fit_transducer,to_labeled,predict,evaluate,
    recursive_chains,run,experiment)


def test_stage1_learns_all_26_labels_and_freezes_them():
    net=learn_alphabet(20261113)
    assert all(not p.requires_grad for p in net.parameters())
    assert net(torch.arange(26)).argmax(-1).tolist()==list(range(26))


def test_raw_pair_encoding_contains_boundary_and_gaps_but_no_result_labels():
    assert encode('A','M')==[0,GAP,SEP,GAP,12,GAP]
    assert encode('MA','MA')==[12,GAP,0,GAP,SEP,GAP,12,GAP,0,GAP]
    # Neither a predicted output length nor a predicted output string is passed.
    assert len(encode('AA','AA'))==10


def test_train_dev_holdout_disjoint():
    tr,dev,te=pairs(20261113)
    assert (len(tr),len(dev),len(te))==(156,80,440)
    assert not (set(tr)&set(dev) or set(tr)&set(te) or set(dev)&set(te))
    assert set(ALPHABET)<=set(''.join(a+b for a,b in tr))


def test_stage2_learned_weights_reused_without_training_at_later_lengths():
    f=learn_alphabet(20261113)
    fh=hash_parameters(f)
    tr,dev,te=pairs(20261113)
    torch.manual_seed(20261113+500)
    network=SharedNeuralTransducer(f)
    losses=fit_transducer(network,to_labeled(tr),20261113,steps=260)
    nh=hash_parameters(network)
    for p in network.parameters():p.requires_grad_(False)
    assert evaluate(network,to_labeled(te))['accuracy']>=.95
    left=predict(network,'M','A')
    assert left=='MA'
    second=predict(network,left,left)
    assert second=='MAMA'
    third=predict(network,second,second)
    assert third=='MAMAMAMA'
    fourth=predict(network,third,third)
    assert fourth=='MAMAMAMAMAMAMAMA'
    assert hash_parameters(network)==nh
    assert hash_parameters(f)==fh


def test_wrong_training_labels_are_not_equivalent_to_join():
    r=run(20261113,steps=260,controls=True)
    assert r['controls']['shuffled_targets']['accuracy']<.05
    assert r['stage2_heldout_pairs']['accuracy']>.95
    # The monotone architecture cannot realize REVERSE on general inputs.
    assert r['controls']['reversed_targets']['accuracy']<.05


def test_failed_seed_is_reported_not_hidden():
    r=run(20261115,steps=260,controls=False)
    assert r['frozen_stage2_unchanged']
    assert r['stage2_heldout_pairs']['accuracy']<.95
    assert r['length_tests']['16+16']['accuracy']<.95
    assert r['model_output_reused_as_input']['accuracy_by_length']['16']<.95


def test_five_seed_protocol_does_not_require_all_seeds_to_succeed():
    report=experiment([20261113,20261114,20261115,20261116,20261117],260,controls=False)
    assert all(x['frozen_foundation_unchanged'] and x['frozen_stage2_unchanged'] for x in report['results'])
    assert sum(r['stage2_heldout_pairs']['accuracy']>=.95 for r in report['results'])==4
    assert sum(r['length_tests']['16+16']['accuracy']>=.95 for r in report['results'])==4
    assert report['protocol']['operation_name_labels'] is False
    assert report['protocol']['output_length_supplied_to_model'] is False
    assert report['protocol']['new_trainable_modules_during_recursion']==0


def test_out_of_hypothesis_class_is_not_credited_as_discovered():
    report=experiment([20261113],steps=260,controls=False)
    assert report['protocol']['nonjoin_operations_in_hypothesis_class']=='no'
    assert report['protocol']['true_emergent_unrestricted_operation_discovery']=='no'
