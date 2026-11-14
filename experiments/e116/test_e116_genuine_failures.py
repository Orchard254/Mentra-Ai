"""Research-only focused E116 regression suite (no paid cloud CI)."""
import json, hashlib
from pathlib import Path
import numpy as np
import pytest
from e116_genuine_error_detector import (torch,SEEDS,ROOT_OUT,split_word,feature_from_prob,
        NaturalErrorGate,DIM,fingerprint,get_dictionary,load_parents,load_memory,
        old_snapshot,assert_equal_snapshots,signature,collect,metrics_at)
from e116_predict import predict

SUMMARY=json.loads((ROOT_OUT/'results'/'summary.json').read_text())


def test_preexisting_parent_lineage_is_unpromoted_surrogate():
    assert 'surrogate' in SUMMARY['scope'].lower()
    assert SUMMARY['strict_freeze'] is True
    assert SUMMARY['parent_checks_passed'] is True
    assert SUMMARY['trainable_params_per_gate']==2177


def test_original_saved_parent_unchanged_and_predictions_unchanged():
    source,_,_,reverse,_,_=models=load_parents(1302)[0]
    _,memory,bank=load_memory(1302)
    mods={'source':models[0],'recognizer':models[1],'pos':models[2],'reverse':models[3],
          'router':models[4],'cloze':models[5],'memory':memory}
    before=signature(mods)
    assert before==SUMMARY['parent_fingerprints']['1302']
    old=old_snapshot(models,load_parents(1302)[3])
    _=collect(1302,['exasperation','expensively'],source,reverse)
    assert before==signature(mods)
    assert_equal_snapshots(old,old_snapshot(models,load_parents(1302)[3]))
    assert all(not p.requires_grad for mdl in mods.values() for p in mdl.parameters())


def test_frozen_head_saved_fingerprints_reloaded():
    for seed in SEEDS:
        p=ROOT_OUT/'results'/f'learned_error_gate_{seed}.pt'
        d=torch.load(p,weights_only=True,map_location='cpu')
        m=NaturalErrorGate();m.load_state_dict(d['state']);m.eval().requires_grad_(False)
        assert sum(x.numel() for x in m.parameters())==2177
        assert d['fingerprint']==fingerprint(m)==SUMMARY['test'][str(seed)]['head_sha']


def test_word_family_splitting_keeps_adjacent_variants_together():
    for a,b in [('abnormality','abnormally'),('abandoning','abandonment'),('adjustment','adjustments')]:
        assert split_word(a)==split_word(b)
    assert SUMMARY['split_counts']['train']['natural_failures']==197
    assert SUMMARY['split_counts']['dev']['natural_failures']==92
    assert SUMMARY['split_counts']['test']['natural_failures']==85
    assert sum(x['n'] for x in SUMMARY['split_counts'].values())==326412


def test_features_use_only_old_output_and_probability_not_gold():
    p=torch.nn.functional.softmax(torch.randn(12,27),dim=-1)
    a=feature_from_prob(p,'impatient')
    b=feature_from_prob(p,'impatient')
    assert len(a)==DIM and np.isfinite(a).all() and np.array_equal(a,b)
    # API deliberately has no gold-target argument.
    with pytest.raises(TypeError):feature_from_prob(p,'impatient','secret-answer')


def test_true_greedy_errors_replayed_not_injected():
    source,_,_,rev,_,_=load_parents(1302)[0]
    r=collect(1302,['exasperation'],source,rev)
    assert len(r)==1 and r[0]['pred']=='eaasperation' and r[0]['error']==1
    assert r[0]['feat'].shape==(DIM,)
    _,excluded=get_dictionary()
    assert 'exasperation' in excluded and 'expensively' in excluded


def test_heldout_true_errors_beaten_simple_low_confidence_rule():
    baseline=SUMMARY['baseline_min_confidence']['test']
    assert baseline['positive']==85 and baseline['TP']==26 and baseline['FP']==131
    for seed in SEEDS:
        test=SUMMARY['test'][str(seed)]['error_detection']
        assert test['positive']==85 and test['count']==65880
        assert test['TP']>=80 and test['FP']<=107 and test['TP']>baseline['TP']
        assert test['FP']<baseline['FP']


def test_stronger_linear_control_disclosed():
    results=json.loads((ROOT_OUT/'results'/'controls.json').read_text())
    lin=results['classical_logistic']['test']
    assert lin['TP']==85 and lin['FP']==81
    assert lin['TP']>max(SUMMARY['test'][str(s)]['error_detection']['TP'] for s in SEEDS)


def test_saved_gate_recovers_both_real_historical_mistakes():
    z=predict('noitarepsaxe',parent_seed=1302,gate_seed=1301)
    assert z['raw_e109_output']=='eaasperation'
    assert z['requests_help'] and z['e112_proposal']=='exasperation'
    assert z['final_output']=='exasperation'
    w=predict('ylevisnepxe',parent_seed=1303,gate_seed=1302)
    assert w['raw_e109_output']=='eepensively' and w['final_output']=='expensively'


def test_familiar_already_correct_stays_correct():
    z=predict('noitarepsaxe',parent_seed=1301,gate_seed=1301)
    assert z['raw_e109_output']==z['final_output']=='exasperation'


def test_repair_cannot_invent_unknown_word_from_114_bank():
    report=json.loads((ROOT_OUT/'results'/'end_to_end.json').read_text())
    for seed in SEEDS:
        s=report[str(seed)]
        assert s['original_errors']==85 and 180<=s['requested_help']<=187
        assert s['repaired']==s['broken']==s['accepted_changes']==0
        assert s['e112_unique_proposals']==0


def test_disclose_distribution_shift_on_nonce_strings():
    for parent in SEEDS:
        m=SUMMARY['fresh_nonce'][str(parent)]['1301']
        assert m['count']==1200
        assert m['false_alarm_rate']>.005
        assert m['positive'] in (25,17,36)