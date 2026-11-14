"""E113 focused research checks. No official Academy milestone is claimed."""
from pathlib import Path
import random
import torch
import pytest
from e113_predict import route_and_repair
from e113_confirmation import corrected_with_uncertainty
from e113_cross_skill_repair import make_fresh_words
from e112_missing_letters import load_parents, fingerprint, old_snapshot, assert_equal_snapshots, make_data as make_e112_data
from e112_memory import load_memory


def test_two_actual_historical_reversal_failures_recovered():
    for seed,reversed_word,before,after in [
        (1302,'noitarepsaxe','eaasperation','exasperation'),
        (1303,'ylevisnepxe','eepensively','expensively')]:
        result=route_and_repair('REVERSE',reversed_word,seed)
        assert result['old_output']==before
        assert result['output']==after
        assert result['frozen_memory_repair_used']


def test_copy_route_preserved_and_reversal_operational():
    assert route_and_repair('COPY','noitarepsaxe',1302)['output']=='noitarepsaxe'
    assert route_and_repair('COPY','licnep',1302)['output']=='licnep'
    assert route_and_repair('REVERSE','licnep',1302)['output']=='pencil'


def test_repair_abstains_on_known_wrong_corrections():
    # Stage-A had falsely changed SEAMON -> SEASON and LAUGHTER -> DAUGHTER.
    # E109 was right; uncertainty-aware E113 must keep those words unchanged.
    for seed in (1301,1302,1303):
        assert route_and_repair('REVERSE','rethgual',seed)['output']=='laughter'
    assert route_and_repair('REVERSE','nomaes',1302)['output']=='seamon'


def test_stage_one_memory_ids_are_necessary_for_two_repairs():
    for seed,gold in [(1302,'exasperation'),(1303,'expensively')]:
        parents,_,_,_=load_parents(seed)
        src,mem,bank=load_memory(seed)
        shuffled=list(bank);random.Random(113177+seed).shuffle(shuffled)
        old,new,changes,_=corrected_with_uncertainty([gold],parents[0],parents[3],mem,bank,ablation_bank=shuffled)
        assert old[0]!=gold
        assert new==old and not changes


def test_parent_weights_predictions_and_new_memory_unchanged():
    torch.set_num_threads(1)
    parents,hashes,_,known=load_parents(1302)
    _,memory,_=load_memory(1302)
    assert all(not x.requires_grad for m in (*parents,memory) for x in m.parameters())
    baseline={str(i):fingerprint(m) for i,m in enumerate((*parents,memory))}
    old=old_snapshot(parents,known)
    route_and_repair('REVERSE','noitarepsaxe',1302)
    route_and_repair('COPY','noitarepsaxe',1302)
    assert_equal_snapshots(old,old_snapshot(parents,known))
    assert baseline=={str(i):fingerprint(m) for i,m in enumerate((*parents,memory))}
    assert all(hashes[k]==fingerprint(m) for k,m in zip(('source','recognizer','pos','reverse','router','cloze'),parents))


def test_fresh_confirmation_was_saved_with_different_data_fingerprints():
    import json
    dev=json.loads((Path(__file__).parent/'report.json').read_text())
    c=json.loads((Path(__file__).parent/'confirmation.json').read_text())
    assert dev['fresh_words_count']==270
    assert c['fresh_word_types']==270
    assert dev['fresh_test_ids_sha256']!=c['fresh_sha256']
    assert c['summary']['total']==810


def test_report_contains_negative_result_and_no_overclaim():
    import json
    r=json.loads((Path(__file__).parent/'report.json').read_text())
    assert r['summary']['prior_heldout_real']['uncertainty_gate']['neural_fixed']==2
    assert r['summary']['prior_heldout_real']['uncertainty_gate']['neural_broke']==0
    assert r['summary']['fresh_lexical_types']['neural_broke']==3  # ungated failure recorded
    assert r['summary']['fresh_lexical_types']['uncertainty_gate']['neural_broke']==0
    c=json.loads((Path(__file__).parent/'confirmation.json').read_text())
    assert c['summary']['old']==c['summary']['combined']==809
    assert c['summary']['false_corrections']==0
    assert c['fresh_word_types']==270


def test_invalid_or_unsupported_user_inputs_fail_closed():
    with pytest.raises(ValueError): route_and_repair('SING','pencil')
    with pytest.raises(ValueError): route_and_repair('REVERSE','?')
    with pytest.raises(ValueError): route_and_repair('REVERSE','EXASPERATION')