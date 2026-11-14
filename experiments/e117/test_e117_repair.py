"""CPU-only focused regression + no-leakage/parent immutability tests."""
import json,hashlib
from pathlib import Path
import numpy as np
import pytest
import torch
from e117_open_vocabulary_repair import (
    OUT,ROOT,SEEDS,build_split,make_training_words,train_one,load_new,
    verify_repair,ReversalPointer,load_parents,load_memory,
    fingerprint,signature,old_snapshot,assert_equal_snapshots)
from e117_predict import predict

S=json.loads((OUT/'summary.json').read_text())

def test_research_lineage_disclosure_and_exact_numbers():
    assert 'NOT authentic E105' in S['lineage']
    assert S['train_dev_test_sizes']=={'train':64580,'dev':22264,'test':21960}
    assert S['end_to_end']['1301']['natural_errors']==85
    assert [S['end_to_end'][str(k)]['real_errors_repaired'] for k in SEEDS]==[81,81,80]
    assert [S['end_to_end'][str(k)]['correct_outputs_damaged'] for k in SEEDS]==[0,0,0]


def test_source_verifier_accept_rejects_exactly():
    assert verify_repair('noitarepsaxe','eaasperation','exasperation')==('exasperation',True)
    assert verify_repair('noitarepsaxe','eaasperation','eaasperation')==('eaasperation',False)
    with pytest.raises(ValueError):verify_repair('hi','hi','ih')
    with pytest.raises(ValueError):verify_repair('a_bcd','abcd','dcba')


def test_parent_lineage_still_frozen_and_predict_stable():
    for seed in SEEDS:
        parents,_,_,known=load_parents(seed)
        src2,memory,bank=load_memory(seed)
        old=dict(zip(('source','recognizer','pos','reverse','router','cloze'),parents))|{'memory':memory}
        before=signature(old)
        oldoutput=old_snapshot(parents,known)
        assert all(not p.requires_grad for v in old.values() for p in v.parameters())
        a=load_new(seed)
        assert all(not p.requires_grad for p in a.parameters())
        assert sum(p.numel() for p in a.parameters())==2736
        assert before==signature(old)
        assert_equal_snapshots(oldoutput,old_snapshot(parents,known))
        assert fingerprint(src2)==fingerprint(parents[0])


def test_word_type_and_prefix_split_disjoint():
    words,split,states=build_split()
    train={words[i] for i in split['train']};dev={words[i] for i in split['dev']};test={words[i] for i in split['test']}
    assert not(train&dev or dev&test or train&test)
    assert not({w[:4] for w in train}&{w[:4] for w in test})
    assert len(words)==108804
    assert sum(int(states[str(seed)]['labels'][i]) for seed in SEEDS for i in split['test'])==85


def test_hard_error_training_ablation_same_size_and_untouched_exam():
    words,split,states=build_split()
    tr,dv,m=make_training_words(words,split,states,1301)
    assert m['genuine_error_train_types']==176
    assert m['train_all_types']==1186
    assert len(dv)==267
    assert not(set(tr)&{words[i] for i in split['test']})
    b=json.loads((OUT/'ablation_results.json').read_text())
    assert [b['ablations'][str(s)]['native_error_correct'] for s in SEEDS]==[17,17,38]
    assert [S['runs'][str(s)]['native_heldout_error_candidates']['correct'] for s in SEEDS]==[30,17,38]


def test_nonce_comparison_and_perfect_algorithm_control():
    n=json.loads((OUT/'nonce_ablation.json').read_text())
    assert sum(n[str(s)]['failure_focused'] for s in SEEDS)==2696
    assert sum(n[str(s)]['no_hard_error_ablation'] for s in SEEDS)==2672
    assert sum(n[str(s)]['old'] for s in SEEDS)==2652
    assert sum(n[str(s)]['baseline_direct_reverse'] for s in SEEDS)==2700


def test_saved_generator_checkpoint_matches_weights_and_parent():
    for seed in SEEDS:
        p=torch.load(OUT/f'candidate_{seed}.pt',weights_only=True,map_location='cpu')
        assert p['scope'].startswith('E117 experimental E106 surrogate')
        assert p['trainable_params']==2736
        m=load_new(seed)
        assert fingerprint(m)==p['state_sha']==S['runs'][str(seed)]['new_head_sha']


def test_genuine_historical_repairs_are_model_generated():
    a=predict('noitarepsaxe',parent_seed=1302,gate_seed=1301)
    b=predict('ylevisnepxe',parent_seed=1303,gate_seed=1301)
    assert a['E109_output']=='eaasperation' and a['output']=='exasperation'
    assert b['E109_output']=='eepensively' and b['output']=='expensively'
    assert a['source_verified'] and b['source_verified']
    assert predict('noitarepsaxe',operation='COPY')['output']=='noitarepsaxe'


def test_no_gold_labels_in_predict_api():
    import inspect
    params=list(inspect.signature(predict).parameters)
    assert params==['input_word','operation','parent_seed','gate_seed']


def test_e116_saved_gates_not_modified():
    for seed in SEEDS:
        p=torch.load(ROOT/'mentra_e116'/'results'/f'learned_error_gate_{seed}.pt',weights_only=True)
        assert p['scope']=='E116 genuine errors E106 surrogate; not Academy'
        assert p['threshold']>0 and p['fingerprint']


def test_training_step_changes_new_weights_only(tmp_path):
    # Small true optimizer smoke test; distinct output file, never replace a saved model.
    words,split,states=build_split()
    tr,dv,_=make_training_words(words,split,states,1301)
    out=OUT/'smoke_test_never_promote.pt'
    try:
        m,record,h=train_one(1301,tr[:180],dv[:27],steps=3,save_name=out.name)
        assert out.exists()
        assert record['checkpoint_step']<=3
        assert fingerprint(m)==torch.load(out,weights_only=True)['state_sha']
    finally:
        out.unlink(missing_ok=True)


def test_full_unassisted_candidate_heldout_and_new_errors():
    v=json.loads((OUT/'raw_heldout_full.json').read_text())
    assert [v[str(k)]['old_correct'] for k in SEEDS]==[21930,21943,21922]
    assert [v[str(k)]['failure_focused_correct'] for k in SEEDS]==[21959,21958,21957]
    assert [v[str(k)]['no_genuine_errors_control_correct'] for k in SEEDS]==[21689,21960,21960]
    assert sum(v[str(k)]['failure_focused_correct'] for k in SEEDS)==65874
    assert sum(len(v[str(k)]['failure_focused_errors']) for k in SEEDS)==6