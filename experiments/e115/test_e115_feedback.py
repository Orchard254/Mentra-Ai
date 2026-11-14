"""Focused research integrity tests; no paid workflow dependency."""
from pathlib import Path
import json,sys,copy
import pytest
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from e115_feedback_gate import (FeedbackGate,feedback_train,load_parents,load_memory,
 choose_word_splits,generated_decodes,add_memory_proposals,fingerprint,old_snapshot,
 assert_equal_snapshots,baselines,SEEDS,apply_policy,evaluate)
from e115_direct_feedback import DirectFeedback,train_direct,direct_scores,direct_apply
from e115_new_confirmation import new_words

def test_checkpoint_lineage_frozen():
    torch.set_num_threads(1)
    for seed in SEEDS:
        parents,hashes,_,known=load_parents(seed)
        src,mem,bank=load_memory(seed)
        assert fingerprint(src)==fingerprint(parents[0])
        assert len(bank)==114
        assert all(not p.requires_grad for m in (*parents,mem) for p in m.parameters())
        assert sum(p.numel() for m in (*parents,mem) for p in m.parameters())==149039

def test_word_disjoint_feedback_splits():
    _,_,bank=load_memory(1301)
    split=choose_word_splits(bank)
    for f in ('known','oov'):
        assert set(split['train'][f]).isdisjoint(split['dev'][f])
        assert set(split['train'][f]).isdisjoint(split['test'][f])
        assert set(split['dev'][f]).isdisjoint(split['test'][f])
    # Previous E114 confirmation repeats known identities: do not claim blind.
    assert split['confirmation']['known']==split['test']['known']
    assert set(split['confirmation']['oov']).isdisjoint(
        set(split['train']['oov']+split['dev']['oov']+split['test']['oov']))

def test_new_confirmation_words_absent_from_gate_training():
    import json
    _,_,bank=load_memory(1301)
    split=choose_word_splits(bank)
    from_file=json.loads((HERE/'new_confirmation_words.json').read_text())
    old=set().union(*[set(v[f]) for v in split.values() for f in v])
    for v in from_file.values():
        assert set(v).isdisjoint(old)
        assert set(v).isdisjoint(bank)
    assert len(from_file['new_real'])==270 and len(from_file['new_one_edit_near_bank'])==80

def test_proposal_and_labels_not_used_by_inference():
    torch.set_num_threads(1)
    parents,*_=load_parents(1301)
    src=parents[0]
    _,mem,bank=load_memory(1301)
    row=generated_decodes(['blanket'],src,parents[3],seed=234,aug_known=2,bank=set(bank))
    a=add_memory_proposals(copy.deepcopy(row),src,mem,bank)
    b=copy.deepcopy(row)
    for r in b:r['gold']='pillow'  # deliberately fake evaluation target
    b=add_memory_proposals(b,src,mem,bank)
    assert [r['candidate'] for r in a]==[r['candidate'] for r in b]
    assert [r['accept_features'] for r in a]==[r['accept_features'] for r in b]
    assert sum(r['help_correct'] for r in a)!=sum(r['help_correct'] for r in b)

def test_training_updates_only_new_neural_heads():
    torch.set_num_threads(1)
    parents,_,_,known=load_parents(1301)
    src=parents[0]
    _,mem,bank=load_memory(1301)
    before=[fingerprint(m) for m in (*parents,mem)]
    snapshot=old_snapshot(parents,known)
    d=choose_word_splits(bank)
    words=d['train']['known'][:12]+d['train']['oov']
    rows=generated_decodes(words,src,parents[3],seed=115555,bank=set(bank))
    add_memory_proposals(rows,src,mem,bank)
    tw,meta=feedback_train(rows,1301,epochs=15)
    dt,md=train_direct(rows,1301,epochs=15)
    assert sum(p.numel() for p in tw.parameters())==1922
    assert sum(p.numel() for p in dt.parameters())==401
    assert fingerprint(tw)!=fingerprint(FeedbackGate())
    assert fingerprint(dt)!=fingerprint(DirectFeedback())
    assert meta['harmful']>0 and meta['helpful']>0
    assert md['harmful']>0 and md['helpful']>0
    assert before==[fingerprint(m) for m in (*parents,mem)]
    assert_equal_snapshots(snapshot,old_snapshot(parents,known))

def test_feedback_gates_reloaded_from_real_checkpoints():
    for seed in SEEDS:
        f=torch.load(HERE/'results'/f'seed_{seed}'/'feedback_gate.pt',weights_only=True)
        net=FeedbackGate();net.load_state_dict(f['state'],strict=True)
        assert fingerprint(net)==f['fingerprint']
        d=torch.load(HERE/'results_direct'/f'seed_{seed}'/'direct_feedback.pt',weights_only=True)
        model=DirectFeedback();model.load_state_dict(d['state'],strict=True)
        assert fingerprint(model)==d['fingerprint']
        assert f['frozen_fingerprints']==d['parent_fingerprints']

def test_exact_saved_metric_aggregation():
    summary=json.loads((HERE/'summary.json').read_text())
    m=summary['metrics']
    assert m['test_known']['E115_direct']['correct']==446
    assert m['test_known']['E114_learned']['correct']==382
    assert m['test_known']['E113_fixed']['correct']==457
    assert m['historical_greedy']['E115_direct']['repaired']==0
    assert m['historical_greedy']['E113_fixed']['repaired']==2
    assert m['confirmation_oov']['E113_fixed']['broken']==5
    assert m['confirmation_oov']['E115_direct']['broken']==0

def test_fresh_confirmation_neither_gate_hurts_correct_answers():
    s=json.loads((HERE/'summary.json').read_text())
    for name in ('new_real','new_one_edit_near_bank'):
        x=s['new_confirmation_metrics'][name]
        assert x['E115_direct']['broken']==0
        assert x['E115_two_stage']['broken']==0
        assert x['E115_direct']['changed']==0
        assert x['E115_two_stage']['changed']==0

def test_no_hidden_accepted_academy_promotion():
    x=json.loads((HERE/'summary.json').read_text())
    assert 'surrogate' in x['parents'].lower()
    assert x['old_parameters_per_seed']==149039
    assert x['direct_parameters']==401