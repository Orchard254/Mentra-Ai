"""Focused local tests; original parent models/checkpoints remain read only."""
import json,torch,sys,copy
from pathlib import Path
import pytest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from e114_help_router import (
 SEEDS,load_parents,load_memory,choose_word_splits,generated_decodes,add_memory_proposals,
 train_gate,LearnedHelpRouter,scores,apply_policy,evaluate,tune_thresholds,fingerprint,
 old_snapshot,assert_equal_snapshots,base_features,candidate_features,RAW_FEATURES,CAND_FEATURES)
from e114_predict import answer

def test_frozen_sources_and_identical_lineage():
    torch.set_num_threads(1)
    for seed in SEEDS:
        parents,hashes,_,known=load_parents(seed)
        source,memory,bank=load_memory(seed)
        assert fingerprint(source)==fingerprint(parents[0])
        assert all(not p.requires_grad for m in (*parents,memory) for p in m.parameters())
        assert len(bank)==114
        assert len(set(bank))==len(bank)
        assert sum(p.numel() for m in (*parents,memory) for p in m.parameters())==149039

def test_dataset_split_and_independent_confirmation_oov():
    _,_,bank=load_memory(1301)
    d=choose_word_splits(bank)
    for field in ('known','oov'):
        assert set(d['train'][field]).isdisjoint(d['dev'][field])
        assert set(d['train'][field]).isdisjoint(d['test'][field])
        assert set(d['dev'][field]).isdisjoint(d['test'][field])
    assert set(d['confirmation']['oov']).isdisjoint(d['test']['oov'])
    assert set(d['confirmation']['oov']).isdisjoint(d['train']['oov'])
    assert set(d['confirmation']['oov']).isdisjoint(d['dev']['oov'])
    assert d['confirmation']['known']==d['test']['known'] # NOT novel identities for this part
    assert len(d['confirmation']['oov'])==322

def test_frozen_reverse_generates_induced_from_logits():
    torch.set_num_threads(1)
    parents,*_=load_parents(1301)
    sample=generated_decodes(['blanket','capture'],parents[0],parents[3],seed=125,bank={'blanket','capture'})
    assert len(sample)==12
    assert sum(s['kind']=='greedy' for s in sample)==2
    for row in sample:
        assert len(row['input'])==len(row['observed'])==len(row['gold'])
        assert not row['kind'].startswith('induced') or row['perturb_pos'] is not None
        assert len(row['token_probs'])==len(row['observed'])

def test_memory_proposal_does_not_use_target():
    torch.set_num_threads(1)
    parents,*_=load_parents(1301);src=parents[0]
    _,mem,bank=load_memory(1301)
    fake={'gold':'blanket','input':'t e k n a l b','observed':'blankep',
        'kind':'induced_one_token','chosen_probs':[.5]*7,'best_probs':[.8]*7,
        'token_probs':[[0.0]+[1.0/26]*26 for _ in range(7)]}
    x=add_memory_proposals([copy.deepcopy(fake)],src,mem,bank)[0]
    wrong=copy.deepcopy(fake);wrong['gold']='bananas'
    y=add_memory_proposals([wrong],src,mem,bank)[0]
    assert x['candidate']==y['candidate']=='blanket'
    assert x['help_correct']==1 and y['help_correct']==0

def test_new_gate_updates_without_parent_changes():
    torch.set_num_threads(1)
    parents,_,_,known=load_parents(1301)
    src=parents[0];_,memory,bank=load_memory(1301)
    snap=old_snapshot(parents,known)
    hashes=[fingerprint(m) for m in (*parents,memory)]
    d=choose_word_splits(bank)
    words=d['train']['known'][:8]+d['train']['oov'][:8]
    rows=generated_decodes(words,src,parents[3],1677,bank=set(bank))
    add_memory_proposals(rows,src,memory,bank)
    untrained=LearnedHelpRouter();net,info=train_gate(rows,1301,12)
    assert info['trained_parameters']==1250 and 0<info['useful_repairs']<len(rows)
    assert fingerprint(untrained)!=fingerprint(net)
    assert [fingerprint(m) for m in (*parents,memory)]==hashes
    assert_equal_snapshots(snap,old_snapshot(parents,known))

def test_gate_evaluation_and_anti_hallucination():
    report=[json.loads((HERE/'results'/f'seed_{s}'/'report.json').read_text()) for s in SEEDS]
    assert all(x['fingerprints_unchanged'] and x['previous_outputs_unchanged'] for x in report)
    assert sum(x['results']['test_known']['model']['correct'] for x in report)==382
    assert sum(x['results']['test_known']['baselines']['e113_fixed_gate']['correct'] for x in report)==457
    assert sum(x['results']['test_oov']['model']['changed'] for x in report)==0
    assert sum(x['results']['confirmation_oov']['model']['broken'] for x in report)==0
    assert sum(x['results']['confirmation_oov']['baselines']['e113_fixed_gate']['broken'] for x in report)==5
    assert sum(x['results']['historical_greedy']['model']['repaired'] for x in report)==0
    assert sum(x['results']['historical_greedy']['baselines']['e113_fixed_gate']['repaired'] for x in report)==2

def test_saved_gate_reload_inference_no_target():
    torch.set_num_threads(1)
    out=answer('licnep',1301)
    assert out['frozen_E109_output']=='pencil'
    assert out['final_output']=='pencil'
    assert 'gold' not in out and 'target' not in out
    bad=answer('noitarepsaxe',1302)
    assert bad['final_output']=='eaasperation' # honest known limitation!
    assert bad['frozen_E112_suggestion']=='exasperation'
    assert not bad['gate_accepts_suggestion']
    with pytest.raises(ValueError):answer('hello world',1301)

def test_gate_checkpoint_fingerprint():
    for seed in SEEDS:
        obj=torch.load(HERE/'results'/f'seed_{seed}'/'learned_help_gate.pt',weights_only=True)
        net=LearnedHelpRouter();net.load_state_dict(obj['gate_state'],strict=True)
        assert fingerprint(net)==obj['fingerprint']
        for a in ('help_threshold','accept_threshold'):assert 0<obj[a]<=1