"""True local checkpoint, source provenance, independent test and freeze invariants."""
import hashlib,sys
from pathlib import Path
import numpy as np
import torch
import pytest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import e125_hidden_copies as E
import e125_predict as P
import e124_trust as T
from e119_relational_transfer import fingerprint

def test_three_real_saved_copy_detectors():
    f=[]
    for seed in E.SEEDS:
        m,ck=E.load(seed);f.append(ck['fingerprint'])
        assert fingerprint(m)==ck['fingerprint']
        assert sum(p.numel() for p in m.parameters())==1233
        assert all(not p.requires_grad for p in m.parameters())
    assert len(set(f))==3

def test_new_models_are_trained_not_random():
    m,ck=E.load(1301)
    torch.manual_seed(1301+125000)
    assert fingerprint(m)!=fingerprint(E.CopyNet())
    assert ck['beststep']>0 and ck['beststep']<=350

def test_gold_provenance_never_enters_pair_features():
    c=E.networks(41521,1)[0]
    x,p=E.pair_features(c.historical,c.verified)
    c.roots[:]=-99;c.parents[:]=-99;c.gold=1-c.gold;c.current=1-c.current
    y,q=E.pair_features(c.historical,c.verified)
    assert np.array_equal(x,y) and p==q

def test_only_prior_verified_truth_is_used():
    c=E.networks(46451,1)[0]
    x,_=E.pair_features(c.historical,c.verified)
    c.verified=1-c.verified
    y,_=E.pair_features(c.historical,c.verified)
    assert not np.array_equal(x,y)

def test_copying_is_not_just_shared_correct_answer():
    cases=E.networks(45834,300)
    x,y=E.as_examples(cases)
    m,ck=E.load(1301)
    p=E.probabilities(m,x)
    assert E.pair_stats(p>=ck['threshold'],y)['f1']>.9
    assert E.pair_stats(x[:,0]>=ck['baselines']['agreement'],y)['f1']<1

def test_pairs_and_transitive_grouping_consistent():
    c=E.networks(46452,1,n=5)[0]
    x,pairs=E.pair_features(c.historical,c.verified)
    assert len(pairs)==10 and x.shape==(10,12)
    groups=E.cluster(5,pairs,[a==0 or (a,b)==(1,2) for a,b in pairs])
    assert groups[0]==groups[1]==groups[2]

def test_new_source_identities_and_networks_not_same_train_cases():
    a=E.networks(1301*211+3,1)[0]
    b=E.networks(1301*239+17,1)[0]
    assert not np.array_equal(a.historical,b.historical)

def test_true_graph_not_needed_for_frozen_e124_inference():
    c=E.networks(32239,1)[0]
    m,ck=E.load(1301);t,tck=T.load(1301)
    f,pairs=E.pair_features(c.historical,c.verified)
    ids=E.cluster(5,pairs,E.probabilities(m,f)>=ck['threshold'])
    x,mask=E.group_features(c,ids)
    c.roots[:]=-77;c.parents[:]=-77;c.gold=1-c.gold
    x2,mask2=E.group_features(c,ids)
    assert np.array_equal(x,x2) and np.array_equal(mask,mask2)
    with torch.no_grad():assert torch.equal(t(torch.tensor(x[None]),torch.tensor(mask[None])),t(torch.tensor(x2[None]),torch.tensor(mask2[None])))

def test_frozen_e124_outputs_and_weight_files_unchanged():
    p=HERE.parent/'mentra_e124'/'results'/'seed_1301_trust.pt'
    before=hashlib.sha256(p.read_bytes()).hexdigest()
    old,ck=T.load(1301);fp=fingerprint(old)
    P.example(1301,13)
    assert fp==fingerprint(old)
    assert before==hashlib.sha256(p.read_bytes()).hexdigest()

def test_heldout_main_group_detection_and_baselines_preserved():
    import json
    d=json.loads((HERE/'results'/'summary.json').read_text())
    assert len(d['seeds'])==3
    assert sum(s['tests']['main']['neural']['exact_groups'] for s in d['seeds'])==2150
    assert sum(s['tests']['main']['residual']['exact_groups'] for s in d['seeds'])==2157
    assert d['seeds'][0]['tests']['stress7']['n_sources']==7

def test_small_history_and_common_shock_are_strict_falsification():
    import json
    d=json.loads((HERE/'results'/'summary.json').read_text())
    main=np.mean([s['tests']['main']['pair']['neural']['f1'] for s in d['seeds']])
    weak=np.mean([s['tests']['weak_copies']['pair']['neural']['f1'] for s in d['seeds']])
    confounded=np.mean([s['tests']['confounded']['pair']['neural']['f1'] for s in d['seeds']])
    assert main>weak and main>confounded

def test_classical_method_can_beat_neural():
    import json
    d=json.loads((HERE/'results'/'summary.json').read_text())
    # Negative control retained, not cherry-picked away
    residual=sum(s['tests']['main']['residual']['exact_groups'] for s in d['seeds'])
    learned=sum(s['tests']['main']['neural']['exact_groups'] for s in d['seeds'])
    assert residual>learned

def test_saved_prediction_without_gold_teacher_in_input():
    x=P.example(1302,21)
    assert len(x['observed_reporters'])==5
    assert len(x['pair_probability'])==10
    assert 0<=x['frozen_E124_p_answer_1']<=1
    assert x['answer_or_abstain'] in ('0','1','ABSTAIN')