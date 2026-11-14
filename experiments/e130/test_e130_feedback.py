"""Focused fail-closed regression checks for exploratory E130."""
import numpy as np
import torch
import e130_feedback as e

def test_world_repeatable_and_shapes():
    w1=e.world(np.random.default_rng(120),'twohop')
    w2=e.world(np.random.default_rng(120),'twohop')
    for a,b in zip(w1,w2):assert np.array_equal(a,b)
    x,y,p=e.features(w1)
    assert x.shape==(20,22) and y.shape==(20,) and p.shape==(20,3)
    assert np.all((p>=0)&(p<=1))

def test_hidden_copy_labels_do_not_enter_features():
    w=e.world(np.random.default_rng(100),'ordinary')
    x,y,p=e.features(w)
    changed=list(w);changed[-1]=np.array([-1,-1,-1,-1,-1])
    xx,yy,pp=e.features(tuple(changed))
    assert np.array_equal(x,xx) and np.array_equal(p,pp)
    assert np.all(yy==0)

def test_no_copy_modes_have_no_direct_edges():
    for mode in ('no_copy','broadcast','near_zero'):
        w=e.world(np.random.default_rng(1234),mode,shift=True)
        assert np.all(w[-1]==-1)
        assert not e.features(w)[1].any()

def test_splits_are_distinct_and_deterministic():
    a=e.dataset(1301,2,'warm');b=e.dataset(1301,2,'warm')
    c=e.dataset(1301,2,'dev');d=e.dataset(1301,2,'test',shift=True)
    assert np.array_equal(a['X'],b['X']) and np.array_equal(a['y'],b['y'])
    assert not np.array_equal(a['X'],c['X'])
    assert d['networks']==2*len(e.TEST_MODES)

def test_thresholds_are_abstaining_on_all_low_scores():
    dv={'y':np.array([0,0,1],np.int8),'modes':np.array(['no_copy','broadcast','ordinary'])}
    score=np.array([0.0,.01,.20])
    t=e.choose_threshold(score,dv)
    assert not (score[:2]>=t).any()
    assert score[2]>=t

def test_neural_gate_gradients_are_nonzero():
    torch.manual_seed(5)
    net=e.NeuralGate();x=torch.randn(8,22);y=torch.tensor([0.,1.,0.,1.,1.,0.,1.,0.])
    F=torch.nn.functional.binary_cross_entropy_with_logits(net(x),y)
    F.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.parameters())
