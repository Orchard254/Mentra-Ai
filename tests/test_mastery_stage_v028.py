"""V0.28 data/model-free guards for one-pattern mastery."""
import copy
import pytest
from mentra.mastery_stage_v028 import splits,validate_data,protocol,verify,retained,example,SEEDS,CHECKS

def test_split_independence():
    assert validate_data()
    train,val,final,ood=splits()
    assert len(train)==40 and len(val)==24 and len(final)==26 and len(ood)==6
    assert all(x.answer==x.sentence.split()[0] for x in map(example,train))

def test_no_lexical_leak():
    tr,val,final,ood=splits()
    names={s for t in tr for s in t[:2]}
    assert any(s not in names for t in ood for s in t[:2])
    assert {example(x).sentence for x in tr}.isdisjoint({example(x).sentence for x in val})

def test_no_false_mastery_on_retention_loss():
    b={'order':{'agent':'8/8'},'qa':{'action':'7/8'},'copy':12}
    a=copy.deepcopy(b);a['qa']['action']='5/8'
    assert not retained(b,a)
    a['qa']['action']='6/8'
    assert retained(b,a)
    assert retained(b,dict(a,copy=11))
    assert not retained(b,dict(a,copy=10))

def test_protocol_fails_on_mutation():
    p=protocol()
    assert tuple(SEEDS)==(2801,2802)
    assert CHECKS==(80,160,240)
    verify(p)
    p['max_steps']=10
    with pytest.raises(ValueError):verify(p)
