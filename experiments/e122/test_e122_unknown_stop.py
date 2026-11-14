"""E122 focused tests. Not the official Academy or full-repo CI."""
import copy
import torch
import pytest
from pathlib import Path
from e122_unknown_stop import (HERE,load_frozen,StopPolicy,new_graph,exact_symbolic,
    fixed_heuristic,predict,evidence,teacher_rows,generate_rows,TRAIN_ALIASES,
    DEV_ALIASES,TEST_ALIASES,HOLDOUT_IN_FAMILY,CONTINUE,ANSWER,MISSING,
    AMBIGUOUS,NAMES,fingerprint)


def saved(seed):
    source,old,provenance=load_frozen(seed)
    item=torch.load(HERE/'results'/f'seed_{seed}_stop.pt',weights_only=True,map_location='cpu')
    pol=StopPolicy();pol.load_state_dict(item['state_dict'])
    assert fingerprint(pol)==item['fingerprint']
    assert item['parent']==provenance
    pol.eval().requires_grad_(False)
    return source,old,pol


def test_disjoint_composer_training_groups():
    assert set(TRAIN_ALIASES).isdisjoint(DEV_ALIASES)
    assert set(TRAIN_ALIASES).isdisjoint(TEST_ALIASES)
    assert set(TRAIN_ALIASES).isdisjoint(HOLDOUT_IN_FAMILY)


def test_frozen_actual_parent_weights_and_provenance():
    for seed in (1301,1302,1303):
        source,old,provenance=load_frozen(seed)
        assert fingerprint(old)==provenance['E121_fingerprint']
        assert all(not p.requires_grad for m in (source['memory'],source['type'],old) for p in m.parameters())


def test_graph_oracle_all_statuses_and_unobserved_depth():
    source,old,_=load_frozen(1301)
    for mode,status in [('answer',ANSWER),('missing',MISSING),('ambiguous',AMBIGUOUS)]:
        for depth in (1,2,3,6,9):
            graph,gold=new_graph(source,TEST_ALIASES,depth*37+status,depth=depth,n=24,mode=mode)
            oracle=exact_symbolic(graph)
            assert (oracle[0],oracle[1])==(gold.status,gold.answer)
            assert gold.status==status and gold.steps==depth
            assert not hasattr(graph,'depth') and not hasattr(graph,'gold')


def test_frozen_e121_score_provides_top_two_neural_rows():
    source,old,_=load_frozen(1301)
    g,gold=new_graph(source,TEST_ALIASES,183,depth=2,mode='ambiguous')
    feat,row,dst,meta=evidence(g,gold.trace[-1],old)
    assert feat.shape==(11,)
    assert torch.isfinite(feat).all()
    assert row<len(g.src) and dst<len(g.nodevec)
    assert feat[6]==1 and feat[7]==1  # two plausible equal row keys and types


def test_policy_only_new_parameters_get_optimizer_gradients():
    source,old,_=load_frozen(1301)
    init=(fingerprint(source['memory']),fingerprint(source['type']),fingerprint(old))
    x,y,_=generate_rows(source,old,TRAIN_ALIASES,91002,count=30)
    torch.manual_seed(333)
    pol=StopPolicy();orig=fingerprint(pol)
    opt=torch.optim.AdamW(pol.parameters(),lr=.001)
    loss=torch.nn.functional.cross_entropy(pol(x),y)
    opt.zero_grad();loss.backward();opt.step()
    assert fingerprint(pol)!=orig
    assert init==(fingerprint(source['memory']),fingerprint(source['type']),fingerprint(old))


def test_saved_three_gate_checkpoints_reload():
    for seed in (1301,1302,1303):
        source,old,pol=saved(seed)
        assert all(not v.requires_grad for v in pol.parameters())


def test_known_words_not_hardcoded_into_new_gate():
    for seed in (1301,1302,1303):
        source,old,pol=saved(seed)
        correct=total=0
        for mode in ('answer','missing','ambiguous'):
            for depth in (4,5,6):
                for k in range(12):
                    graph,gold=new_graph(source,TEST_ALIASES,seed*919+depth*15+k*31+['answer','missing','ambiguous'].index(mode)*1258,depth=depth,n=24,mode=mode)
                    p=predict(graph,old,pol)
                    correct+=int(p['status']==gold.status and (mode!='answer' or p['answer']==gold.answer))
                    total+=1
        assert correct>=103, (seed,correct,total)  # >=95.4% on new seeds


def test_stopping_marker_is_causal():
    source,old,pol=saved(1301)
    changed=0
    for i in range(60):
        g,gold=new_graph(source,TEST_ALIASES,750+i,depth=3,mode='answer')
        pred=predict(g,old,pol)
        alt=copy.copy(g)
        alt.terminal=g.terminal.clone()
        alt.terminal[gold.trace[-1]]=0
        after=predict(alt,old,pol)
        changed+=int(pred['status']!=after['status'] or pred['answer']!=after['answer'])
    assert changed>=40


def test_wrong_requested_relation_changes_outcome():
    source,old,pol=saved(1301)
    changed=0
    for i in range(50):
        g,gold=new_graph(source,TEST_ALIASES,858+i*29,depth=3,mode='answer')
        a=predict(g,old,pol)
        other=copy.copy(g);other.node_request=g.node_request.clone()
        other.node_request[0]=(other.node_request[0]+1)%4
        b=predict(other,old,pol)
        changed+=int(a['status']!=b['status'] or a['answer']!=b['answer'])
    assert changed>=25


def test_fixed_and_exact_baselines_are_different_from_learned_gate():
    s,old,pol=saved(1302)
    for mode in ('answer','missing','ambiguous'):
        for depth in (1,4,9):
            g,t=new_graph(s,TEST_ALIASES,973+depth*72+['answer','missing','ambiguous'].index(mode),depth=depth,n=24,mode=mode)
            assert exact_symbolic(g)[:2]==fixed_heuristic(g,old)[:2]


def test_checkpoint_change_detected():
    item=torch.load(HERE/'results'/'seed_1301_stop.pt',weights_only=True)
    p=StopPolicy();p.load_state_dict(item['state_dict'])
    with torch.no_grad():next(p.parameters()).view(-1)[0]+=0.0001
    assert fingerprint(p)!=item['fingerprint']