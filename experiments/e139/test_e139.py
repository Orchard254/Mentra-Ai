from e139 import KnownExperienceGraph,ProvisionalPatternMemory,OneShotMemory,WrapperMatcher,phrase,novel,REL_KEYS,run_memory

def test_known_graph_is_not_supplied_class_labels():
    g=KnownExperienceGraph();assert len(g.component)==48 and len(g.by_component)==12
    for r in REL_KEYS:
        for d in (0,1):
            assert len(set(g.component_of(phrase(r,k,d)) for k in range(4)))==1

def test_new_pattern_not_present_in_training_graph():
    g=KnownExperienceGraph()
    assert all(g.component_of(novel(r,d)) is None for r in REL_KEYS for d in (0,1))

def test_candidate_not_consolidated_after_one_event():
    g=KnownExperienceGraph();m=ProvisionalPatternMemory(g)
    n=novel('help',0);m.observe(n,phrase('help',1,0),'a')
    assert m.status(n)[0]=='provisional'

def test_consolidates_after_two_independent_confirmations():
    g=KnownExperienceGraph();m=ProvisionalPatternMemory(g);n=novel('help',0)
    m.observe(n,phrase('help',0,0),'a');m.observe(n,phrase('help',1,0),'b')
    assert m.status(n)==('consolidated',g.component_of(phrase('help',1,0)))

def test_cannot_double_count_the_same_event():
    g=KnownExperienceGraph();m=ProvisionalPatternMemory(g);n=novel('help',0)
    m.observe(n,phrase('help',0,0),'a');m.observe(n,phrase('help',1,0),'a')
    assert m.status(n)[0]=='provisional'

def test_conflicting_evidence_prevents_registration():
    g=KnownExperienceGraph();m=ProvisionalPatternMemory(g);n=novel('help',0)
    m.observe(n,phrase('help',1,0),'a');m.observe(n,phrase('protect',1,0),'b')
    assert m.status(n)==('provisional',None)

def test_noisy_evidence_never_overwrites_established_patterns():
    g=KnownExperienceGraph();old=dict(g.component);m=ProvisionalPatternMemory(g);n=novel('help',0)
    m.observe(n,phrase('avoid',1,0),'a');m.observe(n,phrase('help',0,0),'b');m.observe(n,phrase('help',2,0),'c')
    assert m.status(n)==('provisional',None) and old==g.component

def test_oneshot_control_prematurely_registers():
    g=KnownExperienceGraph();m=OneShotMemory(g);n=novel('help',0)
    m.observe(n,phrase('avoid',1,0),'a')
    assert m.status(n)[0]=='consolidated' and m.status(n)[1]!=g.component_of(phrase('help',0,0))

def test_witness_wording_is_not_a_learned_relation():
    g=KnownExperienceGraph();m=ProvisionalPatternMemory(g)
    assert m.status('a witness said some words')[0]=='unknown'

def test_staged_scenarios_deterministic_and_no_regression():
    g=KnownExperienceGraph();v=run_memory(13901,g)
    assert v['retention_regressions']==0
    assert all(x['total']==12 for x in v['by_case'].values())