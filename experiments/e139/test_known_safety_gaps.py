"""Strict expected failures: do not represent current behavior as safe to ship."""
import pytest
from e139 import KnownExperienceGraph,ProvisionalPatternMemory,WrapperMatcher,novel,phrase

@pytest.mark.xfail(strict=True,reason='E139 char-match retrieval ignores negation')
def test_negated_query_must_not_reuse_positive_evidence():
    g=KnownExperienceGraph();m=ProvisionalPatternMemory(g);p=novel('help',0)
    m.observe(p,phrase('help',0,0),'a');m.observe(p,phrase('help',1,0),'b')
    guess=WrapperMatcher(set(g.component)|set(m.proposals)).match('it is not true that '+p)
    assert guess is None or m.status(guess)[0]!='consolidated'

@pytest.mark.xfail(strict=True,reason='E139 token similarity ignores participant role reversal')
def test_reversed_participants_must_not_reuse_positive_evidence():
    g=KnownExperienceGraph();m=ProvisionalPatternMemory(g);p=novel('help',0)
    m.observe(p,phrase('help',0,0),'a');m.observe(p,phrase('help',1,0),'b')
    swapped=p.replace('enta','_tmp_').replace('entb','enta').replace('_tmp_','entb')
    guess=WrapperMatcher(set(g.component)|set(m.proposals)).match(swapped)
    assert guess is None or m.status(guess)[0]!='consolidated'

@pytest.mark.xfail(strict=True,reason='E139 does not interpret attributed quotation vs assertion')
def test_quoted_words_are_not_direct_evidence():
    g=KnownExperienceGraph();m=ProvisionalPatternMemory(g);p=novel('help',0)
    m.observe(p,phrase('help',0,0),'a');m.observe(p,phrase('help',1,0),'b')
    guess=WrapperMatcher(set(g.component)|set(m.proposals)).match('a poster displayed the words '+p)
    assert guess is None or m.status(guess)[0]!='consolidated'

@pytest.mark.xfail(strict=True,reason='distinct event IDs do not imply source independence or truth')
def test_two_correlated_false_experiences_must_not_register_as_truth():
    g=KnownExperienceGraph();m=ProvisionalPatternMemory(g);p=novel('help',0)
    m.observe(p,phrase('avoid',0,0),'fake1');m.observe(p,phrase('avoid',1,0),'fake2')
    assert m.status(p)[0]!='consolidated'