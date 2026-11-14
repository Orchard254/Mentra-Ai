"""Focused E119 experiment controls and frozen learning tests."""
import json
from pathlib import Path
import pytest
import torch
from e119_data import (sanity, train_facts, FACT_MAP, UNKNOWN_EDGES, PROMPT_TEST, PROMPT_TRAIN, PROMPT_DEV, rows)
from e119_relational_transfer import (HERE, RelationshipMemory, CueHead, fingerprint, facts_tensors,
    KNOWN_FACTS, retrieve, vec_fit, features, old_snapshot, load_frozen_e118, signature)
from e119_composition import TypeLinkLearner, ALIASES, ALIAS_LIST, PARENTS
from e119_predict import predict


def test_splits_and_fact_withholding():
    assert sanity()=={'train':240,'dev':32,'paraphrase':56,'novel_cue':56}
    assert len(train_facts())==112
    assert not (set(PROMPT_TEST)&(set(PROMPT_TRAIN)|set(PROMPT_DEV)))
    assert all((e,r) not in KNOWN_FACTS for e,r in UNKNOWN_EDGES)
    assert all((alias,'part') not in KNOWN_FACTS for alias in ALIASES)


def test_frozen_parent_checkpoint_identity():
    z=json.loads((HERE/'results'/'seed_1301'/'report.json').read_text())
    parents,old,known=load_frozen_e118(1301)
    assert z['old_fingerprints']==signature(old)
    assert all(not p.requires_grad for m in old.values() for p in m.parameters())
    assert z['old_outputs_unchanged']
    assert old_snapshot(parents,known)


def test_relationships_trained_and_unseen_edges_fail():
    for seed in (1301,1302,1303):
        path=HERE/'results'/f'seed_{seed}'
        ck=torch.load(path/'relationship_memory.pt',weights_only=True)
        m=RelationshipMemory();m.load_state_dict(ck['state_dict'])
        assert fingerprint(m)==ck['fingerprint']
        facts=train_facts();a,b,c=facts_tensors(facts)
        with torch.no_grad():assert int((m(a,b).argmax(-1)==c).sum())==112
        report=json.loads((path/'report.json').read_text())
        assert report['stageA']['unseen_relation_edges_correct']==0


def test_stage_b_does_not_change_memory_weights():
    for seed in (1301,1302,1303):
        ck=torch.load(HERE/'results'/f'seed_{seed}'/'relationship_memory.pt',weights_only=True)
        assert ck['fingerprint']==json.loads((HERE/'results'/f'seed_{seed}'/'report.json').read_text())['memory_fingerprint']
        assert not any(k.startswith('cue') for k in ck['state_dict'])


def test_alias_memory_composition_not_taught_as_direct_fact():
    for seed in (1301,1302,1303):
        ck=torch.load(HERE/'results'/f'seed_{seed}'/'type_links.pt',weights_only=True)
        m=TypeLinkLearner();m.load_state_dict(ck['state_dict']);assert fingerprint(m)==ck['fingerprint']
        with torch.no_grad():pred=m(torch.arange(len(ALIAS_LIST))).argmax(-1).tolist()
        assert all(PARENTS[i]==ALIASES[a] for a,i in zip(ALIAS_LIST,pred))
        result=json.loads((HERE/'results'/'composition.json').read_text())[str(seed)]
        assert result['zero_shot_derived_part_correct']==28
        assert result['shuffled_parent_control_correct']==0


def test_taught_fact_retrieval_and_safe_unknown_abstention():
    assert predict('bird','action')['answer']=='flies'
    assert predict('fish','action')['answer']=='swims'
    assert predict('knife','action')['answer']=='cuts'
    assert predict('salmon','part')['answer']=='fins'
    assert predict('sparrow','part')['answer']=='wings'
    assert predict('scalpel','part')['answer']=='blade'
    assert predict('owl','part')['reason']=='RELATION_NOT_TAUGHT'
    assert predict('otter','part')['reason']=='ENTITY_NOT_TAUGHT'


def test_relation_transfer_reports_are_honest():
    agg=json.loads((HERE/'results'/'summary.json').read_text())['aggregate']
    assert agg['learned_transfer']['paraphrase']=={'correct':84,'total':168}
    assert agg['learned_transfer']['novel_cue']=={'correct':126,'total':168}
    assert agg['learned_transfer']['relation_shuffled_paraphrase']['correct']==0
    assert agg['tfidf_baseline']['novel_cue']['correct']==126


def test_training_is_real_and_checkpoint_reloads():
    from e119_relational_transfer import train_memory
    model,stats=train_memory(1301,steps=90)
    assert stats['train_total']==112
    assert fingerprint(model)!=fingerprint(RelationshipMemory())
    ck=torch.load(HERE/'results'/'seed_1301'/'cue_head.pt',weights_only=True)
    v=vec_fit(rows('train'));cue=CueHead(len(v.vocabulary_));cue.load_state_dict(ck['state_dict'])
    assert fingerprint(cue)==ck['fingerprint']


def test_heldout_contexts_do_not_reveal_values():
    for split in ('train','dev','paraphrase','novel_cue'):
        for r in rows(split):
            assert r['answer'] not in r['prompt'].lower().split()
            assert r['prompt'].count(r['entity'])==1