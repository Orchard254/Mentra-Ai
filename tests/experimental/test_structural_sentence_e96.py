"""Focused controls for the exploratory E96 sentence decomposition study."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import pytest
import torch
from structural_sentence_e96 import (STEMS,POS,ROLES,datasets,encode,SentenceModel,
    frozen_foundation,fingerprint,experiment,simple_baselines)


def test_same_sentences_but_different_annotation_density():
    r=datasets(20261113)
    assert len(r['train'])==480 and len(r['dev'])==120 and len(r['test'])==240
    train={(x['target_stem'],x['template']) for x in r['train']}
    dev={(x['target_stem'],x['template']) for x in r['dev']}
    test={(x['target_stem'],x['template']) for x in r['test']}
    assert len(STEMS)==30
    assert not train & dev and not train & test and not dev & test
    for stem in STEMS:
        assert {row['label'] for row in r['train'] if row['target_stem']==stem}=={0,1}


def test_annotation_explains_more_than_noun_verb():
    r=datasets(20261113)
    example=next(row for row in r['train'] if row['template']=='we see the {x}' and row['target_stem']=='paint')
    assert example['tokens']==['we','see','the','paint']
    assert [POS[x] for x in example['pos']]==['PRON','VERB','DET','NOUN']
    assert [ROLES[x] for x in example['roles']]==['SUBJECT','ACTION','OTHER','OBJECT']
    assert example['label']==0 and example['target']==3
    ambiguous=next(row for row in r['test'] if row['target_stem']=='work' and row['template']=='the {x} can work') if any(row['template']=='the {x} can work' for row in r['test']) else None
    if ambiguous:
        assert ambiguous['tokens']==['the','work','can','work']
        assert ambiguous['target']==1


def test_same_input_and_initial_weights_for_all_conditions():
    frozen=frozen_foundation()
    assert frozen.shape==(26,16)
    baseline=SentenceModel(frozen,1337)
    structured=SentenceModel(frozen,1337)
    assert fingerprint(baseline)==fingerprint(structured)
    assert all(not p.requires_grad for p in baseline.letters.parameters())
    split=datasets(20261113)
    encoded=encode(split['train'])
    assert encoded['characters'].shape[0]==len(split['train'])
    assert encoded['tags'].shape==encoded['roles'].shape


def test_simple_position_and_majority_baselines_are_nontrivial():
    split=datasets(20261113)
    base=simple_baselines(split)
    assert .5<base['position_only_target_accuracy']<.95
    assert .1<base['majority_token_pos_accuracy']<.5
    assert .2<base['majority_role_accuracy']<.6


def test_frozen_alphabet_and_both_heldout_splits_reproducible():
    seeds=[20261113,20261114,20261115,20261116,20261117]
    r=experiment(seeds,steps=150,template_split='rotated')
    assert all(row['previous_alphabet_weights_unchanged'] for row in r['results'])
    assert all(row['train_sentences']==480 and row['test_sentences']==240 for row in r['results'])
    sparse=r['means']['target_only']['target_accuracy']
    token=r['means']['all_word_tags']['target_accuracy']
    full=r['means']['full_breakdown']['target_accuracy']
    assert abs(sparse-.9516666666666667)<1e-8
    assert abs(token-.9783333333333333)<1e-8
    assert abs(full-.9566666666666667)<1e-8
    assert full<token  # preserve the negative finding rather than hiding it
    assert any(row['results']['full_breakdown']['test']['target_accuracy']<.95 for row in r['results'])


def test_one_template_split_is_easier_and_does_not_prove_generalization():
    r=experiment([20261113],steps=150,template_split='fixed')
    assert r['means']['target_only']['target_accuracy']==1.
    assert r['protocol']['novel_target_vocabulary_in_test'] is False
    assert r['protocol']['same_sentence_count_but_more_supervised_labels'] is True
    assert r['protocol']['frozen_join_reuse_tested'] is False
