"""V0.9 scientific split, counterfactual supervision and run-integrity tests."""
from argparse import Namespace
from collections import defaultdict
from dataclasses import asdict

import pytest
import torch

from mentra.compositional_curriculum import fresh_lexicons
from mentra.copy_curriculum import make_splits as copy_splits
from mentra.language_data import write_splits
from mentra.model import MentraLM, ModelConfig
from mentra.order_curriculum import (
    NEW_SKILLS, QUESTIONS, TRAIN_FORMATS, VALIDATION_FORMATS, TEST_FORMATS,
    fresh_vocab, build_dataset, aggregate, evaluate, acceptable, run,
)
from mentra.span_curriculum import _unique_words
from mentra.syntax_curriculum import unique_lexicons
from mentra.tokenizer import ByteTokenizer


def test_lexicon_independence_through_v08_seeded_runs():
    parts = fresh_vocab()
    all_seen = {e.text for rows in copy_splits().values() for e in rows}
    all_seen.update(_unique_words(606,580))
    for group in unique_lexicons(707).values():
        all_seen.update(group['actors']+group['actions'])
    for seed in (808,809):
        for group in fresh_lexicons(seed).values():
            all_seen.update(group['actors']+group['actions'])
    vocab = [set(g['actors']+g['actions']) for g in parts.values()]
    assert len(vocab[0]) == 320 and len(vocab[1]) == len(vocab[2]) == 48
    assert all(not group.intersection(all_seen) for group in vocab)
    assert not (vocab[0]&vocab[1] or vocab[0]&vocab[2] or vocab[1]&vocab[2])


def test_nonoverlapping_formats_and_determinism():
    assert len(set(TRAIN_FORMATS+VALIDATION_FORMATS+TEST_FORMATS)) == 7
    data, manifest = build_dataset(train_pairs=6, eval_terms=4)
    assert (data,manifest) == build_dataset(train_pairs=6,eval_terms=4)
    assert build_dataset(seed=910,train_pairs=6,eval_terms=4) != (data,manifest)
    assert len(data['train']['first_who']) == 6*3
    assert len(data['val']['last_action']) == 4*2*2
    assert len(data['test']['first_action']) == 4*2*2
    assert manifest['heldout_order_swaps']
    for stage in data:
        for skill in NEW_SKILLS:
            for e in data[stage][skill]:
                assert e.answer in e.sentence
                assert e.prompt.endswith(QUESTIONS[skill])
                assert len((e.prompt+e.answer+'\n').encode()) <= 65


def test_four_way_counterfactuals_cannot_be_solved_by_one_position():
    data,_=build_dataset(train_pairs=4,eval_terms=4)
    for stage in ('val','test'):
        groups=defaultdict(dict)
        for skill in NEW_SKILLS:
            for e in data[stage][skill]:
                groups[e.sentence][skill]=e.answer
        assert len(groups)==4*2*2
        for values in groups.values():
            assert set(values)==set(NEW_SKILLS)
            assert values['first_who'] != values['last_who']
            assert values['first_action'] != values['last_action']


def test_invalid_splits_fail():
    with pytest.raises(ValueError):
        fresh_vocab(train_terms=10000)
    with pytest.raises(ValueError):
        fresh_vocab(eval_terms=0)
    with pytest.raises(ValueError):
        build_dataset(train_pairs=0)


def test_scoring_has_explicit_denominators_and_preserves_training_mode():
    model=MentraLM(ModelConfig(context_size=64,n_layers=1,n_heads=2,d_model=32))
    data,_=build_dataset(train_pairs=3,eval_terms=3)
    model.train()
    scores=evaluate(model,data['val'],ByteTokenizer())
    assert model.training
    assert aggregate(scores)['total']==3*2*2*4
    assert scores['complete_sentences']['total']==3*2*2
    assert 0 <= scores['complete_sentences']['correct'] <= scores['complete_sentences']['total']


def test_retention_gate_rejects_either_memory_or_language_regression():
    old={'old_qa':{'who':1.0,'action':1.0},'copy':0.9,
         'v08_grammar':{'who':{'correct':8,'total':10},'action':{'correct':8,'total':10}},
         'language_loss':0.2}
    args=Namespace(qa_regression=0.1,copy_regression=0.1,grammar_regression=0.2,language_regression=0.15)
    assert acceptable(old,old,args)
    for key,value in [('old_qa',{'who':0.0,'action':1.0}),('copy',0.2),('language_loss',0.5),
                      ('v08_grammar',{'who':{'correct':0,'total':10},'action':{'correct':0,'total':10}})]:
        changed=dict(old)
        changed[key]=value
        assert not acceptable(changed,old,args)


def test_tiny_two_arm_training_run(tmp_path):
    cfg=ModelConfig(context_size=64,n_layers=1,n_heads=2,d_model=32)
    model=MentraLM(cfg)
    start=tmp_path/'source.pt'
    torch.save({'config':asdict(cfg),'model':model.state_dict(),'tokenizer':'utf8-bytes-v1'}, start)
    language=tmp_path/'language'
    write_splits(language)
    args=Namespace(init_from=str(start),source_dataset_seed=808,
        replay=str(language/'train.txt'), retention_val=str(language/'val.txt'),
        output_dir=str(tmp_path/'weights'),report=str(tmp_path/'report.json'),
        steps=2,eval_every=1,batch_size=2,lr=0.00035,
        seed=909,dataset_seed=909,train_terms=30,eval_terms=2,train_pairs=4,
        qa_seed=1327,copy_seed=202605,qa_regression=0.1,copy_regression=0.1,
        language_regression=0.15,grammar_regression=0.2,threads=1,device='cpu')
    results=run(args)
    assert set(results['arms'])=={'fixed','diverse'}
    assert results['manifest']['examples']['val']['first_who']==8
    for arm in ('fixed','diverse'):
        assert results['arms'][arm]['training_updates']==2
        assert results['arms'][arm]['best_step'] in (0,1,2)
        assert results['arms'][arm]['final_total']['total']==32
        assert (tmp_path/'weights'/f'mentra-v0.9-{arm}.pt').is_file()
    assert (tmp_path/'report.json').is_file()
