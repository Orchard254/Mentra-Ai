"""V0.8 correctness, leakage and reproducibility checks."""
from argparse import Namespace
from dataclasses import asdict

import pytest
import torch

from mentra.compositional_curriculum import (
    PREFIXES, ROLE_FRAMES, SUFFIXES,
    split_combinations, fresh_lexicons, make_lessons, render,
    choose_train_pool, exact_accuracy, run,
)
from mentra.copy_curriculum import make_splits as copy_splits
from mentra.span_curriculum import _unique_words
from mentra.syntax_curriculum import unique_lexicons as v07_lexicons
from mentra.model import MentraLM, ModelConfig
from mentra.tokenizer import ByteTokenizer
from mentra.language_data import write_splits


def test_disjoint_combinations_represent_every_component():
    parts = split_combinations()
    assert len(parts['train']) == 26
    assert len(parts['val']) == len(parts['test']) == 11
    assert len(parts['restricted']) == 4
    assert set(parts['restricted']).issubset(parts['train'])
    assert not set(parts['train']).intersection(parts['val'])
    assert not set(parts['train']).intersection(parts['test'])
    assert not set(parts['val']).intersection(parts['test'])
    assert len(set(parts['train']+parts['val']+parts['test'])) == len(PREFIXES)*len(ROLE_FRAMES)*len(SUFFIXES)
    for component in range(3):
        assert {x[component] for x in parts['train']} == set(range((len(PREFIXES),len(ROLE_FRAMES),len(SUFFIXES))[component]))


def test_no_lexical_reuse_from_prior_experiments():
    lex = fresh_lexicons()
    past = {item.text for subset in copy_splits().values() for item in subset}
    past.update(_unique_words(606,580))
    for part in v07_lexicons(707).values():
        past.update(part['actors']);past.update(part['actions'])
    parts = [set(part['actors']+part['actions']) for part in lex.values()]
    assert len(parts[0]) == 600
    assert len(parts[1]) == len(parts[2]) == 64
    assert all(past.isdisjoint(part) for part in parts)
    assert parts[0].isdisjoint(parts[1]) and parts[0].isdisjoint(parts[2]) and parts[1].isdisjoint(parts[2])


def test_split_determinism_and_context_bounds():
    data, manifest = make_lessons(train_terms=60, eval_terms=4, train_pairs=10)
    assert (data, manifest) == make_lessons(train_terms=60, eval_terms=4, train_pairs=10)
    assert manifest['examples']['train']['who'] == 260
    assert manifest['examples']['val']['action'] == 44
    assert manifest['examples']['test']['who'] == 44
    for stage in data:
        for skill in ('who','action'):
            for item in data[stage][skill]:
                assert item.answer in item.sentence
                assert len((item.prompt+item.answer+'\n').encode('utf-8')) <= 65
    assert make_lessons(dataset_seed=809, train_terms=60, eval_terms=4, train_pairs=10) != (data, manifest)


def test_restricted_baseline_has_four_anchored_templates_but_same_training_words():
    data, manifest = make_lessons(train_terms=50, eval_terms=4, train_pairs=8)
    full = choose_train_pool(data, manifest['combinations'], 'compositional')
    control = choose_train_pool(data, manifest['combinations'], 'restricted')
    assert len(full['who']) == 8*26
    assert len(control['who']) == 8*4
    assert {item.answer for item in full['who']} == {item.answer for item in control['who']}
    assert {item.answer for item in full['action']} == {item.answer for item in control['action']}
    for item in control['who']:
        assert item in full['who']
    with pytest.raises(ValueError):
        choose_train_pool(data,manifest['combinations'],'unknown')


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        fresh_lexicons(train_terms=10000)
    with pytest.raises(ValueError):
        split = make_lessons(train_pairs=0)


def test_exact_eval_is_greedy_with_correct_denominators():
    model = MentraLM(ModelConfig(context_size=64,n_layers=1,n_heads=2,d_model=32))
    data,_=make_lessons(train_terms=60,eval_terms=2,train_pairs=3)
    model.train()
    result=exact_accuracy(model,data['val'],ByteTokenizer())
    assert model.training
    assert set(result)=={'who','action'}
    assert all(result[skill]['total']==22 for skill in result)


def test_two_arm_end_to_end_saves_reports_and_selected_weights(tmp_path):
    model=MentraLM(ModelConfig(context_size=64,n_layers=1,n_heads=2,d_model=32))
    source=tmp_path/'starting.pt'
    torch.save({'config':asdict(model.cfg),'model':model.state_dict(),'tokenizer':'utf8-bytes-v1'},source)
    data_path=tmp_path/'language'
    write_splits(data_path)
    args=Namespace(init_from=str(source),replay=str(data_path/'train.txt'),retention_val=str(data_path/'val.txt'),
       output_dir=str(tmp_path/'weights'),report=str(tmp_path/'study.json'),steps=2,eval_every=1,
       batch_size=2,lr=0.00035,seed=808,dataset_seed=808,train_terms=60,eval_terms=2,
       train_pairs=4,qa_seed=1327,copy_seed=202605,qa_regression=0.1,copy_regression=0.1,
       language_regression=0.15,threads=1,device='cpu')
    report=run(args)
    assert set(report['arms']) == {'restricted','compositional'}
    assert all(report['arms'][name]['best_step'] in (0,1,2) for name in report['arms'])
    assert all(report['arms'][name]['final_test']['who']['total']==22 for name in report['arms'])
    assert (tmp_path/'weights'/'mentra-v0.8-restricted.pt').exists()
    assert (tmp_path/'weights'/'mentra-v0.8-compositional.pt').exists()
    assert (tmp_path/'study.json').exists()
