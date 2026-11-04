"""V0.7 checks for data isolation, generation correctness and reproducibility."""
from argparse import Namespace
from dataclasses import asdict

import pytest
import torch

from mentra.copy_curriculum import make_splits as copy_splits
from mentra.language_data import write_splits
from mentra.model import MentraLM, ModelConfig
from mentra.span_curriculum import _unique_words
from mentra.syntax_curriculum import (
    TRAIN_TEMPLATES, VALIDATION_TEMPLATES, FINAL_TEST_TEMPLATES,
    batched_answers, make_examples, score, unique_lexicons, run,
)
from mentra.teach import greedy_answer
from mentra.tokenizer import ByteTokenizer


def test_unique_lexicons_exclude_prior_splits_and_are_separated():
    lex = unique_lexicons()
    parts = {stage: set(split['actors'] + split['actions']) for stage, split in lex.items()}
    excluded = set(_unique_words(606, 580))
    excluded.update(e.text for rows in copy_splits().values() for e in rows)
    assert all(part.isdisjoint(excluded) for part in parts.values())
    assert parts['train'].isdisjoint(parts['val'])
    assert parts['train'].isdisjoint(parts['test'])
    assert parts['val'].isdisjoint(parts['test'])
    assert all(set(split['actors']).isdisjoint(split['actions']) for split in lex.values())


def test_templates_not_reused_between_training_validation_and_final():
    assert set(TRAIN_TEMPLATES).isdisjoint(VALIDATION_TEMPLATES)
    assert set(TRAIN_TEMPLATES).isdisjoint(FINAL_TEST_TEMPLATES)
    assert set(VALIDATION_TEMPLATES).isdisjoint(FINAL_TEST_TEMPLATES)
    stages, manifest = make_examples(train_pairs=5, eval_terms=4)
    assert manifest['examples']['train']['who'] == 5 * len(TRAIN_TEMPLATES)
    assert manifest['examples']['val']['action'] == 4 * len(VALIDATION_TEMPLATES)
    assert manifest['examples']['test']['who'] == 4 * len(FINAL_TEST_TEMPLATES)
    for stage in stages:
        for skill, entries in stages[stage].items():
            assert entries
            for prompt, answer, what, sentence in entries:
                assert answer in sentence
                assert what == skill
                assert len((prompt + answer + '\n').encode()) <= 65


def test_split_is_deterministic():
    assert make_examples(train_pairs=5, eval_terms=4) == make_examples(train_pairs=5, eval_terms=4)
    assert make_examples(seed=706, train_pairs=5, eval_terms=4) != make_examples(seed=707, train_pairs=5, eval_terms=4)
    with pytest.raises(ValueError):
        unique_lexicons(train_terms=5000)


def test_batched_greedy_matches_single_example_greedy():
    model = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32))
    token = ByteTokenizer()
    prompts = ['abcd did efg.\nWho? ', 'bc did fghi.\nAction? ', 'abcd did efgh.\nAction? ']
    model.train()
    batched = batched_answers(model, prompts, token, limit=8, batch_size=2)
    single = [greedy_answer(model, prompt, token, limit=8) for prompt in prompts]
    assert batched == single
    assert model.training
    assert score(model, make_examples(train_pairs=2, eval_terms=2)[0]['val'], token)['who']['total'] == 4


def test_tiny_run_saves_selected_weights_and_report(tmp_path):
    cfg = ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32)
    model = MentraLM(cfg)
    src = tmp_path / 'model.pt'
    torch.save({'config': asdict(cfg), 'model': model.state_dict(), 'tokenizer':'utf8-bytes-v1'}, src)
    data = tmp_path / 'data'
    write_splits(data)
    opts = Namespace(init_from=str(src), replay=str(data/'train.txt'), retention_val=str(data/'val.txt'),
        output=str(tmp_path/'selected.pt'), report=str(tmp_path/'result.json'),
        steps=2, eval_every=1, batch_size=2, lr=0.00035, threads=1, seed=707,
        dataset_seed=707, train_terms=50, eval_terms=3, train_pairs=4,
        qa_seed=1327, copy_seed=202605, qa_regression=0.1, copy_regression=0.1,
        language_regression=0.15, device='cpu')
    report=run(opts)
    assert (tmp_path/'selected.pt').exists()
    assert (tmp_path/'result.json').exists()
    assert report['best_step'] in (0,1,2)
    assert report['final_unseen_templates']['action']['total'] == 3*len(FINAL_TEST_TEMPLATES)
