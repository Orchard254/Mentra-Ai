"""V0.6: unique lexical splits, valid labels and test-only-after-selection plumbing."""
from argparse import Namespace
from dataclasses import asdict

import pytest
import torch

from mentra.copy_curriculum import make_splits as copy_splits
from mentra.span_curriculum import make_span_splits, score_spans, run
from mentra.model import MentraLM, ModelConfig
from mentra.tokenizer import ByteTokenizer
from mentra.language_data import write_splits


def test_lexical_splits_never_overlap_each_other_or_prior_copy():
    pools = make_span_splits(examples_per_skill=100)
    for split, by_skill in pools.items():
        names = {e.answer for skill in by_skill for e in by_skill[skill]}
        other = {e.answer for other_split, rows in pools.items() if other_split != split
                 for skill in rows for e in rows[skill]}
        assert names.isdisjoint(other)
    copy_words = {e.text for rows in copy_splits().values() for e in rows}
    assert all(e.answer not in copy_words for by_skill in pools.values()
               for skill in by_skill for e in by_skill[skill])


def test_prompts_have_correct_answers_inside_sentence_and_fit_context():
    examples = make_span_splits(examples_per_skill=60)
    for by_skill in examples.values():
        for skill, rows in by_skill.items():
            assert rows
            for row in rows:
                assert row.answer in row.sentence.rstrip('.').split(' ')
                assert len((row.prompt + row.answer + '\n').encode()) <= 65
                assert row.prompt.endswith(('Who? ', 'Action? '))
                assert row.skill == skill


def test_split_seed_is_deterministic():
    a = make_span_splits(seed=606)
    assert a == make_span_splits(seed=606)
    assert a != make_span_splits(seed=607)
    with pytest.raises(ValueError):
        make_span_splits(train_terms=0)


def test_score_spans_has_correct_denominator():
    tiny = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32))
    pool = make_span_splits(examples_per_skill=3)['test']
    result = score_spans(tiny, pool, ByteTokenizer())
    assert set(result) == {'who', 'action'}
    assert all(result[k]['total'] == 3 for k in result)
    assert all(0 <= result[k]['correct'] <= 3 for k in result)


def test_small_end_to_end(tmp_path):
    cfg = ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32)
    model = MentraLM(cfg)
    source = tmp_path / 'init.pt'
    torch.save({'config':asdict(cfg),'model':model.state_dict(),'tokenizer':'utf8-bytes-v1'},source)
    directory=tmp_path / 'corpus'
    write_splits(directory)
    args=Namespace(init_from=str(source),replay=str(directory/'train.txt'),
                   retention_val=str(directory/'val.txt'), output=str(tmp_path/'out.pt'),
                   report=str(tmp_path/'report.json'), steps=2, eval_every=1,
                   batch_size=2,lr=0.0003,threads=1,seed=606,dataset_seed=606,
                   examples_per_skill=3,copy_seed=202605,qa_seed=1327,
                   qa_regression=0.1,copy_regression=0.1,
                   max_language_loss_increase=0.15,device='cpu')
    result=run(args)
    assert (tmp_path/'out.pt').is_file()
    assert (tmp_path/'report.json').is_file()
    assert result['selected_step'] in (0,1,2)
    assert result['final_span_test']['who']['total'] == 3
