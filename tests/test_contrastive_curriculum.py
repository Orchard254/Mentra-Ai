"""Integrity and reproducibility gates for Mentra V0.10."""

from argparse import Namespace
from dataclasses import asdict

import pytest
import torch

from mentra.contrastive_curriculum import (
    FINAL_FORMATS, VALIDATION_FORMATS, contrastive_batch,
    fresh_vocab_10, make_dataset, passes_retention, selection_rank, run,
)
from mentra.order_curriculum import NEW_SKILLS, TRAIN_FORMATS
from mentra.copy_curriculum import make_splits as copy_splits
from mentra.model import MentraLM, ModelConfig
from mentra.language_data import write_splits
from mentra.tokenizer import ByteTokenizer


def test_new_vocab_is_disjoint_across_seeds_and_splits():
    lex_a = fresh_vocab_10(1010)
    lex_b = fresh_vocab_10(1011)
    lex_c = fresh_vocab_10(1012)
    lex_d = fresh_vocab_10(1013)
    combined = []
    for lex in (lex_a, lex_b, lex_c, lex_d):
        for stage in ("train", "val", "test"):
            terms = set(lex[stage]["actors"] + lex[stage]["actions"])
            assert len(terms) == 2 * len(lex[stage]["actors"])
            combined.append(terms)
    assert all(a.isdisjoint(b) for i, a in enumerate(combined) for b in combined[i+1:])
    copy_words = {e.text for rows in copy_splits().values() for e in rows}
    assert not set.union(*combined).intersection(copy_words)
    with pytest.raises(ValueError):
        fresh_vocab_10(1009)


def test_paired_order_swaps_have_four_complementary_labels_each():
    data, _ = make_dataset(1010,train_terms=12,eval_terms=3,train_pairs=5)
    assert len(data["train"]["groups"]) == 5 * len(TRAIN_FORMATS)
    for group in data["train"]["groups"]:
        assert len(group) == 8
        assert {e.skill for e in group} == set(NEW_SKILLS)
        assert group[0].answer == group[5].answer  # first actor = swapped last actor
        assert group[1].answer == group[4].answer  # last actor = swapped first actor
        assert group[2].answer == group[7].answer  # first action = swapped last action
        assert group[3].answer == group[6].answer  # last action = swapped first action
    for stage in ("val", "test"):
        assert len(data[stage]["groups"]) == 3 * 2
        assert all(len(data[stage]["skills"][s]) == 12 for s in NEW_SKILLS)


def test_syntax_never_overlaps_train_validation_final():
    assert set(TRAIN_FORMATS).isdisjoint(VALIDATION_FORMATS)
    assert set(TRAIN_FORMATS).isdisjoint(FINAL_FORMATS)
    assert set(VALIDATION_FORMATS).isdisjoint(FINAL_FORMATS)
    data, manifest = make_dataset(1011,train_terms=12,eval_terms=3,train_pairs=5)
    assert data == make_dataset(1011,train_terms=12,eval_terms=3,train_pairs=5)[0]
    assert manifest['same_train_pool_both_arms']
    assert all(len((e.prompt+e.answer+'\n').encode()) <= 65 for stage in data.values()
               for group in stage['groups'] for e in group)


def test_contrastive_batches_are_complete_and_counted():
    data, _ = make_dataset(1010,train_terms=12,eval_terms=3,train_pairs=5)
    x, y = contrastive_batch(data['train']['groups'], 16, ByteTokenizer(), 'cpu')
    assert x.shape == y.shape and x.shape[0] == 16
    assert (y != -100).sum() >= 16
    with pytest.raises(ValueError):
        contrastive_batch(data['train']['groups'], 12, ByteTokenizer(),'cpu')


def test_selection_rank_prioritizes_complete_sentence_mastery():
    def scores(four, total, min_role):
        d={s:{'correct':int(10*min_role),'total':10,'accuracy':min_role} for s in NEW_SKILLS}
        d['complete_sentences']={'correct':four,'total':total,'accuracy':four/total}
        return d
    assert selection_rank(scores(1,10,.1)) > selection_rank(scores(0,10,.9))
    assert selection_rank(scores(1,10,.5)) > selection_rank(scores(1,10,.4))


def test_retention_gate_rejects_qa_copy_grammar_order_and_language_regression():
    base={'old_qa':{'who':1.0,'action':1.0},'copy':1.0,
          'grammar':{'who':{'correct':10,'total':10},'action':{'correct':10,'total':10}},
          'old_order':{s:{'correct':10,'total':10} for s in NEW_SKILLS},
          'language_loss':.2}
    args=Namespace(qa_regression=.1,copy_regression=.1,grammar_regression=.2,
                   order_regression=.15,language_regression=.15)
    assert passes_retention(base,base,args)
    for changed in (
        {'old_qa':{'who':.5,'action':1}}, {'copy':.5},
        {'grammar':{'who':{'correct':0,'total':10},'action':{'correct':10,'total':10}}},
        {'old_order':{s:{'correct':0,'total':10} for s in NEW_SKILLS}},
        {'language_loss':.5}):
        candidate=dict(base,copies='')
        candidate.update(changed)
        assert not passes_retention(candidate,base,args)


def test_tiny_end_to_end_preserves_source_and_writes_artifacts(tmp_path):
    cfg=ModelConfig(context_size=64,n_layers=1,n_heads=2,d_model=32)
    model=MentraLM(cfg)
    src=tmp_path/'source.pt'
    torch.save({'config':asdict(cfg),'model':model.state_dict(),
                'tokenizer':'utf8-bytes-v1'},src)
    before=src.read_bytes()
    data=tmp_path/'language'
    write_splits(data)
    args=Namespace(init_from=str(src),previous_order_seed=910,source_dataset_seed=808,
                   replay=str(data/'train.txt'),retention_val=str(data/'val.txt'),
                   output_dir=str(tmp_path/'outputs'),report=str(tmp_path/'report.json'),
                   steps=2,eval_every=1,warmup_steps=0,batch_size=8,lr=.00035,threads=1,seed=1010,
                   dataset_seed=1010,train_terms=12,eval_terms=3,train_pairs=4,
                   qa_seed=1327,copy_seed=202605,qa_regression=.1,copy_regression=.1,
                   grammar_regression=.2,order_regression=.15,language_regression=.15,device='cpu')
    out=run(args)
    assert src.read_bytes()==before
    assert (tmp_path/'report.json').exists()
    assert out['arms']['ordinary']['training_updates']==out['arms']['contrastive']['training_updates']==2
    assert all((tmp_path/'outputs'/f'mentra-v0.10-{a}.pt').exists() for a in ('ordinary','contrastive'))
    assert all(out['arms'][a]['final_test']['complete_sentences']['total']==12 for a in ('ordinary','contrastive'))
