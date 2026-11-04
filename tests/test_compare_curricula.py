"""Integrity checks for the matched-step adaptive teaching experiment."""

from argparse import Namespace
from dataclasses import asdict

import pytest
import torch

from mentra.compare_curricula import (TEST_WORDINGS, TRAIN_WORDINGS, VALIDATION_WORDINGS,
                                      aggregate, build_lesson_pool, choose_skill,
                                      measure, run, validate_wording_separation)
from mentra.language_data import write_splits
from mentra.model import MentraLM, ModelConfig
from mentra.qa_data import examples
from mentra.tokenizer import ByteTokenizer


def test_wordings_are_disjoint():
    validate_wording_separation()
    for skill in ("who", "action"):
        assert not set(TEST_WORDINGS[skill]).intersection(TRAIN_WORDINGS[skill])
        assert not set(TEST_WORDINGS[skill]).intersection(VALIDATION_WORDINGS[skill])


def test_training_sentences_do_not_leak_into_final_test():
    s = examples()
    pools = build_lesson_pool(s["train"], 64)
    for skill in ("who", "action"):
        test_sentences = {e.sentence for e in s["test"][skill]}
        validation_sentences = {e.sentence for e in s["val"][skill]}
        assert len(pools[skill]) > 200
        assert not test_sentences.intersection(e.sentence for e in pools[skill])
        assert not validation_sentences.intersection(e.sentence for e in pools[skill])


def test_adaptive_teacher_tie_balances_weak_skills():
    scores = {"who": 0, "action": 0}
    taught = {"who": 0, "action": 0}
    assert choose_skill("adaptive", scores, taught, 1) == "who"
    taught["who"] += 1
    assert choose_skill("adaptive", scores, taught, 2) == "action"
    scores = {"who": 1.0, "action": 0.25}
    assert choose_skill("adaptive", scores, taught, 3) == "action"
    assert choose_skill("fixed", scores, taught, 3) == "who"
    with pytest.raises(ValueError):
        choose_skill("something", scores, taught, 1)


def test_evaluator_has_explicit_denominators():
    model = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32))
    result = measure(model, examples()["test"], TEST_WORDINGS, ByteTokenizer())
    total = aggregate(result)
    assert total["total"] == 45
    assert 0 <= total["correct"] <= total["total"]
    assert 0 <= total["accuracy"] <= 1


def test_matched_compute_short_end_to_end(tmp_path):
    train_data = tmp_path / "language"
    write_splits(train_data)
    small_model = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32))
    init = tmp_path / "init.pt"
    torch.save({"config": asdict(small_model.cfg), "model": small_model.state_dict(),
                "tokenizer": "utf8-bytes-v1"}, init)
    args = Namespace(init_from=str(init), replay=str(train_data / "train.txt"),
                     retention_val=str(train_data / "val.txt"),
                     output_dir=str(tmp_path / "weights"), report=str(tmp_path / "results.json"),
                     cycles=1, steps_per_cycle=2, batch_size=2, lr=0.0004,
                     min_old_accuracy=0.75, max_language_loss_increase=0.15,
                     dataset_seed=1327, seed=11, retention_windows=2, threads=1, device="cpu")
    report = run(args)
    assert report["results"]["fixed"]["gradient_steps"] == 2
    assert report["results"]["adaptive"]["gradient_steps"] == 2
    assert (tmp_path / "weights" / "mentra-v0.4b-fixed.pt").is_file()
    assert (tmp_path / "weights" / "mentra-v0.4b-adaptive.pt").is_file()
    assert report["results"]["fixed"]["final_unseen_total"]["total"] == 45
    assert (tmp_path / "results.json").is_file()
