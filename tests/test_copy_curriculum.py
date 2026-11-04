"""Unit and integration tests for the V0.5 copying experiment."""

from argparse import Namespace
from collections import Counter
from dataclasses import asdict

import pytest
import torch

from mentra.copy_curriculum import (ALPHABET, LENGTHS, copy_batch, make_splits,
                                    run, score_copy)
from mentra.language_data import write_splits
from mentra.model import MentraLM, ModelConfig
from mentra.tokenizer import ByteTokenizer


def test_split_is_deterministic_and_never_reuses_strings():
    first = make_splits()
    second = make_splits()
    assert first == second
    assert {name: len(items) for name, items in first.items()} == {
        "train": 1500, "val": 90, "test": 90
    }
    vocab = {name: {row.text for row in rows} for name, rows in first.items()}
    assert vocab["train"].isdisjoint(vocab["val"])
    assert vocab["train"].isdisjoint(vocab["test"])
    assert vocab["val"].isdisjoint(vocab["test"])
    assert {len(x.text) for x in first["train"]} == set(LENGTHS)
    assert all(set(row.text).issubset(set(ALPHABET)) for rows in first.values() for row in rows)


def test_split_rejects_unavailable_unique_sequences():
    with pytest.raises(ValueError):
        make_splits(train_size=8000)
    with pytest.raises(ValueError):
        make_splits(train_size=0)


def test_copy_training_supervises_only_answer_bytes():
    data = make_splits(train_size=5, validation_size=3, test_size=3)["train"]
    x, y = copy_batch(data, "cpu")
    assert x.shape == y.shape
    for i, row in enumerate(data):
        p = len(row.prompt.encode("utf-8"))
        assert torch.all(y[i, :p - 1] == -100)
        assert y[i, p - 1].item() == row.answer.encode("utf-8")[0]
        assert y[i, p + len(row.answer) - 1].item() == 10


def test_score_copy_keeps_model_mode_and_denominators():
    model = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32))
    model.train()
    samples = make_splits(train_size=4, validation_size=4, test_size=4)["test"]
    metrics = score_copy(model, samples, ByteTokenizer())
    assert model.training
    assert metrics["total"] == 4
    assert 0 <= metrics["exact"] <= 4
    assert 0 <= metrics["aligned_char_accuracy"] <= 1


def test_two_step_training_writes_report_and_weights(tmp_path):
    config = ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32)
    model = MentraLM(config)
    init_path = tmp_path / "initial.pt"
    torch.save({"config": asdict(config), "model": model.state_dict(),
                "tokenizer": "utf8-bytes-v1"}, init_path)
    directory = tmp_path / "text"
    write_splits(directory)
    params = Namespace(init_from=str(init_path), replay=str(directory / "train.txt"),
                       retention_val=str(directory / "val.txt"),
                       output=str(tmp_path / "copy.pt"), report=str(tmp_path / "result.json"),
                       steps=2, batch_size=2, eval_every=1, lr=0.0005, threads=1,
                       seed=52, dataset_seed=202605, qa_seed=1327,
                       qa_regression=0.1, max_language_loss_increase=0.15,
                       device="cpu")
    report = run(params)
    assert (tmp_path / "copy.pt").exists()
    assert (tmp_path / "result.json").exists()
    assert report["best_step"] in (0, 1, 2)
    assert report["split_sizes"] == {"train": 1500, "val": 90, "test": 90}
    assert report["final_copy_test"]["total"] == 90
    saved = torch.load(tmp_path / "copy.pt", weights_only=True)
    assert saved["tokenizer"] == "utf8-bytes-v1"
