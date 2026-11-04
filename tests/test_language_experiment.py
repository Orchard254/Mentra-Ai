import json
from argparse import Namespace

import pytest
import torch

from mentra.evaluate import evaluate_bytes
from mentra.experiment import run
from mentra.language_data import make_splits, write_splits
from mentra.model import MentraLM, ModelConfig


def test_splits_disjoint_and_deterministic():
    first = make_splits(2026)
    assert first == make_splits(2026)
    assert first != make_splits(2027)
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        assert set(first[left]).isdisjoint(first[right])
    assert all(line.endswith(".") for part in first.values() for line in part)


def test_manifest_hashes_stable(tmp_path):
    first = write_splits(tmp_path, seed=2026)
    assert first == write_splits(tmp_path, seed=2026)
    assert first == json.loads((tmp_path / "manifest.json").read_text())
    assert first["splits"]["val"]["sentences"] > 0


def test_deterministic_evaluation_and_restored_mode():
    model = MentraLM(ModelConfig(context_size=8, n_layers=1, n_heads=2, d_model=32))
    tokens = torch.randint(0, 256, (120,), dtype=torch.long)
    model.train()
    a = evaluate_bytes(model, tokens, windows=6, batch_size=2)
    b = evaluate_bytes(model, tokens, windows=6, batch_size=3)
    assert a["evaluated_tokens"] == b["evaluated_tokens"]
    assert a["next_byte_accuracy"] == b["next_byte_accuracy"]
    assert abs(a["loss"] - b["loss"]) < 2e-5  # Batch reduction can vary in last bits.
    assert model.training
    assert 0 <= a["next_byte_accuracy"] <= 1
    assert a["loss"] > 0


def test_evaluator_rejects_short_inputs():
    model = MentraLM(ModelConfig(context_size=8, n_layers=1, n_heads=2, d_model=32))
    with pytest.raises(ValueError, match="shorter"):
        evaluate_bytes(model, torch.arange(8))


def test_end_to_end_experiment_checkpoint_and_report(tmp_path):
    checkpoint = tmp_path / "trained.pt"
    report_file = tmp_path / "results.json"
    args = Namespace(
        threads=1, seed=4, dataset_seed=7,
        data_dir=str(tmp_path / "data"), preset="micro", device="cpu", init_from=None,
        steps=2, batch_size=2, lr=0.001, eval_every=1, windows=2,
        output=str(checkpoint), report=str(report_file), prompt="The farmer",
        generate_tokens=3, temperature=1.0,
    )
    report = run(args)
    assert checkpoint.is_file()
    assert report_file.is_file()
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["tokenizer"] == "utf8-bytes-v1"
    assert saved["dataset"] == "mentra-controlled-grammar-v1"
    assert report["best_validation"]["loss"] <= report["initial_validation"]["loss"]
    assert report["final_test"]["evaluated_tokens"] == 2 * 64
