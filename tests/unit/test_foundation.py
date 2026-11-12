"""Native P0 training/evaluation: a candidate cannot be mistaken for mastery."""
from pathlib import Path

import pytest
import torch

from mentra.artifacts.checkpoints import load_checkpoint, model_from_checkpoint
from mentra.data.corpus import load_foundation, reject_foundation_overlap
from mentra.training.foundation import FoundationOptions, foundation_batch, score_foundation, train_foundation

ROOT = Path(__file__).resolve().parents[2] / "datasets/academy/foundation"


def test_public_raw_split_is_verified_without_english_prompts():
    train = load_foundation(ROOT / "k0_p0_train.jsonl", split="train")
    validation = load_foundation(ROOT / "k0_p0_validation.jsonl", split="validation")
    diagnostic = load_foundation(ROOT / "k0_p0_diagnostic.jsonl", split="diagnostic")
    assert (len(train), len(validation), len(diagnostic)) == (78, 26, 26)
    assert len({x.prefix for x in train + validation + diagnostic}) == 130
    assert {x.expected_next for x in train} == set("abcdefghijklmnopqrstuvwxyz")
    reject_foundation_overlap(train, validation)
    assert all(x.prefix.isalpha() and x.prefix.islower() for x in train)


def test_raw_training_masks_all_but_one_target():
    example = load_foundation(ROOT / "k0_p0_train.jsonl", split="train")[0]
    x, y = foundation_batch((example,), 16, torch.device("cpu"))
    assert x.shape == y.shape
    assert int((y != -100).sum()) == 1
    assert int(y[0, -1]) == ord(example.expected_next)
    with pytest.raises(ValueError, match="context"):
        foundation_batch((example,), 1, torch.device("cpu"))


def test_foundation_trains_candidate_and_reports_copy_control(tmp_path: Path):
    torch.set_num_threads(1)
    output = tmp_path / "foundation"
    report = train_foundation(FoundationOptions(
        train_file=ROOT / "k0_p0_train.jsonl",
        val_file=ROOT / "k0_p0_validation.jsonl",
        output_dir=output, steps=2, eval_every=1, batch_size=3,
        d_model=16, n_heads=2, n_layers=1, context_size=16,
    ))
    assert report["status"] == "candidate_only_not_graduated"
    assert report["stage"] == "K0.P0"
    assert report["steps"] == 2
    assert report["last_symbol_copy_baseline"] == 1.0
    assert report["example_presentations"] == 6
    assert (output / "foundation-report.json").is_file()
    state = load_checkpoint(output / "candidate.pt")
    assert state["academy"]["accepted"] is False
    assert state["academy"]["lesson_id"] == "K0.P0"
    student = model_from_checkpoint(state, torch.device("cpu"))
    before = student.token_embedding.weight.detach().clone()
    evaluation = score_foundation(student, load_foundation(ROOT / "k0_p0_diagnostic.jsonl",
                                                          split="diagnostic"))
    assert evaluation["status"] == "public_development_only_not_pattern_mastery"
    assert evaluation["total"] == 26
    assert evaluation["copy_last_baseline_accuracy"] == 1.0
    assert torch.equal(before, student.token_embedding.weight.detach())
    with pytest.raises(ValueError, match="must be empty"):
        train_foundation(FoundationOptions(
            train_file=ROOT / "k0_p0_train.jsonl", val_file=ROOT / "k0_p0_validation.jsonl",
            output_dir=output, steps=1,
        ))


def test_later_pattern_stage_cannot_train_without_accepted_prerequisite(tmp_path: Path):
    with pytest.raises(ValueError, match="prerequisite"):
        train_foundation(FoundationOptions(
            train_file=ROOT / "k0_p0_train.jsonl", val_file=ROOT / "k0_p0_validation.jsonl",
            output_dir=tmp_path / "wrong-stage", stage="K0.P1", steps=1,
        ))
def test_foundation_loader_rejects_bad_oracle_and_wrong_stage(tmp_path: Path):
    import json
    original = load_foundation(ROOT / "k0_p0_train.jsonl", split="train")[0]
    record = dict(original.__dict__)
    path = tmp_path / "invalid.jsonl"
    record["expected_next"] = "z" if original.expected_next != "z" else "a"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="oracle"):
        load_foundation(path, split="train")
    record["expected_next"] = original.expected_next
    record["stage"] = "K0.P3"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stage or split"):
        load_foundation(path, split="train")
    record["stage"] = "K0.P0"
    record["source"] = "unknown_unverified"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stage or split"):
        load_foundation(path, split="train")


def test_foundation_rejects_overlapping_raw_input(tmp_path: Path):
    import json
    from mentra.data.corpus import FoundationExample

    original = load_foundation(ROOT / "k0_p0_train.jsonl", split="train")[0]
    future = FoundationExample(
        "different-id", original.stage, "validation", original.pattern_family,
        original.prefix, original.expected_next, original.source
    )
    with pytest.raises(ValueError, match="leakage"):
        reject_foundation_overlap((original,), (future,))
