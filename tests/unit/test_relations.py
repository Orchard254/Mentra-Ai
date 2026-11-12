"""Native SAME/DIFFERENT research tests; never substitute for a sealed exam."""
from dataclasses import replace
from pathlib import Path
import json

import pytest
import torch

from mentra.artifacts.checkpoints import file_sha256, load_checkpoint, model_from_checkpoint
from mentra.data.corpus import load_relations, reject_relation_overlap
from mentra.training.foundation import FoundationOptions, train_foundation
from mentra.training.relations import RelationOptions, relation_batch, score_relations, train_relations

ROOT = Path(__file__).resolve().parents[2] / "datasets/academy/foundation"


def test_relation_data_has_separated_cohorts_and_correct_balanced_answers():
    train = load_relations(ROOT / "k0_p1_train.jsonl", split="train")
    val = load_relations(ROOT / "k0_p1_validation.jsonl", split="validation")
    diag = load_relations(ROOT / "k0_p1_diagnostic.jsonl", split="diagnostic")
    assert (len(train), len(val), len(diag)) == (32, 8, 28)
    assert (sum(x.expected_next == "1" for x in train),
            sum(x.expected_next == "1" for x in val)) == (16, 4)
    assert len({x.prefix for x in train + val + diag}) == 68
    assert {x.left for x in train} == set("abcdefghijklmnop")
    assert {x.left for x in val} == set("qrst")
    assert {x.left for x in diag if x.cohort == "lesson_heldout_symbols"} == set("uvwxyz")
    reject_relation_overlap(train, val)
    reject_relation_overlap(train, diag)
    reject_relation_overlap(val, diag)


def test_relation_batch_supervises_only_one_decision_token():
    ex = load_relations(ROOT / "k0_p1_train.jsonl", split="train")[0]
    x, y = relation_batch((ex,), 16, torch.device("cpu"))
    assert x.shape == y.shape
    assert int((y != -100).sum()) == 1
    assert int(y[0, -1]) == ord(ex.expected_next)
    with pytest.raises(ValueError, match="context"):
        relation_batch((ex,), 2, torch.device("cpu"))


def test_relation_loader_fails_closed_on_wrong_class_or_foreign_cohort(tmp_path: Path):
    ex = load_relations(ROOT / "k0_p1_train.jsonl", split="train")[0]
    item = dict(ex.__dict__)
    path = tmp_path / "relation.jsonl"
    item["expected_next"] = "0" if ex.expected_next == "1" else "1"
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="oracle"):
        load_relations(path, split="train")
    item["expected_next"] = ex.expected_next
    item["cohort"] = "sealed"
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="oracle"):
        load_relations(path, split="train")


def test_unaccepted_p0_to_p1_continues_neural_weights_as_research_only(tmp_path: Path):
    torch.set_num_threads(1)
    p0out = tmp_path / "p0"
    train_foundation(FoundationOptions(
        train_file=ROOT / "k0_p0_train.jsonl",
        val_file=ROOT / "k0_p0_validation.jsonl",
        output_dir=p0out, steps=2, eval_every=1, batch_size=2,
        d_model=16, n_layers=1, n_heads=2, context_size=16
    ))
    parent = p0out / "candidate.pt"
    opts = RelationOptions(
        train_file=ROOT / "k0_p1_train.jsonl",
        val_file=ROOT / "k0_p1_validation.jsonl",
        p0_diagnostic=ROOT / "k0_p0_diagnostic.jsonl",
        parent_checkpoint=parent,
        output_dir=tmp_path / "p1",
        steps=3, eval_every=1, batch_size=2, research_only=True,
    )
    report = train_relations(opts)
    assert report["status"] == "research_candidate_not_accepted"
    assert report["parent_sha256"] == file_sha256(parent)
    assert report["example_presentations"] == 6
    assert 0 <= report["p0_retention_before"] <= 1
    assert 0 <= report["p0_retention_after"] <= 1
    checkpoint = load_checkpoint(opts.output_dir / "candidate.pt")
    assert checkpoint["academy"]["accepted"] is False
    assert checkpoint["academy"]["research_only"] is True
    assert checkpoint["academy"]["parent_sha256"] == file_sha256(parent)
    assert checkpoint["config"] == load_checkpoint(parent)["config"]
    assert (opts.output_dir / "relation-report.json").is_file()
    student = model_from_checkpoint(checkpoint, torch.device("cpu"))
    score = score_relations(student, load_relations(
        ROOT / "k0_p1_diagnostic.jsonl", split="diagnostic"
    ))
    assert score["total"] == 28
    assert score["constant_zero_baseline_accuracy"] == 22 / 28
    assert set(score["per_class"]) == {"0", "1"}
    assert set(score["per_cohort"]) == {
        "lesson_heldout_symbols", "new_combinations_of_train_symbols"
    }
    assert 0 <= score["balanced_accuracy"] <= 1
    with pytest.raises(ValueError, match="prerequisite"):
        train_relations(replace(opts, output_dir=tmp_path / "blocked", research_only=False))
    assert not (tmp_path / "blocked").exists()
