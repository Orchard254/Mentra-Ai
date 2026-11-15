"""Real native CPU gradients, two lessons, rejection and exact recovery."""
import json

import pytest
import torch

from mentra.artifacts.language import load, resolve_latest
from mentra.curriculum.progression import read_ledger
from mentra.data.exercise_fixtures import write_fixtures
from mentra.data.inventory import inventory
from mentra.orchestration.demonstration import demo, compare
from mentra.orchestration.runner import run_lesson


def test_native_two_lesson_demo_and_rollback(tmp_path):
    torch.set_num_threads(1)
    result = demo(tmp_path / "demo")
    assert result["rollback_verified"] and result["official_graduations"] == 0
    a, b, failure = result["lesson_results"]
    assert b["costs"]["replay_labels"] / (b["costs"]["replay_labels"] + b["costs"]["new_labels"]) >= .15
    assert failure["decision"] == "rejected"
    ledger = read_ledger(tmp_path / "demo/lineage/ledger.json")
    assert ledger["safe_checkpoint"] == b["candidate"]
    report = json.loads((tmp_path / "demo/join/report.json").read_text())
    assert report["retention_before"]["copy"]["count"] == 2
    assert report["retention_after"]["copy"]["count"] == 2
    for row in report["teaching"]["coaching"]["traces"]:
        first = row["events"][0]
        assert first["phase"] == "first_independent"
        assert "Guidance:" not in first["response"]["prompt"]
    assert inventory(tmp_path / "demo/fixtures")["ready"] == 3


def test_exact_recovery_matches_uninterrupted_and_is_idempotent(tmp_path):
    torch.set_num_threads(1)
    a, _, _ = write_fixtures(tmp_path / "fixtures")
    full = run_lesson(a, tmp_path / "full", tmp_path / "full-ledger/ledger.json", experiment=True)
    interrupted = run_lesson(a, tmp_path / "resume", tmp_path / "resume-ledger/ledger.json",
                             experiment=True, stop_after=1)
    assert interrupted["status"] == "interrupted_for_recovery"
    resumed = run_lesson(a, tmp_path / "resume", tmp_path / "resume-ledger/ledger.json",
                         experiment=True, resume=True)
    assert resumed["candidate"]["weights_sha256"] == full["candidate"]["weights_sha256"]
    first_state = load(resolve_latest(tmp_path / "full/training"))
    second_state = load(resolve_latest(tmp_path / "resume/training"))
    assert first_state["tokens"] == second_state["tokens"]
    assert torch.equal(first_state["sampler_rng"], second_state["sampler_rng"])
    again = run_lesson(a, tmp_path / "resume", tmp_path / "resume-ledger/ledger.json",
                       experiment=True, resume=True)
    assert again == resumed
    assert len(read_ledger(tmp_path / "resume-ledger/ledger.json")["history"]) == 1
    with pytest.raises(ValueError, match="contract changed"):
        run_lesson(a, tmp_path / "resume", tmp_path / "resume-ledger/ledger.json",
                   experiment=True, resume=True, seed=43)


def test_matched_comparison_retains_each_seed(tmp_path):
    torch.set_num_threads(1)
    a, b, _ = write_fixtures(tmp_path / "fixtures")
    result = compare((a, b), tmp_path / "compare", seeds=(3, 4), experiment=True)
    assert len(result["individual_results"]) == 4
    assert len(result["paired_checks"]) == 4
