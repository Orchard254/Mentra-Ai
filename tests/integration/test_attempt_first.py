"""Real native CPU gradients, two lessons, rejection and exact recovery."""
import json
from pathlib import Path

import pytest
import torch

from mentra.artifacts.language import load
from mentra.curriculum.progression import read_ledger
from mentra.data.exercise_fixtures import write_fixtures
from mentra.data.inventory import inventory
from mentra.orchestration.demonstration import demo, compare
from mentra.orchestration.runner import run_lesson
from mentra.training.exercises import checkpoint_for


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
    first_state = load(checkpoint_for(tmp_path / "full/training"))
    second_state = load(checkpoint_for(tmp_path / "resume/training"))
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
    for seed in (3, 4):
        a = next(x for x in result["individual_results"]
                 if x["seed"] == seed and x["method"] == "attempt-first")["lessons"][0]
        b = next(x for x in result["individual_results"]
                 if x["seed"] == seed and x["method"] == "teach-first")["lessons"][0]
        ac, bc = a["training"]["costs"], b["training"]["costs"]
        assert ac["new_labels"] == bc["new_labels"]
        assert ac["updates"] == bc["updates"]
        assert ac["guided_new_examples"] < bc["guided_new_examples"]
        assert ac["independent_new_examples"] > bc["independent_new_examples"]
        assert (ac["guided_new_examples"] + ac["independent_new_examples"]
                == bc["guided_new_examples"] + bc["independent_new_examples"])


def test_retention_alone_rejects_and_optimizer_continuation_works(tmp_path):
    torch.set_num_threads(1)
    a, b, _ = write_fixtures(tmp_path / "fixtures")
    ledger_path = tmp_path / "ledger/ledger.json"
    parent = run_lesson(a, tmp_path / "a", ledger_path, experiment=True)
    obj = json.loads(b.read_text())
    obj["training"]["optimizer_policy"] = "continue"
    obj["graduation"]["retention"] = 1.0
    b.write_text(json.dumps(obj))
    result = run_lesson(b, tmp_path / "b", ledger_path, experiment=True)
    assert result["decision"]["status"] == "rejected"
    assert result["decision"]["reasons"] == ["retention failed: copy"]
    assert read_ledger(ledger_path)["safe_checkpoint"] == parent["candidate"]
    state = load(result["candidate"]["path"])
    assert state["optimizer_steps"] == 4
    assert state["initial_weights_sha256"] == parent["candidate"]["weights_sha256"]
    # Same protected answers cannot be used to tune another candidate.
    with pytest.raises(ValueError, match="examination already consumed"):
        run_lesson(b, tmp_path / "retry", ledger_path, experiment=True)


def test_crash_after_decision_recovers_without_duplicate_acceptance(tmp_path):
    torch.set_num_threads(1)
    a, _, _ = write_fixtures(tmp_path / "fixtures")
    ledger = tmp_path / "ledger/ledger.json"
    report = run_lesson(a, tmp_path / "run", ledger, experiment=True)
    (tmp_path / "run/report.json").unlink()
    recovered = run_lesson(a, tmp_path / "run", ledger, experiment=True, resume=True)
    assert recovered == report
    assert len(read_ledger(ledger)["history"]) == 1


def test_experimental_root_cannot_grant_official_graduation(tmp_path):
    a, _, _ = write_fixtures(tmp_path / "fixtures")
    value = json.loads(a.read_text())
    value["engineering_only"] = False
    a.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="experimental roots cannot grant"):
        run_lesson(a, tmp_path / "a", tmp_path / "ledger/ledger.json", experiment=True)


def test_orphan_checkpoint_and_stale_native_lock_do_not_block_recovery(tmp_path):
    torch.set_num_threads(1)
    a, _, _ = write_fixtures(tmp_path / "fixtures")
    out, ledger = tmp_path / "run", tmp_path / "ledger/ledger.json"
    run_lesson(a, out, ledger, experiment=True, stop_after=1)
    # Simulate process death while native save held its per-directory lock,
    # including an incomplete orphan of the next step. Neither is published.
    folder = out / "training/snapshots/orphan"
    folder.mkdir()
    (folder / ".checkpoint-write-lock").write_text("stale")
    (folder / "step-00000002.pt").write_bytes(b"incomplete")
    recovered = run_lesson(a, out, ledger, experiment=True, resume=True)
    assert recovered["decision"]["status"] == "accepted_engineering"
    assert Path(recovered["candidate"]["path"]).parent != folder
