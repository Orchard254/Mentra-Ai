"""Contrastive supervision must differ only in TRAIN input exposure, not targets."""
import importlib.util
from pathlib import Path
import random
import sys

import pytest

from mentra.tokenization.bpe import ByteBPE

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("mapping_comparison", SCRIPTS / "compare_academy_mappings.py")
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


def test_all_contrasts_verified_and_targets_unchanged():
    train, diagnostic, _ = comparison.dataset()
    practice = comparison.anchors(train)
    assert len(practice) == 60
    public = {r["problem"] for r in diagnostic}
    for row in practice:
        variations = [comparison.variant(row, v) for v in range(4)]
        assert len({r["problem"] for r in variations}) == 4
        assert {r["answer"] for r in variations} == {row["answer"]}
        assert not public & {r["problem"] for r in variations}
        for r in variations:
            a, av, b, bv, q = comparison.mapping(r["problem"])
            assert {a: av, b: bv}[q] == r["answer"]
    with pytest.raises(ValueError, match="only TRAIN"):
        comparison.anchors(diagnostic)


def test_balanced_schedule_changes_exposure_but_preserves_token_targets():
    train, _, _ = comparison.dataset()
    practice = comparison.anchors(train)
    plan = comparison.schedule(60, 300, 8, 42)
    assert plan == comparison.schedule(60, 300, 8, 42)
    seen = {i: [] for i in range(60)}
    tokenizer = ByteBPE((), (("fixture", "digest"),))
    for batch in plan:
        assert len(batch) == 8
        for index, v in batch:
            seen[index].append(v)
            _, a = comparison.supervised(comparison.variant(practice[index], 0), tokenizer, 1024)
            _, b = comparison.supervised(comparison.variant(practice[index], v), tokenizer, 1024)
            assert a[a != 0].tolist() == b[b != 0].tolist()
    assert all(values.count(v) == 10 for values in seen.values() for v in range(4))


def test_replay_quota_exact_and_matched():
    train, _, _ = comparison.dataset()
    tokenizer = ByteBPE((), (("fixture", "digest"),))
    rows = [comparison.supervised(r, tokenizer, 1024) for r in train]
    rng_a, rng_b = random.Random(42), random.Random(42)
    new = old = 0
    for _ in range(30):
        new += 17
        a = comparison.replay_batch(rows, rng_a, new, old)
        b = comparison.replay_batch(rows, rng_b, new, old)
        assert [y.tolist() for _, y in a] == [y.tolist() for _, y in b]
        old += sum(int((y != 0).sum()) for _, y in a)
        assert old == comparison.math.ceil(new * .15 / .85)
        assert old / (old + new) >= .15


def test_pair_verifier_rejects_hidden_budget_or_target_mismatch():
    a = {"initial_weights_sha256": "weights", "tokenizer_sha256": "frozen",
         "optimizer": "reset", "updates": 1, "new_labels": 5, "replay_labels": 1,
         "new_examples": 2,
         "history": [{"step": 1, "labels": 6, "new_labels": 5, "replay_labels": 1,
                      "target_hash": "targets", "replay_hash": "old"}]}
    assert comparison.paired_checks(a, a)["matched_per_step_targets_updates_and_replay"]
    with pytest.raises(ValueError, match="unmatched comparison"):
        comparison.paired_checks(a, {**a, "new_labels": 7})
    with pytest.raises(ValueError, match="per-update"):
        comparison.paired_checks(a, {**a, "history": [{**a["history"][0], "target_hash": "other"}]})


def test_native_paired_updates_restore_and_preserve_parent(tmp_path):
    from mentra.training.session import Session

    tokenizer = ByteBPE((), (("fixture", "digest"),))
    options = comparison.LanguageOptions(
        experiment=True, device="cpu", sequence_length=1024,
        model={"profile": "experiment", "vocab_size": 260, "context_size": 1024,
               "n_layers": 1, "d_model": 32, "n_heads": 2, "intermediate": 64})
    session = Session(options, tokenizer)
    parent = comparison.save(session.snapshot(step=0, history=[], sources={}), tmp_path / "root")
    sha = comparison.file_sha256(parent)
    origin = comparison.load(parent, expected_sha256=sha)
    origin.update(_verified_path=str(parent), _verified_sha256=sha)
    train = [{"id": "source", "split": "train",
              "problem": "Map A=R, B=S. Output for A?", "answer": "R"}]
    practice = comparison.anchors(train)
    diagnostic = [{"id": "d1", "split": "public_diagnostic", "pair": "d",
                   "problem": "Map X=R, Y=S. Output for X?", "answer": "R"},
                  {"id": "d2", "split": "public_diagnostic", "pair": "d",
                   "problem": "Map X=R, Y=S. Output for Y?", "answer": "S"}]
    plan = comparison.schedule(2, 4, 2, 42)
    reports = [comparison.train_arm(method, origin, tokenizer, train, practice,
                                    diagnostic, plan, tmp_path / method,
                                    seed=42, max_seconds=60)
               for method in ("repetition", "contrastive")]
    assert comparison.paired_checks(*reports)["matched_per_step_targets_updates_and_replay"]
    assert reports[0]["weights_sha256"] != reports[1]["weights_sha256"]
    for report in reports:
        state = comparison.load(report["checkpoint"], expected_sha256=report["checkpoint_sha256"])
        assert state["weights_sha256"] != origin["weights_sha256"]
        assert state["parent"]["sha256"] == sha
        assert report["replay_labels"] / (report["replay_labels"] + report["new_labels"]) >= .15
    assert comparison.file_sha256(parent) == sha
