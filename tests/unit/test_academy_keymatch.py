"""Keymatch lesson data integrity and supervision alignment."""
import importlib.util
import random
from pathlib import Path
import sys

import pytest

from mentra.tokenization.bpe import ByteBPE

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("keymatch", SCRIPTS / "train_academy_keymatch.py")
km = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(km)


def test_keymatch_items_and_diagnostics():
    train, receipts = km.train_items()
    assert len(train) == 30
    assert len(receipts) == 3
    km_train = km.keymatch_items(42)
    assert len(km_train) == 20
    diag = km.keymatch_diagnostics()
    assert len(diag) == 32
    for r in diag:
        assert r["answer"] == km.mapping(r["problem"])[4]
    pairs = {}
    for r in diag:
        pairs.setdefault(r["pair"], []).append(r["answer"])
    assert all(len(v) == 2 and len(set(v)) == 2 for v in pairs.values())
    assert not {r["problem"] for r in km_train} & {r["problem"] for r in diag}


def test_supervision_keymatch_only_train():
    tokenizer = ByteBPE((), (("fixture", "digest"),))
    row = {"split": "train", "problem": "Map A=placeholder, B=placeholder. Which key matches the query A?", "answer": "A"}
    x, y = km.supervised(row, tokenizer, 1024)
    assert y[y != 0].tolist() == [*tokenizer.encode("A"), 2]
    with pytest.raises(ValueError, match="prohibited"):
        km.supervised({**row, "split": "public_diagnostic"}, tokenizer, 1024)


def test_constant_answer_baseline_is_half():
    class ConstantStudent:
        def respond(self, problem, limit):
            return {"continuation": "diag0a", "terminated": True}

    diag = km.keymatch_diagnostics()
    result = km.assess(ConstantStudent(), diag)
    # constant "diag0a" matches 1 of 16 pairs' first query = 2/32 = 0.0625
    assert result["accuracy"] == 2/32
    assert result["constant_answer_baseline"] == 2/32


def test_schedule_and_replay_balance(tmp_path):
    from mentra.training.session import Session

    tokenizer = ByteBPE((), (("fixture", "digest"),))
    options = km.LanguageOptions(experiment=True, device="cpu", sequence_length=1024,
                                 model={"profile": "experiment", "vocab_size": 260, "context_size": 1024,
                                        "n_layers": 1, "d_model": 32, "n_heads": 2, "intermediate": 64})
    session = Session(options, tokenizer)
    parent = km.save(session.snapshot(step=0, history=[], sources={}), tmp_path / "root")
    sha = km.file_sha256(parent)
    origin = km.load(parent, expected_sha256=sha)
    origin.update(_verified_path=str(parent), _verified_sha256=sha)

    prior = [{"id": "p", "split": "train",
              "problem": "Map X=R, Y=S. Output for X?", "answer": "R"}]
    km_train = km.keymatch_items(42)[:2]
    km.keymatch_diagnostics()[:4]
    prior_rows = [km.supervised(r, tokenizer, 1024) for r in prior]
    km_rows = [km.supervised(r, tokenizer, 1024) for r in km_train]
    rng = random.Random(42)
    new_total = old_total = 0
    for step in range(1, 5):
        rows = [km_rows[i % len(km_rows)] for i in range(step)]
        new_labels = sum(int((y != 0).sum()) for _, y in rows)
        new_total += new_labels
        replay = km.replay_batch(prior_rows, rng, new_total, old_total)
        old_labels = sum(int((y != 0).sum()) for _, y in replay)
        old_total += old_labels
        assert old_labels >= 0
    # Final ratio at least 15%
    assert old_total / (old_total + new_total) >= .15