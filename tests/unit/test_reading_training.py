"""Read a real SQLite ledger into ORIGINAL native MentraLM training updates."""
from dataclasses import replace
import json

import pytest
import torch

from mentra.memory.continual import ReadingMemory, connect
from mentra.training.reading import (ReadingTrainOptions, _batch, read_examples,
                                     train_reading)

CATEGORIES = (
    "river bird that nests in wetlands",
    "mountain fox that lives in cliffs",
    "desert mouse that shelters in dunes",
    "forest cat that hides in branches",
)


def fixture(tmp_path, total=24):
    db = tmp_path / "memory.sqlite"
    reader = ReadingMemory(db)
    train_sources, val_sources = [], []
    for i in range(total):
        src = ("train" if i % 4 < 3 else "val") + f"-{i:03}"
        sentence = f"The critter{i:03} is a {CATEGORIES[i % len(CATEGORIES)]}."
        reader.read(sentence, src)
        (train_sources if i % 4 < 3 else val_sources).append(src)
    return ReadingTrainOptions(database=db, train_sources=tuple(train_sources),
                               val_sources=tuple(val_sources), output_dir=tmp_path / "candidate",
                               research_only=True, steps=5, batch_size=4, seed=17)


def test_mask_targets_come_from_raw_observation_not_hardcoded_labels(tmp_path):
    options = fixture(tmp_path)
    items, hashes, originals = read_examples(options.database, options.train_sources, 128)
    assert len(items) == 18 and len(hashes) == 18 and len(originals) == 18
    for item in items:
        assert "[MASK]" in item.prompt
        assert "MEM:" in item.prompt
        assert item.answer.strip().casefold() not in item.prompt.casefold()
    x, y = _batch(items[:2], 128)
    assert x.shape == y.shape and (y == -100).any() and (y >= 0).any()
    assert len(torch.unique(y[y >= 0])) > 2


def test_research_only_is_required_even_with_valid_sources(tmp_path):
    options = fixture(tmp_path)
    with pytest.raises(ValueError, match="research-only"):
        train_reading(replace(options, research_only=False))


def test_cannot_train_on_same_source_or_same_raw_text(tmp_path):
    options = fixture(tmp_path)
    with pytest.raises(ValueError, match="source IDs must not overlap"):
        train_reading(replace(options, val_sources=options.train_sources[:4]))
    with connect(options.database) as db:
        row = db.execute("SELECT original FROM documents WHERE source=?",
                         (options.train_sources[0],)).fetchone()
    ReadingMemory(options.database).read(row[0], "duplicated-val")
    with pytest.raises(ValueError, match="overlap"):
        train_reading(replace(options, val_sources=("duplicated-val",) + options.val_sources))


def test_tampered_source_refused_before_weight_updates(tmp_path):
    options = fixture(tmp_path)
    with connect(options.database) as db:
        db.execute("UPDATE observations SET raw='The fox is made of copper.' WHERE source=?",
                   (options.train_sources[0],))
    with pytest.raises(ValueError, match="source_integrity_failure"):
        train_reading(options)
    assert not options.output_dir.exists()


def test_native_weights_really_update_without_accepted_f1(tmp_path):
    options = fixture(tmp_path)
    report = train_reading(options)
    assert report["steps"] == 5
    assert report["native_weight_sha_before"] != report["native_weight_sha_after"]
    assert report["accepted_f1_accessed"] is False
    assert report["accepted_f1_retention_tested"] is False
    assert report["train_exercises"] == 18 and report["validation_exercises"] == 6
    assert torch.isfinite(torch.tensor(report["validation_loss_after"]))
    assert (options.output_dir / "scratch-reading-candidate.pt").is_file()
    state = torch.load(options.output_dir / "scratch-reading-candidate.pt", weights_only=True)
    assert state["schema"] == "mentra.reading-rehearsal.v1"
    assert isinstance(state["model"], dict)
    loaded = json.loads((options.output_dir / "report.json").read_text())
    assert loaded["disposition"] == "research_only_unaccepted_scratch_candidate"
    with pytest.raises(ValueError, match="must be empty"):
        train_reading(options)


def test_duplicate_document_hash_rejected_even_with_different_source_names(tmp_path):
    options = fixture(tmp_path)
    with connect(options.database) as db:
        data = db.execute("SELECT original FROM documents WHERE source=?",
                          (options.val_sources[0],)).fetchone()[0]
    ReadingMemory(options.database).read(data, "duplicate-training")
    with pytest.raises(ValueError, match="overlap"):
        train_reading(replace(options, train_sources=options.train_sources + ("duplicate-training",)))
