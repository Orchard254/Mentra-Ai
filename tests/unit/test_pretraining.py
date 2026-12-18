"""V5 importer contract: pinned archive, declared splits and no auxiliary leakage."""
import hashlib
from pathlib import Path

import pytest

from mentra.data.pretraining import V5_ARCHIVE_SHA256, load_english_v5_archive


def test_v5_main_stream_splits_and_hashes():
    archive = Path("pretraining/english_v5/english_pretraining_corpus_v5.zip")
    records = load_english_v5_archive(archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == V5_ARCHIVE_SHA256
    assert len(records) == 248
    assert {split: sum(row["split"] == split for row in records)
            for split in ("train", "development", "sealed")} == {
                "train": 202, "development": 26, "sealed": 20}
    assert all(row["stage"] == "paragraphs" for row in records)
    assert all(row["license"] == "owner-authorized" and row["approved"] for row in records)
    assert all(row["consent"] for row in records)


def test_auxiliary_reasoning_is_not_imported():
    records = load_english_v5_archive(
        Path("pretraining/english_v5/english_pretraining_corpus_v5.zip")
    )
    assert len(records) == 248
    assert all(row["id"].startswith("english-v5:") for row in records)


def test_wrong_archive_hash_is_rejected(tmp_path):
    path = tmp_path / "wrong.zip"
    path.write_bytes(b"not the V5 archive")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_english_v5_archive(path)
