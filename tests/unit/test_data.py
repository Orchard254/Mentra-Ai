"""Unit gate: corpus identity and exact-line contamination."""
from pathlib import Path
import pytest
from mentra.data.corpus import load_corpus


def test_detect_cross_split_exact_text_leakage(tmp_path: Path):
    train = tmp_path / "train.txt"
    val = tmp_path / "val.txt"
    train.write_text("a long shared line of learning.\nUnique training material.\n", encoding="utf-8")
    val.write_text("a long shared line of learning.\nIndependent validation content.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="leakage"):
        load_corpus(train, val, 8)
