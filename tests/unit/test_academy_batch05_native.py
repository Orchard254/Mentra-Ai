"""Validate KICD G1/G2/G3 contextual reading datasets."""
import hashlib
import json
import re
from pathlib import Path
from mentra.data.documents import load_documents, select

ROOT = Path(__file__).resolve().parents[2]
G1 = ROOT / "datasets/curricula/english/kicd_g1_english_language_activities_v1.0.0"
G2 = ROOT / "datasets/curricula/english/kicd_g2_english_language_activities_v1.0.0"
G3 = ROOT / "datasets/curricula/english/kicd_g3_english_language_activities_v1.0.0"


def load_all_from_grade(grade_root):
    """Load all documents from a grade dataset."""
    records = []
    for f in grade_root.rglob("*.jsonl"):
        if "metadata" not in f.name:
            records.extend(load_documents(f))
    return records


def test_kicd_g1_loads_and_validates():
    """Test G1 dataset loads and validates correctly."""
    docs = load_all_from_grade(G1)
    assert len(docs) == 1796
    train = [d for d in docs if d["split"] == "train"]
    dev = [d for d in docs if d["split"] == "development"]
    assert len(train) == 1364
    assert len(dev) == 432
    assert all(d["educational_level"] == "G1" for d in docs)
    assert all(hashlib.sha256(d["text"].encode("utf-8")).hexdigest() == d["sha256"] for d in docs)


def test_kicd_g1_reading_substrands():
    """Test G1 reading sub-strands are present."""
    docs = load_all_from_grade(G1)
    reading_docs = [d for d in docs if d["kicd_strand"] == "reading"]
    
    sub_strands = set(d["sub_strand"] for d in reading_docs)
    expected = {"2.1", "2.2", "2.3", "2.4"}
    assert expected.issubset(sub_strands)


def test_kicd_g1_language_use_substrands():
    """Test G1 language_use sub-strands are present."""
    docs = load_all_from_grade(G1)
    lu_docs = [d for d in docs if d["kicd_strand"] == "language_use"]
    
    sub_strands = set(d["sub_strand"] for d in lu_docs)
    expected = {"3.1", "3.2", "3.3"}
    assert expected.issubset(sub_strands)


def test_kicd_g1_writing_substrands():
    """Test G1 writing sub-strands are present."""
    docs = load_all_from_grade(G1)
    writing_docs = [d for d in docs if d["kicd_strand"] == "writing"]
    
    sub_strands = set(d["sub_strand"] for d in writing_docs)
    expected = {"4.1", "4.2", "4.3", "4.4", "4.5"}
    assert expected.issubset(sub_strands)


def test_kicd_g1_listening_speaking():
    """Test G1 listening_speaking has required content."""
    docs = load_all_from_grade(G1)
    ls_docs = [d for d in docs if d["kicd_strand"] == "listening_speaking"]
    assert len(ls_docs) == 780
    assert all(d["sub_strand"] == "1.1" for d in ls_docs)


def test_kicd_g1_theme_coverage():
    """Test G1 covers all 7 themes."""
    docs = load_all_from_grade(G1)
    themes = set(d["theme"] for d in docs)
    expected = {"Greetings", "School", "Family", "Home", "Time", "Weather and our Environment", "Hygiene", "All themes"}
    assert expected.issubset(themes), f"Missing themes: {expected - themes}"


def test_kicd_g1_train_dev_isolation():
    """Test G1 train/dev phrase isolation (minimal overlap allowed)."""
    docs = load_all_from_grade(G1)
    from mentra.data.documents import select, validate_documents
    import re
    
    def shingles(s):
        w = re.findall(r"[\w']+", s.casefold())
        return {tuple(w[i:i+12]) for i in range(len(w)-11)}
    
    validated = validate_documents(docs)
    train_phrases = set()
    for x in select(validated, "train"):
        train_phrases.update(shingles(x["text"]))
    
    total_overlap = 0
    for x in select(validated, "development"):
        overlap = train_phrases.intersection(shingles(x["text"]))
        total_overlap += len(overlap)
    
    # Allow up to 1000 overlapping 12-grams total (template artifacts across 7 themes in procedural dataset)
    assert total_overlap < 1000, f"Excessive 12-word phrase overlap in G1: {total_overlap}"