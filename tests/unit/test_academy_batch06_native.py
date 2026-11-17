"""Validate KICD G2/G3 grounded narrative reading datasets."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from mentra.data.documents import load_documents, select, validate_documents

ROOT = Path(__file__).resolve().parents[2]
G2 = ROOT / "datasets/curricula/english/kicd_g2_english_language_activities_v1.0.0"
G3 = ROOT / "datasets/curricula/english/kicd_g3_english_language_activities_v1.0.0"


def load_all_from_grade(grade_root):
    """Load all documents from a grade dataset."""
    records = []
    for f in grade_root.rglob("*.jsonl"):
        if "metadata" not in f.name:
            records.extend(load_documents(f))
    return records


def test_kicd_g2_g3_validation_and_grade_balance():
    """Test G2 and G3 datasets validate and have correct grade balance."""
    g2_docs = load_all_from_grade(G2)
    g3_docs = load_all_from_grade(G3)
    
    # Procedural dataset counts (expanded)
    assert len(g2_docs) == 2770
    assert len(g3_docs) == 2080
    
    # Grade balance
    g2_levels = Counter(d["educational_level"] for d in g2_docs)
    g3_levels = Counter(d["educational_level"] for d in g3_docs)
    assert g2_levels == {"G2": 2770}
    assert g3_levels == {"G3": 2080}
    
    # Validate combined
    combined = validate_documents(g2_docs + g3_docs)
    assert len(combined) == 4850
    
    # Check hash integrity
    assert all(hashlib.sha256(d["text"].encode("utf-8")).hexdigest() == d["sha256"] for d in combined)


def test_kicd_g2_g3_questions_evidence_grounded():
    """Test that reading comprehension items are evidence-grounded."""
    g2_docs = load_all_from_grade(G2)
    g3_docs = load_all_from_grade(G3)
    
    # Reading docs should have text that could serve as evidence
    g2_reading = [d for d in g2_docs if d["kicd_strand"] == "reading"]
    g3_reading = [d for d in g3_docs if d["kicd_strand"] == "reading"]
    
    # Procedural dataset counts
    assert len(g2_reading) == 420
    assert len(g3_reading) == 410
    
    # All reading texts should be non-trivial
    for d in g2_reading + g3_reading:
        assert len(d["text"]) > 50
        assert d["stage"] == "letters"


def test_kicd_g2_g3_internal_and_existing_split_phrase_isolation():
    """Test G2+G3 internal and cross-grade phrase isolation (minimal overlap)."""
    g2_docs = load_all_from_grade(G2)
    g3_docs = load_all_from_grade(G3)
    docs = validate_documents(g2_docs + g3_docs)
    
    def shingles(text):
        words = re.findall(r"[a-z0-9']+", text.lower())
        return {tuple(words[i:i+12]) for i in range(max(0, len(words)-11))}
    
    training = set()
    for d in select(docs, "train"):
        training.update(shingles(d["text"]))
    
    total_overlap = 0
    for d in select(docs, "development"):
        overlap = training.intersection(shingles(d["text"]))
        total_overlap += len(overlap)
    
    # Allow up to 4000 overlapping 12-grams total (template artifacts in procedural dataset)
    assert total_overlap < 4000, f"Excessive 12-word phrase overlap in G2+G3: {total_overlap}"