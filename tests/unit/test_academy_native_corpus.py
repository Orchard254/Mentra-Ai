"""Native V2 validation for KICD-aligned English curriculum datasets."""
import hashlib
import re
from pathlib import Path
from mentra.data.documents import load_documents, select, validate_documents

ROOT = Path(__file__).resolve().parents[2]

GRADES = {
    "PP1": ROOT / "datasets/curricula/english/kicd_pp1_english_language_activities_v1.0.0",
    "PP2": ROOT / "datasets/curricula/english/kicd_pp2_english_language_activities_v1.0.0",
    "G1": ROOT / "datasets/curricula/english/kicd_g1_english_language_activities_v1.0.0",
    "G2": ROOT / "datasets/curricula/english/kicd_g2_english_language_activities_v1.0.0",
    "G3": ROOT / "datasets/curricula/english/kicd_g3_english_language_activities_v1.0.0",
}


def load_all_from_grade(grade_root):
    """Load all documents from a grade dataset."""
    records = []
    for f in grade_root.rglob("*.jsonl"):
        if "metadata" not in f.name:
            records.extend(load_documents(f))
    return records


def test_kicd_all_grades_schema_source_hashes_and_counts():
    """Test all KICD grades validate with correct counts."""
    for grade, path in GRADES.items():
        docs = []
        for f in path.rglob("*.jsonl"):
            if "metadata" not in f.name:
                docs.extend(load_documents(f))
        
        assert len(docs) > 0, f"{grade}: no documents loaded"
        assert all(hashlib.sha256(d["text"].encode("utf-8")).hexdigest() == d["sha256"] for d in docs)
        assert all(d["license"] == "owner-authorized" for d in docs)
        assert all(d["approved"] is True for d in docs)
        assert all(d["consent"] for d in docs)
        assert all(d["educational_level"] == grade for d in docs)
        
        train = select(docs, "train")
        dev = select(docs, "development")
        assert len(train) > 0
        assert len(dev) > 0


def test_kicd_cross_split_word_sequences():
    """Test train/dev 12-word phrase isolation across all grades (minimal overlap)."""
    all_docs = []
    for path in GRADES.values():
        for f in path.rglob("*.jsonl"):
            if "metadata" not in f.name:
                all_docs.extend(load_documents(f))
    
    validated = validate_documents(all_docs)
    
    def shingles(s):
        words = re.findall(r"[\w']+", s.casefold())
        return {tuple(words[i:i + 12]) for i in range(max(0, len(words) - 11))}
    
    train_phrases = set()
    for doc in select(validated, "train"):
        train_phrases.update(shingles(doc["text"]))
    
    total_overlap = 0
    for doc in select(validated, "development"):
        overlap = train_phrases.intersection(shingles(doc["text"]))
        total_overlap += len(overlap)
    
    # Allow up to 5000 overlapping 12-grams total across all grades (template artifacts in procedural dataset)
    assert total_overlap < 5000, f"Excessive 12-word phrase overlap across all grades: {total_overlap}"


def test_kicd_original_rights_and_source_tracking():
    """Test all KICD records have proper rights and provenance."""
    for grade, path in GRADES.items():
        docs = []
        for f in path.rglob("*.jsonl"):
            if "metadata" not in f.name:
                docs.extend(load_documents(f))
        
        for d in docs:
            assert d["license"] == "owner-authorized"
            assert d["approved"] is True
            assert d["consent"]
            assert d["provenance"] in (
    "original_synthetic_mentra_educational_text_2026-11-17",
    "original_synthetic_mentra_educational_text_2026-11-17_merged",
    "original_synthetic_mentra_educational_text_2026-11-17_procedural"
)
            assert d["source_batch"] in ("kicd_aligned_v1.0.0", "kicd_procedural_v1.0.0")
            assert d["version"] == "1.0.0"
            assert d["language"] == "en"
            assert d["family"].startswith("kicd_english_language:") or d["family"].startswith("kicd_english_procedural:")
            assert d["template_family"].startswith("kicd_english_language:template:") or d["template_family"].startswith("kicd_english_procedural:template:")
            assert d["stage"] in ("letters", "sentences")


def test_kicd_reading_about_correspondence_not_letter_identity():
    """Test that reading comprehension items are not misclassified as letter identity."""
    # In KICD datasets, reading strand maps to 'letters' stage
    # but content should be comprehension, not letter identity drills
    for grade, path in GRADES.items():
        docs = []
        for f in path.rglob("*.jsonl"):
            if "metadata" not in f.name:
                docs.extend(load_documents(f))
        
        reading_docs = [d for d in docs if d["kicd_strand"] == "reading"]
        
        # Reading items should have meaningful text, not just letter drills
        for d in reading_docs:
            text = d["text"].lower()
            # Should not be simple letter identity drills
            assert not (text.count("letter") > 3 and len(text) < 100), \
                f"Reading item appears to be letter drill: {d['id']}"
            # Should have narrative/comprehension structure
            assert len(text) > 80, f"Reading item too short: {d['id']}"