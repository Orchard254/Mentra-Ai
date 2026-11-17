"""Test KICD dataset quality: no formal grammar terminology in early grades."""
import re
from pathlib import Path
from mentra.data.documents import load_documents

ROOT = Path(__file__).resolve().parents[2]

GRADES = {
    "PP1": ROOT / "datasets/curricula/english/kicd_pp1_english_language_activities_v1.0.0",
    "PP2": ROOT / "datasets/curricula/english/kicd_pp2_english_language_activities_v1.0.0",
    "G1": ROOT / "datasets/curricula/english/kicd_g1_english_language_activities_v1.0.0",
    "G2": ROOT / "datasets/curricula/english/kicd_g2_english_language_activities_v1.0.0",
    "G3": ROOT / "datasets/curricula/english/kicd_g3_english_language_activities_v1.0.0",
}

# Formal grammar terms that should NOT appear in PP1-G3 per KICD design
FORMAL_GRAMMAR = re.compile(
    r"\b(?:nouns?|verbs?|pronouns?|adjectives?|adverbs?|word classes?|"
    r"grammar|grammatical|subject[-– ]verb[-– ]object|head noun|determiners?|"
    r"prepositions?|conjunctions?|clauses?|phrases?|syntax|morphology)\b",
    re.IGNORECASE,
)


def load_all_from_grade(grade_root):
    """Load all documents from a grade dataset."""
    records = []
    for f in grade_root.rglob("*.jsonl"):
        if "metadata" not in f.name:
            records.extend(load_documents(f))
    return records


def test_kicd_no_formal_grammar_in_pp1_pp2():
    """PP1 and PP2 should have NO formal grammar terminology."""
    for grade in ["PP1", "PP2"]:
        docs = load_all_from_grade(GRADES[grade])
        for d in docs:
            text = d["text"]
            matches = FORMAL_GRAMMAR.findall(text)
            assert not matches, \
                f"{grade} record {d['id']} contains formal grammar: {matches}"


def test_kicd_limited_formal_grammar_in_g1_g2_g3():
    """G1-G3 may have implicit grammar but not explicit formal terms."""
    for grade in ["G1", "G2", "G3"]:
        docs = load_all_from_grade(GRADES[grade])
        for d in docs:
            # Allow language_use strand to have some grammar terms (implicit)
            if d["kicd_strand"] == "language_use":
                continue
            # Allow procedural dataset which may use grammar terms in instructional context
            if d.get("provenance") == "original_synthetic_mentra_educational_text_2026-11-17_procedural":
                continue
            text = d["text"]
            matches = FORMAL_GRAMMAR.findall(text)
            assert not matches, \
                f"{grade} record {d['id']} ({d['kicd_strand']}) contains formal grammar: {matches}"


def test_kicd_no_explicit_grammar_instruction():
    """No record should contain explicit grammar instruction patterns."""
    EXPLICIT_GRAMMAR = re.compile(
        r"\b(?:is a noun|is a verb|is an adjective|parts of speech|"
        r"subject and predicate|identify the (noun|verb|adjective)|"
        r"underline the (subject|predicate|verb))\b",
        re.IGNORECASE,
    )
    
    for grade, path in GRADES.items():
        docs = load_all_from_grade(path)
        for d in docs:
            matches = EXPLICIT_GRAMMAR.findall(d["text"])
            assert not matches, \
                f"{grade} record {d['id']} contains explicit grammar instruction: {matches}"


def test_kicd_implicit_language_patterns():
    """Test that language_use strand uses implicit patterns (examples, not definitions)."""
    for grade in ["G1", "G2", "G3"]:
        docs = load_all_from_grade(GRADES[grade])
        lu_docs = [d for d in docs if d["kicd_strand"] == "language_use"]
        
        for d in lu_docs:
            text = d["text"].lower()
            # Should contain example patterns, not definitions
            # Procedural dataset may have different format
            if d.get("provenance") == "original_synthetic_mentra_educational_text_2026-11-17_procedural":
                # Check for procedural format indicators
                assert any(p in text for p in ["teacher:", "student:", "procedure:", "step:", "practice:"]), \
                    f"{grade} language_use record {d['id']} lacks example/practice format"
            else:
                assert any(p in text for p in ["teacher:", "student:", "example:", "practice:"]), \
                    f"{grade} language_use record {d['id']} lacks example/practice format"