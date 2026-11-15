"""Second-pass candidate links must be explainable and never auto-promoted."""
import hashlib
import sqlite3

import pytest

from mentra.memory.continual import ReadingMemory, connect
from mentra.memory.patterns import PatternComparator


def _read(memory, *sources):
    for i, text in enumerate(sources):
        memory.read(text, f"src-{i}", purpose="inspect relations")


def _pair_types(result):
    return {x["kind"] for x in result["examples"]}


def test_active_and_passive_are_the_same_source_claim_not_verified_truth(tmp_path):
    db = tmp_path / "memory.sqlite"
    _read(ReadingMemory(db), "The cow eats grass.", "Grass is eaten by the cow.")
    result = PatternComparator(db).compare()
    assert result["counts_by_reason"] == {"same_source_claim": 1}
    item = result["examples"][0]
    assert item["state"] == "provisional_not_truth"
    assert {item["left"]["source"], item["right"]["source"]} == {"src-0", "src-1"}
    assert len(item["left"]["source_sha256"]) == 64


def test_shared_relation_object_not_identity(tmp_path):
    db = tmp_path / "memory.sqlite"
    _read(ReadingMemory(db), "The cow eats grass.", "The goat eats grass.")
    result = PatternComparator(db).compare()
    assert _pair_types(result) == {"shared_relation_object"}
    assert "identical" in result["examples"][0]["reason"].lower()


def test_negated_and_positive_assertions_remain_contradictory(tmp_path):
    db = tmp_path / "memory.sqlite"
    _read(ReadingMemory(db), "The cow eats grass.", "The cow does not eat grass.")
    result = PatternComparator(db).compare()
    assert result["counts_by_reason"] == {"contradiction": 1}
    assert result["examples"][0]["state"] == "provisional_not_truth"


def test_reversed_participants_are_not_equivalent(tmp_path):
    db = tmp_path / "memory.sqlite"
    _read(ReadingMemory(db), "The cow follows the goat.", "The goat follows the cow.")
    assert _pair_types(PatternComparator(db).compare()) == {"reversed_roles"}


def test_shared_animal_word_does_not_imply_class_membership(tmp_path):
    db = tmp_path / "memory.sqlite"
    _read(ReadingMemory(db), "The cow is an animal.", "The goat is near an animal poster.")
    result = PatternComparator(db).compare()
    assert "same_source_claim" not in _pair_types(result)
    assert "shared_relation_object" not in _pair_types(result)


def test_question_and_printed_claim_never_same_source_claim(tmp_path):
    db = tmp_path / "memory.sqlite"
    _read(ReadingMemory(db), "The cow is an animal.",
          'The poster says "the cow is an animal".',
          "Is the cow an animal?")
    result = PatternComparator(db).compare()
    assert "same_source_claim" not in _pair_types(result)
    assert all(item["kind"] == "lexical_overlap_uninterpreted" for item in result["examples"])


def test_capped_deterministic_and_read_only(tmp_path):
    db = tmp_path / "memory.sqlite"
    memory = ReadingMemory(db)
    _read(memory, "The cow eats grass. The goat eats grass.",
          "The horse eats grass. The zebra eats grass.")
    with connect(db) as cn:
        before = cn.execute("SELECT COUNT(*) FROM proposals").fetchone()[0]
    tool = PatternComparator(db)
    a = tool.compare(max_examples=2)
    b = tool.compare(max_examples=2)
    assert a == b
    assert a["candidate_pairs"] > 2
    assert len(a["examples"]) == 2 and a["examples_truncated"]
    with connect(db) as cn:
        after = cn.execute("SELECT COUNT(*) FROM proposals").fetchone()[0]
    assert before == after
    with pytest.raises(ValueError, match="too many"):
        tool.compare(max_observations=2)


def test_tampered_span_and_source_hash_fail_closed(tmp_path):
    db = tmp_path / "memory.sqlite"
    _read(ReadingMemory(db), "The cow eats grass.", "The goat eats grass.")
    with connect(db) as cn:
        cn.execute("UPDATE observations SET raw='The cow eats hay.' WHERE source='src-0'")
    with pytest.raises(ValueError, match="source_integrity_failure"):
        PatternComparator(db).compare()
    with connect(db) as cn:
        cn.execute("UPDATE observations SET raw='The cow eats grass.' WHERE source='src-0'")
        cn.execute("UPDATE documents SET original='The cow eats hay.' WHERE source='src-0'")
    with pytest.raises(ValueError, match="source_integrity_failure"):
        PatternComparator(db).compare()


def test_missing_data_and_parameter_errors(tmp_path):
    tool = PatternComparator(tmp_path / "none.sqlite")
    with pytest.raises(FileNotFoundError):
        tool.compare()
    with pytest.raises(ValueError):
        tool.compare(max_examples=0)
    with pytest.raises(ValueError):
        tool.compare(max_observations=500)


def test_temporary_notes_are_the_attention_gate(tmp_path):
    import json
    db = tmp_path / "notes.sqlite"
    _read(ReadingMemory(db), "The cow eats grass.", "Grass is eaten by the cow.")
    tool = PatternComparator(db)
    assert tool.compare()["counts_by_reason"]["same_source_claim"] == 1
    with connect(db) as cn:
        cn.execute("UPDATE notes SET recalled_tokens=? WHERE observation_id=1",
                   (json.dumps(["left", "only"]),))
        cn.execute("UPDATE notes SET recalled_tokens=? WHERE observation_id=2",
                   (json.dumps(["right", "only"]),))
    # Original sources still express the same claim. Disconnected note sketches
    # cause no candidate: candidate formation genuinely depends on pass one.
    new = tool.compare()
    assert new["attention_pairs"] == 1  # Both sketches share the word 'only'.
    assert new["counts_by_reason"]["same_source_claim"] == 1
    with connect(db) as cn:
        cn.execute("UPDATE notes SET recalled_tokens=? WHERE observation_id=2",
                   (json.dumps(["other", "word"]),))
    assert tool.compare()["attention_pairs"] == 0
    assert tool.compare()["candidate_pairs"] == 0


def test_missing_temporary_note_fails_closed(tmp_path):
    db = tmp_path / "notes.sqlite"
    _read(ReadingMemory(db), "The cow eats grass.", "The goat eats grass.")
    with connect(db) as cn:
        cn.execute("DELETE FROM notes WHERE observation_id=1")
    with pytest.raises(ValueError, match="memory_integrity_failure"):
        PatternComparator(db).compare()
