"""Independent engineering tests; do not assert that language is understood."""
import sqlite3

import pytest
from mentra.memory.continual import ReadingMemory, connect, retained_token_coverage


PASSAGE = '''# Farm notes
The cow eats grass every morning in the meadow.
The goat eats grass near the old field.
The goat is near an animal poster, but no category was asserted.
It is not true that the horse belongs to the tractor category.
A notice quoted "the goat is a type of animal", without endorsing the claim.
The animal is a type of cow was an incorrect printed example.'''


def test_observation_source_and_idempotence(tmp_path):
    mem = ReadingMemory(tmp_path / "reading.sqlite")
    a = mem.read(PASSAGE, "sample", purpose="read farm notes")
    assert a["observations"] == 6
    assert a["headings"] == ["Farm notes"]
    assert mem.read(PASSAGE, "sample")["reimported"] is True
    assert len(mem.recall("sample")) == 6
    with pytest.raises(ValueError):
        mem.read(PASSAGE + " New material.", "sample")
    for rec in mem.recall("sample"):
        evidence = mem.inspect(rec["id"])
        assert PASSAGE[evidence["span"][0]:evidence["span"][1]] == evidence["original"]
        assert evidence["source_sha256"] == a["sha256"]


def test_closed_book_recall_does_not_select_raw_text(tmp_path, monkeypatch):
    mem = ReadingMemory(tmp_path / "read.sqlite")
    mem.read(PASSAGE, "sample")
    original_connect = sqlite3.connect
    executed = []
    def traced(*a, **kw):
        db = original_connect(*a, **kw)
        db.set_trace_callback(executed.append)
        return db
    monkeypatch.setattr("mentra.memory.continual.sqlite3.connect", traced)
    recall = mem.recall("sample")
    assert recall and all("original" not in r for r in recall)
    select_queries = [q.lower() for q in executed if q.lstrip().lower().startswith("select")]
    assert select_queries and all("o.raw" not in q and "d.original" not in q and "select *" not in q
                                  for q in select_queries)
    assert all(r["status"] == "partial_recall_not_a_fact" for r in recall)


def test_review_repairs_one_gap_from_source(tmp_path):
    mem = ReadingMemory(tmp_path / "read.sqlite")
    mem.read(PASSAGE, "sample")
    before = mem.recall("sample")
    result = mem.review("sample")
    after = mem.recall("sample")
    assert result["gaps_repaired"] == 6
    assert all(len(y["memory"]) == len(x["memory"]) + 1 for x,y in zip(before,after))
    assert all(mem.inspect(x["id"])["source"] == "sample" for x in after)
    assert mem.review("sample")["gaps_repaired"] == 0


def test_pattern_candidates_never_become_facts(tmp_path):
    mem = ReadingMemory(tmp_path / "read.sqlite")
    mem.read(PASSAGE, "sample")
    mem.review("sample")
    candidates = mem.discover("sample", minimum_shared=1)
    assert candidates
    assert all(c["state"] == "provisional_not_truth" for c in candidates)
    with connect(tmp_path / "read.sqlite") as db:
        statuses = [r[0] for r in db.execute("SELECT DISTINCT state FROM proposals")]
    assert statuses == ["provisional"]


def test_negation_and_quotation_are_source_flags_not_fact_inference(tmp_path):
    mem = ReadingMemory(tmp_path / "read.sqlite")
    mem.read(PASSAGE, "sample")
    observations = [mem.inspect(n["id"]) for n in mem.recall("sample")]
    assert observations[3]["signals"]["negation_cue"]
    assert observations[4]["signals"]["quotation_cue"]
    assert all(x["signals"]["asserted_fact"] == "unverified" for x in observations)
    assert "the goat is a type of animal" in observations[4]["original"]
    assert "goat is near an animal poster" in observations[2]["original"]
    # Neither proposition may be represented as a confirmed relationship by this reader.
    with connect(tmp_path / "read.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM proposals WHERE state != 'provisional'").fetchone()[0] == 0


def test_missing_observation_and_empty_input(tmp_path):
    mem = ReadingMemory(tmp_path / "test.sqlite")
    with pytest.raises(ValueError):
        mem.read("", "x")
    with pytest.raises(ValueError):
        mem.read("hello there", "")
    with pytest.raises(KeyError):
        mem.inspect(123)
    with pytest.raises(KeyError):
        mem.review("none")


def test_metric_not_confused_with_correct_sentences():
    text = "The red orchid grew beside the river bank."
    a = ["The", "red", "orchid", "grew"]
    b = a + ["river"]
    assert retained_token_coverage(text, [b])[0] > retained_token_coverage(text, [a])[0]
    assert retained_token_coverage(text, [b])[1] == retained_token_coverage(text, [a])[1]

def test_inspect_checks_source_hash_and_span_without_assert(tmp_path):
    db = tmp_path / "provenance.sqlite"
    reader = ReadingMemory(db)
    reader.read("The cow is an animal.", "study")
    with connect(db) as con:
        con.execute("UPDATE observations SET raw='The cow is a vehicle.' WHERE source='study'")
    with pytest.raises(ValueError, match="provenance"):
        reader.inspect(1)
