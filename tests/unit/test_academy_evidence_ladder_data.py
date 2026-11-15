"""TRAIN-only evidence ladder: exact source binding and answerability invariants."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "data/curricula/english/academy_evidence_ladder_v0.9.0"


def read_jsonl(name):
    return [json.loads(line) for line in (PATH / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def norm(value):
    return " ".join(value.casefold().split())


def test_sources_have_unique_ids_and_valid_sha256():
    sources = read_jsonl("sources.jsonl")
    assert len(sources) == 32
    assert len({s["id"] for s in sources}) == 32
    assert len({norm(s["text"]) for s in sources}) == 32
    assert all(s["sha256"] == hashlib.sha256(s["text"].encode("utf-8")).hexdigest()
               and s["split"] == "train_practice_only"
               and s["approved_for_training"] is False
               and s["not_native_LM_document"] is True
               for s in sources)


def test_train_exercises_link_to_verified_evidence_or_are_unanswerable():
    sources = {s["id"]: s for s in read_jsonl("sources.jsonl")}
    rows = read_jsonl("train_exercises.jsonl")
    assert len(rows) == 40
    assert len({r["id"] for r in rows}) == 40
    assert len({norm(r["prompt"]) for r in rows}) == 40
    assert Counter(r["tier"] for r in rows) == {"P0": 8, "P1": 8, "P2": 8, "P3": 16}
    assert Counter(r["answerable"] for r in rows if r["tier"] == "P3") == {True: 8, False: 8}
    for row in rows:
        original = sources[row["source_id"]]
        assert row["source_sha256"] == original["sha256"]
        assert row["prompt"].endswith("Answer:")
        assert row["supervised_target"] == row["correct_answer"]
        assert row["observed_student_error"] is False
        assert row["observed_student_output"] is None
        assert row["teacher_explanation_is_metadata"] is True
        assert row["approved_for_training"] is False
        assert row["exam_use_prohibited"] is True
        if row["answerable"]:
            assert row["evidence_span"]
            assert norm(row["evidence_span"]) in norm(original["text"])
            assert norm(row["correct_answer"]) in norm(row["evidence_span"])
        else:
            assert row["tier"] == "P3"
            assert row["correct_answer"] == "not stated"
            assert row["evidence_span"] is None


def test_paired_answerable_and_unknown_share_only_train_source():
    sources = read_jsonl("sources.jsonl")
    rows = read_jsonl("train_exercises.jsonl")
    for original in (s for s in sources if s["tier"] == "P3"):
        siblings = [r for r in rows if r["source_id"] == original["id"]]
        assert len(siblings) == 2
        assert siblings[0]["contrast_pair_id"] == siblings[1]["contrast_pair_id"] == original["id"]
        assert {r["answerable"] for r in siblings} == {True, False}
        assert all(r["split"] == "train_practice_only" for r in siblings)


def test_p3_supported_evidence_is_not_always_in_first_sentence():
    sources = {s["id"]: s["text"] for s in read_jsonl("sources.jsonl")}
    rows = read_jsonl("train_exercises.jsonl")
    offsets = {"first": 0, "second": 0}
    for record in rows:
        if record["tier"] != "P3" or not record["answerable"]:
            continue
        source = sources[record["source_id"]]
        first_boundary = source.index(". ")
        answer_offset = source.index(record["evidence_span"])
        offsets["first" if answer_offset < first_boundary else "second"] += 1
    assert offsets == {"first": 4, "second": 4}
