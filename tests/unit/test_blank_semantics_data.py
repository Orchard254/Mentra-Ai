"""TRAIN-only blank-replacement contract: deterministic data checks, no student inference."""
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/curricula/english/blank_semantics_v0.1.0/train_practice.jsonl"
EXAM = ROOT / "research/academy-first-lesson/protocol/examination.jsonl"


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_unique_training_only_blank_practice():
    rows = read(DATA)
    assert len(rows) == 72
    assert len({r["id"] for r in rows}) == 72
    assert len({r["prompt"] for r in rows}) == 72
    assert Counter(r["tier"] for r in rows) == {"B0": 12, "B1": 18, "B2": 24, "B3": 18}
    for r in rows:
        assert r["split"] == "train_practice_only"
        assert r["approved_for_training"] is False
        assert r["exam_use_prohibited"] is True
        assert r["observed_student_error"] is False
        assert r["teacher_explanation_is_metadata"] is True
        assert r["canonical_LM_document"] is False
        assert r["prompt"].endswith("\nAnswer:")
        assert r["answer"] == r["answer"].strip()


def test_exact_slot_and_expected_answers():
    for r in read(DATA):
        if r["tier"] == "B0":
            assert r["blank_count"] == 0 and r["input_text"] is None
            assert r["output_mode"] == "answer_only"
            continue
        sentence = r["input_text"]
        assert sentence.count("___") == r["blank_count"] == 1
        assert r["blank_marker"] == "___"
        position = "beginning" if sentence.startswith("___") else ("end" if sentence.endswith("___." ) else "middle")
        assert r["slot_position"] == position
        full = sentence.replace("___", r["replacement_text"])
        assert r["expected_completed_text"] == full
        assert r["answer"] == (r["replacement_text"] if r["output_mode"] == "missing_text" else full)


def test_B2_pairs_and_B3_answer_option_position_balance():
    rows = read(DATA)
    pairs = defaultdict(list)
    for r in rows:
        if r["tier"] == "B2":
            pairs[r["pair_id"]].append(r)
    assert len(pairs) == 12
    for pair in pairs.values():
        assert len(pair) == 2
        assert {x["output_mode"] for x in pair} == {"missing_text", "full_sentence"}
        assert len({x["input_text"] for x in pair}) == 1
        assert len({x["replacement_text"] for x in pair}) == 1
    for tier, n in (("B1", 6), ("B2", 8), ("B3", 6)):
        assert Counter(x["slot_position"] for x in rows if x["tier"] == tier) == {
            "beginning": n, "middle": n, "end": n
        }
    choices = [x for x in rows if x["tier"] == "B3"]
    assert Counter(x["choices"].index(x["answer"]) for x in choices) == {0: 9, 1: 9}
    assert all(x["answer"] in x["context"] for x in choices)


def test_prior_public_exam_not_copied():
    previous = {" ".join(x["prompt"].lower().split()) for x in read(EXAM)}
    rows = read(DATA)
    assert not previous & {" ".join(x["prompt"].lower().split()) for x in rows}
