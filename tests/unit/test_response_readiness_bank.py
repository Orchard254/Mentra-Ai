"""Author-side response readiness practice bank checks (not model training)."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "data/curricula/english/response_readiness_transfer_v0.2.0/train_practice.jsonl"
HISTORICAL_EXAM = ROOT / "research/academy-first-lesson/protocol/examination.jsonl"


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_unique_practice_and_prerequisites_and_training_hold():
    rows = read_jsonl(BANK)
    assert len(rows) == 48
    assert len({r["id"] for r in rows}) == 48
    assert len({r["prompt"] for r in rows}) == 48
    counts = {tier: sum(r["teacher_tier"] == tier for r in rows) for tier in ("R0", "R1", "R2")}
    assert counts == {"R0": 18, "R1": 18, "R2": 12}
    for row in rows:
        assert row["split"] == "train_practice_only"
        assert row["prompt"].startswith("Question: ") and row["prompt"].endswith("\nAnswer:")
        assert row["answer"] == row["supervision_target"]
        assert row["approved_for_neural_training"] is False
        assert row["observed_student_error"] is False
        assert row["exam_use_prohibited"] is True
        assert row["canonical_text_ingestion_prohibited"] is True
        assert row["source_evidence"] is None
        assert row["review_status"] == "assistant_self_review_teacher_approval_pending"
        expected = {"R0": [], "R1": ["R0"], "R2": ["R0", "R1"]}[row["teacher_tier"]]
        assert row["prerequisite"] == expected


def test_no_public_articles_001_exam_prompt_reused():
    old = read_jsonl(HISTORICAL_EXAM)
    rows = read_jsonl(BANK)
    prompts = {x["prompt"].strip().casefold() for x in old}
    assert prompts.isdisjoint({x["prompt"].strip().casefold() for x in rows})
    assert not any("Choose a or an" in x["prompt"] for x in rows)
