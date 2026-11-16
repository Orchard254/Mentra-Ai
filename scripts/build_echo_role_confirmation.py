"""Build an independent, no-training confirmation of teacher/student turn use."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "echo" / "teacher_role_confirmation_v0.1.0"
CHECKPOINT = ROOT / "runs" / "teacher-repeat-answer-masked-v8" / "candidate.pt"
CHECKPOINT_SHA256 = "3092e8d4a1f4a6503443e464035c73b7dd0d75b735225fe35482a04e4de66f5b"
WEIGHTS_SHA256 = "937c6768b829bb54a07555d74b6b8d859dff8e89865d9af49842a876de3b072b"
TARGETS = (
    "MWB", "M2Y", "XJD", "TY7", "27Y", "S4A", "7O7", "A8S",
    "3DQ", "LQZ", "ARP", "4CN", "20O", "7ON", "VFA", "21P",
    "OZH", "6XI", "4BH", "Y8I", "6TM", "U1M", "6MX", "PMV",
)
ISOLATED_TEMPLATES = (
    "Teacher: Listen carefully. Copy only the final item, then stop: {word}\nStudent: ",
    "Teacher: The word inside brackets is your whole answer. Say just this: [{word}]\nStudent: ",
    "Teacher: Repeat exactly the short code I just said—nothing else: “{word}”\nStudent: ",
    "Teacher: Your turn: say the same sequence, and do not repeat my instructions: {word}\nStudent: ",
)
CONTEXT_TEMPLATES = (
    "Teacher: Excellent! Now copy only the new code, not the one from before: {word}\nStudent: ",
    "Teacher: You got that one. For this turn, respond with only this new item: [{word}]\nStudent: ",
    "Teacher: Good listening. Say this sequence exactly and nothing else: “{word}”\nStudent: ",
    "Teacher: That was right. Now repeat just my latest word: {word}\nStudent: ",
)
HISTORY_PROMPTS = (
    "Teacher: Can you repeat after me this word? {word}\nStudent: {word}\n"
    "Teacher: Excellent! You repeated it correctly.\n",
    "Teacher: Listen, then say this code exactly: {word}\nStudent: {word}\n"
    "Teacher: Great job. That was exactly right.\n",
)
HISTORY_WORDS = ("K", "BC", "7", "DE", "M", "Q4", "Z", "F6")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write_immutable(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"refusing to overwrite immutable confirmation file: {path}")
    else:
        path.write_bytes(raw)


def _rows() -> list[dict]:
    rows = []
    for index, word in enumerate(TARGETS):
        if index < 8:
            prompt = ISOLATED_TEMPLATES[index % len(ISOLATED_TEMPLATES)].format(word=word)
            scenario = "isolated_novel_instruction"
        elif index < 16:
            prior = HISTORY_WORDS[index % len(HISTORY_WORDS)]
            prompt = (
                HISTORY_PROMPTS[index % len(HISTORY_PROMPTS)].format(word=prior)
                + CONTEXT_TEMPLATES[index % len(CONTEXT_TEMPLATES)].format(word=word)
            )
            scenario = "one_prior_successful_turn"
        else:
            first = HISTORY_WORDS[index % len(HISTORY_WORDS)]
            second = HISTORY_WORDS[(index + 3) % len(HISTORY_WORDS)]
            history = (
                HISTORY_PROMPTS[0].format(word=first)
                + HISTORY_PROMPTS[1].format(word=second)
            )
            prompt = history + CONTEXT_TEMPLATES[index % len(CONTEXT_TEMPLATES)].format(word=word)
            scenario = "two_prior_successful_turns"
        rows.append({
            "id": f"role-confirm-{index + 1:02d}",
            "scenario": scenario,
            "prompt": prompt,
            "answer": word,
            "split": "independent_confirmation",
        })
    return rows


def main() -> None:
    if not CHECKPOINT.is_file() or _sha256(CHECKPOINT.read_bytes()) != CHECKPOINT_SHA256:
        raise ValueError("the preregistered candidate checkpoint is absent or has changed")
    rows = _rows()
    if len({row["answer"] for row in rows}) != len(rows):
        raise ValueError("confirmation targets must be unique")
    if len({row["prompt"] for row in rows}) != len(rows):
        raise ValueError("confirmation prompts must be unique")
    if any(not row["prompt"].endswith("Student: ") for row in rows):
        raise ValueError("each confirmation prompt must end at the student's turn")
    if any(row["answer"] not in row["prompt"] for row in rows):
        raise ValueError("confirmation target missing from teacher utterance")

    # These targets must be new strings, not answers or incidental substrings
    # from any previously recorded echo dataset or candidate result.
    prior_text = []
    echo_root = ROOT / "datasets" / "echo"
    for path in echo_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".json", ".jsonl"}:
            if DATASET in path.parents:
                continue
            prior_text.append(path.read_text(encoding="utf-8", errors="ignore").upper())
    for path in (ROOT / "runs").glob("teacher-repeat-answer-masked-*/result.json"):
        prior_text.append(path.read_text(encoding="utf-8", errors="ignore").upper())
    recorded = "\n".join(prior_text)
    if any(row["answer"] in recorded for row in rows):
        raise ValueError("confirmation target appeared in prior echo evidence")

    raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")
    _write_immutable(DATASET / "examination.jsonl", raw)
    prereg = {
        "schema": "mentra-teacher-role-confirmation-v1",
        "objective": "copy only the latest teacher-requested item into the student turn and self-terminate",
        "scope": "independent diagnostic confirmation; no training, tuning, or promotion",
        "candidate_checkpoint": "runs/teacher-repeat-answer-masked-v8/candidate.pt",
        "candidate_checkpoint_sha256": CHECKPOINT_SHA256,
        "candidate_weights_sha256": WEIGHTS_SHA256,
        "source_lesson_dataset": "datasets/echo/teacher_repeat_v1.2.0",
        "target_count": len(rows),
        "target_length": 3,
        "scenario_counts": {
            "isolated_novel_instruction": 8,
            "one_prior_successful_turn": 8,
            "two_prior_successful_turns": 8,
        },
        "threshold": {"exact_and_terminated": {"correct": 24, "total": 24}},
        "examination_sha256": _sha256(raw),
        "feedback_policy": {
            "exact_and_terminated": "Excellent! You repeated it correctly.",
            "otherwise": "Let's practice it together once more.",
        },
    }
    prereg_raw = (json.dumps(prereg, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    prereg_path = DATASET / "PREREGISTRATION.json"
    if prereg_path.exists():
        existing = json.loads(prereg_path.read_text(encoding="utf-8"))
        if existing != prereg:
            raise ValueError(f"refusing to overwrite immutable preregistration: {prereg_path}")
    else:
        _write_immutable(prereg_path, prereg_raw)
    print(json.dumps({
        "targets": len(rows),
        "scenarios": prereg["scenario_counts"],
        "examination_sha256": prereg["examination_sha256"],
        "path": str(DATASET.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
