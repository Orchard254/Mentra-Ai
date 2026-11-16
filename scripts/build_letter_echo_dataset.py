"""Build a varied, teacher-led echo lesson with disjoint public and exam splits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "echo" / "teacher_repeat_v1.2.0"
SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
EXAM_PAIRS = ("AA", "BD", "CA", "DF", "FI", "GM", "HJ", "LR", "QX", "S2", "V5", "Z9")
EXAM_SINGLETONS = ("5", "8", "K", "R")
SINGLE_EXAM_CHOICES = set(EXAM_SINGLETONS)
PROMPTS = (
    "Teacher: Can you repeat after me this word? {word}\nStudent: ",
    "Teacher: Please listen closely, then repeat exactly what I say: {word}\nStudent: ",
    "Teacher: Excellent, you got the last one right! Let's try another: {word}\nStudent: ",
    "Teacher: I will say a word. Please say the same word after me: {word}\nStudent: ",
    "Teacher: Ready for another? Repeat this word exactly: {word}\nStudent: ",
)


def _row(identity: str, prompt: str, answer: str, split: str) -> dict:
    return {"id": identity, "prompt": prompt, "answer": answer, "split": split}


def _interaction_history(
    index: int, turn_count: int, history_words: dict[int, list[str]]
) -> str:
    turns = []
    for turn in range(turn_count):
        length = 1 + ((index + turn) % 3)
        words = history_words[length]
        previous = words[(index * 7 + turn * 11) % len(words)]
        turns.append(
            f"Teacher: Can you repeat after me this word? {previous}\n"
            f"Student: {previous}\n"
            "Teacher: Excellent! You repeated it correctly.\n"
        )
    return "".join(turns)


def _dialogue_row(
    identity: str,
    word: str,
    template_index: int,
    index: int,
    split: str,
    history_words: dict[int, list[str]],
    *,
    history_turns: int | None = None,
) -> dict:
    teacher_turn = PROMPTS[template_index].format(word=word)
    if history_turns is None:
        history_turns = index % 3
    history = _interaction_history(index, history_turns, history_words)
    return {
        "id": identity,
        "prompt": history + teacher_turn,
        "teacher_turn": teacher_turn,
        "history_turns": history_turns,
        "answer": word,
        "split": split,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"refusing to overwrite immutable dataset file: {path}")
    else:
        path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _exam_rows(history_words: dict[int, list[str]]) -> list[dict]:
    rows = []
    words = [*EXAM_SINGLETONS, *EXAM_PAIRS]
    for index, word in enumerate(words, 1):
        rows.append(_dialogue_row(
            f"echo-exam-{index:02d}",
            word,
            0,
            index,
            "examination",
            history_words,
            history_turns=0,
        ))
    return rows


def main() -> None:
    exam_pairs = set(EXAM_PAIRS)
    validation_pairs = []
    for left in SYMBOLS:
        for right in SYMBOLS:
            pair = left + right
            if pair not in exam_pairs and pair not in validation_pairs:
                validation_pairs.append(pair)
            if len(validation_pairs) == 32:
                break
        if len(validation_pairs) == 32:
            break
    protected_pairs = exam_pairs | set(validation_pairs)

    # Earlier dialogue turns teach contextual continuation after successful
    # responses of different lengths, without exposing any protected pair.
    history_words: dict[int, list[str]] = {
        1: list(SYMBOLS),
        2: [],
        3: [],
    }
    for left in SYMBOLS:
        for right in SYMBOLS:
            pair = left + right
            if pair not in protected_pairs:
                history_words[2].append(pair)
    for index, first in enumerate(SYMBOLS):
        for second_offset, third_offset in ((1, 11), (5, 17), (9, 23), (13, 29)):
            word = (first + SYMBOLS[(index + second_offset) % len(SYMBOLS)]
                    + SYMBOLS[(index + third_offset) % len(SYMBOLS)])
            if not any(pair in word for pair in protected_pairs):
                history_words[3].append(word)
    if any(not words for words in history_words.values()):
        raise ValueError("interaction history has an empty response-length pool")
    exam = _exam_rows(history_words)

    training = []
    seen_prompts = set()
    serial = 0

    def add_training(
        word: str,
        template_index: int,
        *,
        history_turns: int | None = None,
        history_index: int | None = None,
    ) -> None:
        nonlocal serial
        row_index = history_index if history_index is not None else serial + 1
        row = _dialogue_row(
            f"echo-train-{serial + 1:05d}", word, template_index, row_index,
            "train", history_words, history_turns=history_turns,
        )
        prompt = row["prompt"]
        if prompt in seen_prompts:
            return
        if any(pair in word for pair in protected_pairs):
            raise ValueError(f"protected exam/validation word leaked into training: {word}")
        seen_prompts.add(prompt)
        serial += 1
        training.append(row)

    # Teach every familiar symbol in varied teacher wording. Keep the four
    # singleton exam prompts themselves out while showing those symbols in
    # other phrasings and in longer practice words.
    for symbol in SYMBOLS:
        for template_index in range(len(PROMPTS)):
            if symbol in SINGLE_EXAM_CHOICES and template_index == 0:
                continue
            add_training(symbol, template_index)
        # Teach the canonical repeat prompt after prior conversation as well;
        # held-out singleton examples stay isolated in their exact exam form.
        for history_turns in (1, 2):
            add_training(
                symbol,
                0,
                history_turns=history_turns,
                history_index=serial * 37 + 11,
            )

    # Varied two-symbol practice covers every non-reserved pair, not just a few
    # hand-picked examples. Held-out pairs and public validation pairs remain
    # entirely absent from TRAIN answers.
    pair_index = 0
    for left in SYMBOLS:
        for right in SYMBOLS:
            pair = left + right
            if pair not in protected_pairs:
                pair_index += 1
                # Each taught pair is demonstrated both without prior turns
                # and again after a successful conversation history. This
                # explicitly teaches that the current word, not the dialogue
                # history, determines the student's response.
                add_training(pair, 0, history_turns=0)
                history_count = 1 + (pair_index % 2)
                add_training(
                    pair,
                    0,
                    history_turns=history_count,
                    history_index=serial * 37 + 11,
                )

    # Add longer words using only familiar symbols. Avoid every protected
    # two-symbol substring, including the answer combinations and validation.
    for index, first in enumerate(SYMBOLS):
        for second_offset, third_offset in ((1, 11), (5, 17), (9, 23), (13, 29)):
            word = (first + SYMBOLS[(index + second_offset) % len(SYMBOLS)]
                    + SYMBOLS[(index + third_offset) % len(SYMBOLS)])
            if not any(pair in word for pair in protected_pairs):
                add_training(word, (index + second_offset + third_offset) % len(PROMPTS))

    validation = [
        _dialogue_row(
            f"echo-validation-{index:03d}-h{history_turns}",
            word,
            0,
            index * 53 + history_turns * 17,
            "validation",
            history_words,
            history_turns=history_turns,
        )
        for index, word in enumerate(validation_pairs, 1)
        for history_turns in (0, 1, 2)
    ]
    seen_validation_prompts = {row["prompt"] for row in validation}
    train_prompts = {row["prompt"] for row in training}
    validation_symbols = [symbol for symbol in SYMBOLS if symbol not in EXAM_SINGLETONS]
    for index, symbol in enumerate(validation_symbols, 1):
        for history_turns in (1, 2):
            history_index = 100_000 + index * 101 + history_turns * 17
            row = None
            while row is None or row["prompt"] in train_prompts or row["prompt"] in seen_validation_prompts:
                row = _dialogue_row(
                    f"echo-validation-single-{index:02d}-h{history_turns}",
                    symbol,
                    0,
                    history_index,
                    "validation",
                    history_words,
                    history_turns=history_turns,
                )
                history_index += 1
            validation.append(row)
            seen_validation_prompts.add(row["prompt"])
    all_splits = {"train": training, "validation": validation, "examination": exam}
    for split, rows in all_splits.items():
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"empty split or duplicate IDs in {split}")
        if len({row["prompt"] for row in rows}) != len(rows):
            raise ValueError(f"duplicate prompts in {split}")
    prompts_by_split = {key: {row["prompt"] for row in rows}
                        for key, rows in all_splits.items()}
    if any(prompts_by_split[a] & prompts_by_split[b]
           for a, b in (("train", "validation"), ("train", "examination"),
                        ("validation", "examination"))):
        raise ValueError("prompt leakage across echo splits")
    for row in training + validation + exam:
        if not row["answer"] or not set(row["answer"]) <= set(SYMBOLS):
            raise ValueError("invalid echo target")

    hashes = {
        split: _write_jsonl(DATASET / f"{split}.jsonl", rows)
        for split, rows in all_splits.items()
    }
    prereg = {
        "schema": "mentra-teacher-repeat-answer-masked-v8",
        "task": "repeat exactly the teacher's word; emit no commentary and stop after it",
        "student_output": "the copied word only",
        "teacher_feedback_policy": {
            "exact_and_terminated": "Excellent! You repeated it correctly.",
            "otherwise": "Let's practice it together once more.",
        },
        "training_symbols": list(SYMBOLS),
        "teaching_prompt_variants": list(PROMPTS),
        "training_examples": len(training),
        "training_word_lengths": [1, 2, 3],
        "single_symbol_context_presentations": [
            "canonical teacher prompt after one prior successful turn",
            "canonical teacher prompt after two prior successful turns",
        ],
        "two_symbol_context_presentations": [
            "canonical teacher prompt with zero prior turns",
            "same canonical teacher prompt after a successful conversation history",
            "one prior successful turn for half of pairs",
            "two prior successful turns for half of pairs",
        ],
        "history_turn_count": [0, 1, 2],
        "history_response_word_lengths": [1, 2, 3],
        "validation_examples": len(validation),
        "validation_word_lengths": [1, 2],
        "validation_contexts": {
            "two_symbol_targets": [0, 1, 2],
            "single_symbol_targets": [1, 2],
        },
        "examination_examples": len(exam),
        "examination_words": [row["answer"] for row in exam],
        "sequential_interaction_exam_ids": [
            exam[index]["id"] for index in (0, 4, 1)
        ],
        "split_sha256": hashes,
        "total_steps": 2000,
        "batch_size": 32,
        "learning_rate": 0.001,
        "check_interval": 100,
        "context_size": 384,
        "model": {"vocab_size": 256, "d_model": 64, "n_heads": 4, "n_layers": 2},
        "seed": 42,
        "thresholds": {
            "exact_echo": {"correct": len(exam), "total": len(exam)},
            "exact_echo_and_termination": {"correct": len(exam), "total": len(exam)},
            "sequential_exact_and_termination": {"correct": 3, "total": 3},
        },
        "scope": "disposable fresh-root diagnostic; not a promoted or Academy-mastery checkpoint",
    }
    prereg_path = DATASET / "PREREGISTRATION.json"
    prereg_bytes = (json.dumps(prereg, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    if prereg_path.exists():
        if json.loads(prereg_path.read_text(encoding="utf-8")) != prereg:
            raise ValueError(f"refusing to overwrite immutable preregistration: {prereg_path}")
    else:
        prereg_path.write_bytes(prereg_bytes)
    print(json.dumps({
        "training_examples": len(training),
        "validation_examples": len(validation),
        "examination_examples": len(exam),
        "split_sha256": hashes,
        "path": str(DATASET.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
