"""Fresh-root interactive echo lesson using answer-masked native training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import (
    atomic_torch_save,
    file_sha256,
    model_weight_sha256,
    training_state,
)
from mentra.data.foundations import Lesson, Row
from mentra.evaluation.operations import score_operations
from mentra.modeling.transformer import MentraLM, ModelConfig
from mentra.training.lessons import fit_lesson

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "echo" / "teacher_repeat_v1.2.0"
RUN = ROOT / "runs" / "teacher-repeat-answer-masked-v8"


def _read_split(name: str, expected_hash: str) -> list[dict]:
    path = DATASET / f"{name}.jsonl"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"{name} data hash differs from preregistration")
    values = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if any(row.get("split") != name for row in values):
        raise ValueError(f"wrong split label in {name}")
    if len({row["id"] for row in values}) != len(values):
        raise ValueError(f"duplicate IDs in {name}")
    if len({row["prompt"] for row in values}) != len(values):
        raise ValueError(f"duplicate prompts in {name}")
    if any(not row["prompt"].endswith("Student: ") or row["answer"] not in row["teacher_turn"]
           for row in values):
        raise ValueError(f"invalid teacher/student echo row in {name}")
    return values


def _student_reply(model: MentraLM, prompt: str, *, max_bytes: int = 16) -> tuple[str, bool]:
    """Greedy raw response; the safety budget does not count as termination."""
    values = list(prompt.encode("ascii"))
    generated = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_bytes):
            context = torch.tensor([values[-model.cfg.context_size:]], dtype=torch.long)
            with torch.no_grad():
                logits, _ = model(context)
            byte = int(logits[0, -1].argmax())
            values.append(byte)
            if byte == 10:
                return bytes(generated).decode("ascii"), True
            generated.append(byte)
    finally:
        model.train(was_training)
    return bytes(generated).decode("ascii", errors="replace"), False


def main() -> None:
    torch.set_num_threads(1)
    prereg = json.loads((DATASET / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    if prereg.get("schema") != "mentra-teacher-repeat-answer-masked-v8":
        raise ValueError("unknown teacher-repeat preregistration schema")
    if RUN.exists():
        raise FileExistsError(f"preserving existing diagnostic output: {RUN}")

    train_data = _read_split("train", prereg["split_sha256"]["train"])
    validation_data = _read_split("validation", prereg["split_sha256"]["validation"])
    exam_data = _read_split("examination", prereg["split_sha256"]["examination"])
    train_rows = tuple(Row(row["prompt"], row["answer"]) for row in train_data)
    validation_rows = tuple(Row(row["prompt"], row["answer"]) for row in validation_data)
    exam_rows = tuple(Row(row["prompt"], row["answer"]) for row in exam_data)
    train_prompts = {row.prompt for row in train_rows}
    validation_prompts = {row.prompt for row in validation_rows}
    exam_prompts = {row.prompt for row in exam_rows}
    if (train_prompts & validation_prompts or train_prompts & exam_prompts
            or validation_prompts & exam_prompts):
        raise ValueError("prompt leakage across echo splits")
    training_words = {row.answer for row in train_rows}
    if training_words & {row.answer for row in exam_rows}:
        # Singleton test values may be familiar from alternate phrasings, but
        # every two-symbol examination word must be completely unseen.
        leaked_pairs = training_words & {
            row.answer for row in exam_rows if len(row.answer) > 1
        }
        if leaked_pairs:
            raise ValueError(f"examination word leaked into training: {sorted(leaked_pairs)}")

    model_config = ModelConfig(**prereg["model"], context_size=prereg["context_size"])
    torch.manual_seed(prereg["seed"])
    torch.use_deterministic_algorithms(True)
    model = MentraLM(model_config)
    initial_weights = model_weight_sha256(model)
    lesson = Lesson(
        name="teacher_echo",
        train=train_rows,
        validation=validation_rows,
        exam=exam_rows,
        scope="varied teacher-led echo prompts; answer-only loss; unseen exam words",
    )
    RUN.mkdir(parents=True)
    optimizer, training, _ = fit_lesson(
        model,
        lesson,
        previous=(),
        max_steps=prereg["total_steps"],
        seed=prereg["seed"],
        progress_path=RUN / "validation-history.json",
        check_interval=prereg["check_interval"],
    )

    exam_items = []
    for row in exam_rows:
        score = score_operations(model, (row,))
        exact = score["correct"] == 1
        terminated = score["terminated"] == 1
        exam_items.append({
            "prompt": row.prompt,
            "expected": row.answer,
            "exact": exact,
            "terminated": terminated,
            "exact_and_terminated": exact and terminated,
            "teacher_feedback": (
                "Excellent! You repeated it correctly."
                if exact and terminated
                else "Let's practice it together once more."
            ),
            "failure": score["failures"][0] if score["failures"] else None,
        })
    exact_count = sum(row["exact"] for row in exam_items)
    complete_count = sum(row["exact_and_terminated"] for row in exam_items)
    exam_by_id = {row["id"]: row for row in exam_data}
    dialogue = ""
    sequential_items = []
    for identity in prereg["sequential_interaction_exam_ids"]:
        row = exam_by_id[identity]
        prompt = dialogue + row["teacher_turn"]
        actual, terminated = _student_reply(model, prompt)
        exact = actual == row["answer"]
        feedback = (
            "Excellent! You repeated it correctly."
            if exact and terminated else "Let's practice it together once more."
        )
        sequential_items.append({
            "id": identity,
            "expected": row["answer"],
            "actual": actual,
            "exact": exact,
            "terminated": terminated,
            "exact_and_terminated": exact and terminated,
            "teacher_feedback": feedback,
        })
        dialogue += row["teacher_turn"] + actual + "\nTeacher: " + feedback + "\n"
    sequential_complete = sum(row["exact_and_terminated"] for row in sequential_items)
    passed = (
        exact_count >= prereg["thresholds"]["exact_echo"]["correct"]
        and complete_count >= prereg["thresholds"]["exact_echo_and_termination"]["correct"]
        and sequential_complete >= prereg["thresholds"]["sequential_exact_and_termination"]["correct"]
    )
    report = {
        "schema": "mentra-teacher-repeat-answer-masked-result-v8",
        "scope": "fresh-root disposable diagnostic; candidate only, never Academy mastery",
        "passed_preregistered_thresholds": passed,
        "training_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "examination_examples": len(exam_rows),
        "training": training,
        "initial_weights_sha256": initial_weights,
        "final_weights_sha256": model_weight_sha256(model),
        "exam_exact": exact_count,
        "exam_exact_and_terminated": complete_count,
        "sequential_exact_and_terminated": sequential_complete,
        "sequential_items": sequential_items,
        "interaction_transcript": dialogue,
        "items": exam_items,
    }
    checkpoint = training_state(
        model=model,
        optimizer=optimizer,
        step=training["selected_step"],
        data=prereg["split_sha256"],
        training={
            "lesson": "teacher_echo",
            "diagnostic_only": True,
            "officially_accepted": False,
            "preregistration_sha256": hashlib.sha256(
                (DATASET / "PREREGISTRATION.json").read_bytes()
            ).hexdigest(),
        },
        best_val_loss=training["selected_validation_loss"],
    )
    checkpoint["foundation"] = {
        "lesson": "teacher_echo",
        "officially_accepted": False,
        "diagnostic_only": True,
        "initial_weights_sha256": initial_weights,
        "final_weights_sha256": model_weight_sha256(model),
    }
    checkpoint_hash = atomic_torch_save(checkpoint, RUN / "candidate.pt")
    report["candidate_file_sha256"] = checkpoint_hash
    (RUN / "result.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
