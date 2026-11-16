"""Score independent teacher/student turn probes without updating the model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import (
    load_checkpoint,
    model_from_checkpoint,
    model_weight_sha256,
    verify_checkpoint_recovery,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "echo" / "teacher_role_confirmation_v0.1.0"


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _reply(model, prompt: str, max_new_bytes: int = 16) -> tuple[str, bool]:
    context = list(prompt.encode("utf-8"))
    generated = []
    for _ in range(max_new_bytes):
        values = torch.tensor([context[-model.cfg.context_size:]], dtype=torch.long)
        with torch.no_grad():
            logits, _ = model(values)
        byte = int(logits[0, -1].argmax())
        context.append(byte)
        if byte == 10:
            return bytes(generated).decode("ascii"), True
        generated.append(byte)
    return bytes(generated).decode("ascii", errors="replace"), False


def main() -> None:
    torch.set_num_threads(1)
    prereg_path = DATASET / "PREREGISTRATION.json"
    prereg_raw = prereg_path.read_bytes()
    prereg = json.loads(prereg_raw.decode("utf-8"))
    if prereg.get("schema") != "mentra-teacher-role-confirmation-v1":
        raise ValueError("unknown role-confirmation preregistration")
    checkpoint = ROOT / prereg["candidate_checkpoint"]
    verification = verify_checkpoint_recovery(
        checkpoint,
        prereg["candidate_checkpoint_sha256"],
        prereg["candidate_weights_sha256"],
    )
    state = load_checkpoint(checkpoint)
    model = model_from_checkpoint(state, torch.device("cpu")).eval()
    if model_weight_sha256(model) != prereg["candidate_weights_sha256"]:
        raise ValueError("restored candidate weights differ from preregistration")

    examination_path = DATASET / "examination.jsonl"
    examination_raw = examination_path.read_bytes()
    if _digest(examination_raw) != prereg["examination_sha256"]:
        raise ValueError("confirmation examination differs from preregistration")
    rows = [json.loads(line) for line in examination_raw.decode("utf-8").splitlines()]
    if len(rows) != prereg["target_count"]:
        raise ValueError("confirmation item count differs from preregistration")

    items = []
    for row in rows:
        actual, terminated = _reply(model, row["prompt"])
        exact = actual == row["answer"]
        items.append({
            "id": row["id"],
            "scenario": row["scenario"],
            "expected": row["answer"],
            "raw_student_output": actual,
            "terminated": terminated,
            "exact_and_terminated": exact and terminated,
            "teacher_feedback": (
                "Excellent! You repeated it correctly."
                if exact and terminated
                else "Let's practice it together once more."
            ),
        })
    exact_terminated = sum(item["exact_and_terminated"] for item in items)
    passed = exact_terminated >= prereg["threshold"]["exact_and_terminated"]["correct"]
    scenario_results = {}
    for scenario in sorted({item["scenario"] for item in items}):
        group = [item for item in items if item["scenario"] == scenario]
        scenario_results[scenario] = {
            "correct": sum(item["exact_and_terminated"] for item in group),
            "total": len(group),
        }
    report = {
        "schema": "mentra-teacher-role-confirmation-result-v1",
        "scope": prereg["scope"],
        "passed_preregistered_threshold": passed,
        "checkpoint_restore": verification,
        "candidate_officially_accepted": bool(
            state.get("foundation", {}).get("officially_accepted", False)
        ),
        "preregistration_sha256": _digest(prereg_raw),
        "examination_sha256": _digest(examination_raw),
        "exact_and_terminated": exact_terminated,
        "total": len(items),
        "scenario_results": scenario_results,
        "items": items,
    }
    result_path = DATASET / "RESULT.json"
    result_raw = (json.dumps(report, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    if result_path.exists():
        if result_path.read_bytes() != result_raw:
            raise ValueError(f"refusing to overwrite existing confirmation report: {result_path}")
    else:
        result_path.write_bytes(result_raw)
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
