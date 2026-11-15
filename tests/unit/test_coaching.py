import pytest

from mentra.curriculum.coaching import coach
from mentra.data.lessons import Exercise
from test_lesson_data import record


POLICY = {"max_level": 4, "attempts_per_level": 1, "max_attempts": 6, "diagnostic_feedback": False}


class RecordingStudent:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.prompts = []

    def respond(self, problem, *, assistance="", limit=32):
        self.prompts.append((problem, assistance))
        return {"continuation": next(self.answers), "terminated": True}


def test_attempt_precedes_guidance_and_hints_escalate():
    obj = record()
    obj["hints"] = [{"level": n, "text": f"hint {n}"} for n in range(1, 6)]
    student = RecordingStudent(["bad"] * 7)
    result = coach(student, (Exercise.parse(obj, "train"),), POLICY, limit=3)
    events = result["traces"][0]["events"]
    assert events[0]["phase"] == "first_independent"
    assert student.prompts[0] == ("Copy a", "")
    assert [e["level"] for e in events if e["event"] == "guidance"] == [1, 2, 3, 4]
    assert events[-2]["phase"] == "faded_practice"
    assert "Verified worked answer: a" in student.prompts[-2][1]
    assert student.prompts[-1][1] == ""


def test_correct_bypasses_hints():
    student = RecordingStudent(["a"])
    result = coach(student, (Exercise.parse(record(), "train"),), POLICY, limit=3)
    assert len(student.prompts) == 1
    assert result["first_attempt_accuracy"]["accuracy"] == 1


def test_protected_material_rejected():
    with pytest.raises(ValueError, match="cannot enter"):
        coach(RecordingStudent([]), (Exercise.parse(record(), "examination"),), POLICY, limit=3)
