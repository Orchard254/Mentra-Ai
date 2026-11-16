import ast
from pathlib import Path

from mentra.teachers import StudentResponse

ROOT = Path(__file__).resolve().parents[2]
TEACHERS = ROOT / "src/mentra/teachers"


def test_teacher_subsystem_is_provider_neutral_and_does_not_touch_student_weights():
    forbidden = {"torch", "requests", "httpx", "openai", "anthropic", "urllib"}
    forbidden_prefixes = ("mentra.training", "mentra.modeling", "mentra.inference")
    for path in TEACHERS.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(name.split(".")[0] in forbidden for name in names), path
            assert not any(name.startswith(forbidden_prefixes) for name in names), path


def test_student_response_is_evidence_not_a_training_target():
    assert "answer" not in StudentResponse.__dataclass_fields__
