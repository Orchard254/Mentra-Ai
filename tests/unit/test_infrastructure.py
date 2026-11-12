"""Unit gate: runtime diagnostics execute a real weight update."""
from mentra.infrastructure.doctor import run_doctor


def test_doctor_exercises_original_neural_core_without_network():
    result = run_doctor()
    assert result["status"] == "pass"
    assert result["real_gradient_update"] is True
