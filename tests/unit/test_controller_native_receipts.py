"""Native checkpoint/continuation integration tests; requires the existing torch fixture."""
from copy import deepcopy

import pytest

from mentra.artifacts.language import load
from mentra.curriculum.planner import RetentionPolicy, verdict
from mentra.evaluation.learning_control import validate_selected_checkpoint
from mentra.training.continuation import continue_lesson
from mentra.training.language import LanguageOptions


def test_real_best_checkpoint_bound_to_native_step(trained_language):
    _, _, report = trained_language
    latest = load(report["resume_checkpoint"])
    control = latest["learning_control"]
    best = load(control["best_checkpoint_path"])
    validate_selected_checkpoint(latest, best, latest["loss_history"], control)
    wrong = dict(best, weights_sha256="0" * 64)
    with pytest.raises(ValueError, match="recorded best weights"):
        validate_selected_checkpoint(latest, wrong, latest["loss_history"], control)


def test_invalid_metric_stop_cannot_be_promoted(trained_language):
    _, _, report = trained_language
    state = load(report["checkpoint"])
    state = dict(state, early_stopped=True, early_stopping_reason="stop_invalid_metrics")
    ok, reasons = verdict(state, {}, {}, RetentionPolicy())
    assert not ok and "invalid_evaluation_evidence" in reasons
    state.pop("early_stopping_reason")
    state["learning_control"] = deepcopy(state["learning_control"])
    state["learning_control"]["last_action"] = "stop_invalid_metrics"
    ok, reasons = verdict(state, {}, {}, RetentionPolicy())
    assert not ok and "invalid_evaluation_evidence" in reasons


def test_noncanonical_replay_rejected_before_ledger(tmp_path):
    options = LanguageOptions(profile="smoke", replay_percent=0)
    ledger = tmp_path / "ledger"
    with pytest.raises(ValueError, match="fixed 15%"):
        continue_lesson([], None, tmp_path / "output", options, ledger)
    assert not ledger.exists()
