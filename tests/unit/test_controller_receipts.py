"""Controller metadata regressions. No optimizer, checkpoint tensors or GPU needed."""
from copy import deepcopy
import unittest

from mentra.evaluation.learning_control import (
    initial_learning_control, update_learning_control, validate_replay_receipt, validate_selected_checkpoint,
)


def history_row(step, train, development):
    return {"step": step, "train": {"loss": train}, "development": {"loss": development}}


def run_state(step, history, weights):
    return {"step": step, "loss_history": history, "config": {"profile": "student"},
            "protocol": {"total_steps": 4}, "sources": {"train": "source"},
            "parent": {"sha256": "a" * 64}, "lesson_id": "lesson", "tokenizer_sha256": "b" * 64,
            "initial_weights_sha256": "c" * 64, "weights_sha256": weights * 64,
            "engine_fingerprint": "d" * 64}


def receipt(step=4, unit="examples", batch=8, length=8192):
    total = step * batch * (length if unit == "tokens" else 1)
    old = total * 15 // 100
    return {"step": step, "protocol": {"replay_percent": 15, "batch_size": batch,
            "sequence_length": length, "phase_balanced": unit == "examples", "answer_masked": unit == "rows"},
            "replay_policy_percent": 15, "replay_unit": unit,
            "replay_presented": old, "new_presented": total - old}


class ReplayReceiptTests(unittest.TestCase):
    def test_all_units_exact_quota(self):
        for unit in ("examples", "rows", "tokens"):
            validate_replay_receipt(receipt(unit=unit), require_exposure=True)

    def test_fractional_floor_for_short_run(self):
        s = receipt(step=1, batch=1)
        validate_replay_receipt(s)
        with self.assertRaisesRegex(ValueError, "not presented"):
            validate_replay_receipt(s, require_exposure=True)

    def test_zero_percent_even_with_consistent_counts_rejected(self):
        s = receipt(); s["protocol"]["replay_percent"] = s["replay_policy_percent"] = 0
        s["new_presented"] += s["replay_presented"]; s["replay_presented"] = 0
        with self.assertRaisesRegex(ValueError, "fixed 15%"):
            validate_replay_receipt(s)

    def test_noninteger_policy_rejected(self):
        s = receipt(); s["replay_policy_percent"] = 15.0
        with self.assertRaisesRegex(ValueError, "fixed 15%"):
            validate_replay_receipt(s)

    def test_wrong_replay_count_rejected(self):
        s = receipt(); s["replay_presented"] += 1; s["new_presented"] -= 1
        with self.assertRaisesRegex(ValueError, "accounting mismatch"):
            validate_replay_receipt(s)

    def test_wrong_total_rejected(self):
        s = receipt(); s["new_presented"] += 1
        with self.assertRaisesRegex(ValueError, "accounting mismatch"):
            validate_replay_receipt(s)

    def test_wrong_objective_unit_rejected(self):
        s = receipt(unit="tokens"); s["protocol"]["phase_balanced"] = True
        with self.assertRaisesRegex(ValueError, "unit disagrees"):
            validate_replay_receipt(s)

    def test_invalid_counter_type_rejected(self):
        s = receipt(); s["replay_presented"] = True
        with self.assertRaisesRegex(ValueError, "invalid replay counters"):
            validate_replay_receipt(s)


class CheckpointReceiptTests(unittest.TestCase):
    def setUp(self):
        self.history = [history_row(0, 5, 5), history_row(2, 4, 3), history_row(4, 3, 4)]
        self.latest = run_state(4, self.history, "e")
        self.selected = run_state(2, self.history[:2], "f")
        self.control = {"best_step": 2, "best_development_loss": 3, "best_weights_sha256": "f" * 64}

    def test_valid_earlier_best(self):
        validate_selected_checkpoint(self.latest, self.selected, self.history, self.control)

    def test_wrong_step(self):
        self.selected["step"] = 3
        with self.assertRaisesRegex(ValueError, "step does not match"):
            validate_selected_checkpoint(self.latest, self.selected, self.history, self.control)

    def test_same_name_other_run_rejected(self):
        self.selected["sources"] = {"train": "other"}
        with self.assertRaisesRegex(ValueError, "same lesson run"):
            validate_selected_checkpoint(self.latest, self.selected, self.history, self.control)

    def test_same_parent_different_protocol_rejected(self):
        self.selected["protocol"] = {"total_steps": 10}
        with self.assertRaisesRegex(ValueError, "same lesson run"):
            validate_selected_checkpoint(self.latest, self.selected, self.history, self.control)

    def test_substituted_weights_rejected(self):
        self.selected["weights_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "recorded best weights"):
            validate_selected_checkpoint(self.latest, self.selected, self.history, self.control)

    def test_history_mismatch_rejected(self):
        self.selected["loss_history"] = deepcopy(self.selected["loss_history"])
        self.selected["loss_history"][-1]["development"]["loss"] = 2
        with self.assertRaisesRegex(ValueError, "evaluation history"):
            validate_selected_checkpoint(self.latest, self.selected, self.history, self.control)

    def test_candidate_not_step_checkpoint_rejected(self):
        self.selected["candidate_selected"] = True
        with self.assertRaisesRegex(ValueError, "immutable run step"):
            validate_selected_checkpoint(self.latest, self.selected, self.history, self.control)


class ControllerRecoveryTests(unittest.TestCase):
    def test_persisted_state_matches_uninterrupted_actions(self):
        h = [history_row(0, 5, 5)]
        c = initial_learning_control(h, None, .001)
        h.append(history_row(2, 4, 3))
        c, _, _ = update_learning_control(h, c, step=2, patience=1, min_delta=.001)
        h.append(history_row(4, 3.9, 3))
        c, _, action = update_learning_control(h, c, step=4, patience=1, min_delta=.001)
        self.assertEqual(action, "reduce_learning_rate")
        resumed = initial_learning_control(h, {"learning_control": deepcopy(c)}, .001)
        h.append(history_row(6, 3.8, 3))
        c, _, a = update_learning_control(h, c, step=6, patience=1, min_delta=.001)
        resumed, _, b = update_learning_control(h, resumed, step=6, patience=1, min_delta=.001)
        self.assertEqual(c, resumed); self.assertEqual(a, b)
        self.assertEqual(c["learning_rate_scale"], .25)
        h.append(history_row(8, 3.7, 3))
        _, _, action = update_learning_control(h, c, step=8, patience=1, min_delta=.001)
        self.assertEqual(action, "stop_plateau")

    def test_small_progress_accumulates_without_losing_best_checkpoint(self):
        h = [history_row(0, 5, 5)]
        c = initial_learning_control(h, None, .01)
        for step, dev in enumerate((3.0, 2.996, 2.992, 2.988), 1):
            h.append(history_row(step, 4 - step / 10, dev))
            c, _, action = update_learning_control(h, c, step=step, patience=3, min_delta=.01)
        self.assertEqual(action, "continue")
        self.assertEqual(c["patience_count"], 0)
        self.assertEqual(c["learning_rate_reductions"], 0)
        self.assertEqual(c["best_step"], 4)
        self.assertEqual(c["best_development_loss"], 2.988)

    def test_cumulative_patience_anchor_survives_recovery(self):
        h = [history_row(0, 5, 5)]
        c = initial_learning_control(h, None, .01)
        for step, dev in enumerate((3.0, 2.996, 2.992), 1):
            h.append(history_row(step, 4 - step / 10, dev))
            c, _, _ = update_learning_control(h, c, step=step, patience=3, min_delta=.01)
        recovered = initial_learning_control(h, {"learning_control": deepcopy(c)}, .01)
        h.append(history_row(4, 3.6, 2.988))
        c, _, a = update_learning_control(h, c, step=4, patience=3, min_delta=.01)
        recovered, _, b = update_learning_control(h, recovered, step=4, patience=3, min_delta=.01)
        self.assertEqual(c, recovered)
        self.assertEqual((a, b), ("continue", "continue"))

    def test_plateau_reduction_restarts_patience_from_best_loss(self):
        h = [history_row(0, 5, 5)]
        c = initial_learning_control(h, None, .01)
        for step, dev in enumerate((3.0, 2.996, 2.994), 1):
            h.append(history_row(step, 4 - step / 10, dev))
            c, _, action = update_learning_control(h, c, step=step, patience=2, min_delta=.01)
        self.assertEqual(action, "reduce_learning_rate")
        self.assertEqual(c["patience_reference_loss"], 2.994)
        h.append(history_row(4, 3.6, 2.988))
        c, _, _ = update_learning_control(h, c, step=4, patience=2, min_delta=.01)
        self.assertEqual(c["patience_count"], 1)

    def test_invalid_patience_reference_rejected(self):
        h = [history_row(0, 5, 5), history_row(2, 4, 3)]
        c = initial_learning_control(h, None, .001)
        for bad in (2, float("nan"), True, 3.5):
            c["patience_reference_loss"] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "patience reference"):
                initial_learning_control(h, {"learning_control": c}, .001)

    def test_tampered_rate_scale_rejected(self):
        h = [history_row(0, 5, 5), history_row(2, 4, 3)]
        c = initial_learning_control(h, None, .001); c["learning_rate_scale"] = .25
        with self.assertRaisesRegex(ValueError, "scale or stopping threshold"):
            initial_learning_control(h, {"learning_control": c}, .001)

    def test_tampered_best_loss_rejected(self):
        h = [history_row(0, 5, 5), history_row(2, 4, 3)]
        c = initial_learning_control(h, None, .001); c["best_development_loss"] = 2
        with self.assertRaisesRegex(ValueError, "best step/loss"):
            initial_learning_control(h, {"learning_control": c}, .001)

    def test_changed_min_delta_rejected(self):
        h = [history_row(0, 5, 5), history_row(2, 4, 3)]
        c = initial_learning_control(h, None, .001)
        with self.assertRaisesRegex(ValueError, "stopping threshold"):
            initial_learning_control(h, {"learning_control": c}, .01)


if __name__ == "__main__":
    unittest.main()
