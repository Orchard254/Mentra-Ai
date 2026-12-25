"""Pure report regressions; no checkpoint, torch, GPU or optimizer required."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from mentra.evaluation.learning_control import diagnose_learning, update_learning_control
from mentra.evaluation.reasoning import PHASE_KEYS, REVIEW_METRICS, compare_reviews, qualification_reasons, review_capture, summarize_review
from mentra.tokenization.bpe import digest


def item(identity, failed=(), *, format_ok=True, claimed=True, language="en", stress="clean"):
    return {"id": identity, "format_ok": format_ok, "language": language, "stress_case": stress,
            "phases": {k: k not in failed for k in PHASE_KEYS},
            "evidence": dict.fromkeys(PHASE_KEYS, "fixture evidence"),
            "primary_failure": next(iter(failed), None), "validation_claimed_pass": claimed}


def review(items, checkpoint="a"):
    return {"reviewed_by": "fixture reviewer", "checkpoint_sha256": checkpoint * 64,
            "probe_sha256": "b" * 64, "capture_sha256": "c" * 64,
            "split": "development", "strict_format": False, "items": items}


def metrics(loss, identity, phase_loss):
    return {"loss": loss, "source_sha256": identity * 64, "rows": 8, "tokens": 1024,
            "scope": "bounded deterministic sample", "phase_losses": dict.fromkeys(PHASE_KEYS, phase_loss)}


class ReasoningDiagnosticsTests(unittest.TestCase):
    def test_joint_accuracy_does_not_confuse_correct_answer_and_reasoning(self):
        r = summarize_review(review([item("one"), item("two", ("validation",)),
                                     item("three", ("final_answer",)), item("four", format_ok=False)]))
        self.assertEqual(r["format_accuracy"], .75)
        self.assertEqual(r["phase_accuracy"]["final_answer"], .75)
        self.assertEqual(r["joint_accuracy"], {"all_phases": .5, "format_and_all_phases": .25})
        self.assertEqual(r["correct_final_with_failed_internal_phase"], 1)
        self.assertEqual(r["format_pass_with_failed_phase"], 2)
        self.assertEqual(r["claimed_validation_pass_with_failed_validation"], 1)
        self.assertEqual(r["severe_validation_failures"], 1)

    def test_all_phases_differ_from_individual_averages(self):
        r = summarize_review(review([item(str(i), (phase,)) for i, phase in enumerate(PHASE_KEYS)]))
        self.assertTrue(all(v == 5/6 for v in r["phase_accuracy"].values()))
        self.assertEqual(r["joint_accuracy"]["all_phases"], 0)

    def test_category_denominators(self):
        r = summarize_review(review([item("one"), item("two", ("validation",), language="sw", stress="trap")]))
        self.assertEqual(r["categories"]["language:en"]["items"], 1)
        self.assertEqual(r["categories"]["language:sw"]["all_phases"], 0)
        self.assertEqual(r["categories"]["stress_case:trap"]["format_and_all_phases"], 0)

    def test_equal_accuracy_hides_paired_regression(self):
        b = review([item("one"), item("two", ("final_answer",))])
        c = review([item("two"), item("one", ("final_answer",))], checkpoint="d")
        result = compare_reviews(b, c)
        self.assertEqual(result["phase_changes"]["final_answer"], 0)
        self.assertEqual(result["paired_transitions"]["final_answer"],
                         {"retained_pass": 0, "improved": 1, "regressed": 1, "retained_fail": 0})
        self.assertTrue(all(sum(v.values()) == 2 for v in result["paired_transitions"].values()))
        self.assertEqual(set(result["paired_transitions"]), set(REVIEW_METRICS))

    def test_existing_full_qualification_gate_unchanged(self):
        baseline = review([item("one", ("final_answer",), claimed=False)])
        candidate = review([item("one")], checkpoint="d")
        plan = {"schema": "mentra-reasoning-plan-v1", "stage": "full", "development_sha256": "b" * 64,
                "development_ids": ["one"], "baseline": baseline,
                "exit_thresholds": dict.fromkeys(("format", *PHASE_KEYS), 1)}
        def qualify(result):
            return qualification_reasons(plan, {"plan_sha256": digest(plan), "reasoning_review": result}, "d" * 64)
        reasons, comparison = qualify(candidate)
        self.assertEqual(reasons, [])
        self.assertEqual(comparison["paired_transitions"]["final_answer"]["improved"], 1)
        reasons, _ = qualify(review([item("one", ("final_answer",))], checkpoint="d"))
        self.assertIn("reasoning_final_correctness_did_not_improve", reasons)
        self.assertIn("reasoning_severe_validation_failure", reasons)

    def test_mismatched_categories_rejected(self):
        b = review([item("one")])
        with self.assertRaisesRegex(ValueError, "scopes differ"):
            compare_reviews(b, review([item("one", stress="trap")], checkpoint="d"))

    def test_mismatched_probe_rejected(self):
        b = review([item("one")])
        c = deepcopy(b); c["probe_sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "scopes differ"):
            compare_reviews(b, c)

    def test_evidence_required(self):
        r = review([item("one")]); r["items"][0]["evidence"]["validation"] = ""
        with self.assertRaisesRegex(ValueError, "needs evidence"):
            summarize_review(r)

    def test_duplicate_capture_rejected(self):
        r = review([item("one"), item("one")])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"capture.json"; p.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError, "duplicate item"):
                review_capture(p, [item("one")], "reviewer")

    def test_capture_format_and_hash_bound_to_same_bytes(self):
        raw = review([item("one", format_ok=False)])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"capture.json"; p.write_text(json.dumps(raw))
            bound = review_capture(p, [item("one", format_ok=True)], "reviewer")
            self.assertEqual(bound["capture_sha256"], hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertFalse(bound["items"][0]["format_ok"])
            self.assertEqual(summarize_review(bound)["joint_accuracy"]["format_and_all_phases"], 0)

    def test_duplicate_judgment_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"capture.json"; p.write_text(json.dumps(review([item("one")])))
            with self.assertRaisesRegex(ValueError, "exactly once"):
                review_capture(p, [item("one"), item("one")], "reviewer")


class LearningDiagnosticsTests(unittest.TestCase):
    def history(self):
        return [{"train": metrics(4, "a", 4), "development": metrics(5, "b", 5)},
                {"train": metrics(2, "a", 2), "development": metrics(3, "b", 3)}]

    def test_phase_trend_matched_receipts(self):
        h = self.history(); h[-1]["development"]["phase_losses"]["validation"] = 6
        result = diagnose_learning(h)
        self.assertEqual(result["status"], "effective_learning_signal")
        self.assertEqual(result["sample_scope"]["development"], "matched_receipts")
        self.assertEqual(result["phase_loss_trends"]["validation"]["development"]["change"], 1)
        self.assertEqual(result["phase_loss_trends"]["final_answer"]["development"]["change"], -2)

    def test_changed_sample_is_invalid(self):
        h = self.history(); h[-1]["development"]["source_sha256"] = "e" * 64
        self.assertEqual(diagnose_learning(h)["status"], "invalid_metrics")

    def test_changed_row_count_is_invalid(self):
        h = self.history(); h[-1]["train"]["rows"] += 1
        self.assertEqual(diagnose_learning(h)["status"], "invalid_metrics")

    def test_legacy_missing_receipts_not_fabricated(self):
        h = self.history()
        for row in h:
            for split in ("train", "development"):
                del row[split]["source_sha256"]
        r = diagnose_learning(h)
        self.assertEqual(r["sample_scope"]["development"], "unverified")
        self.assertEqual(r["phase_loss_trends"], {})

    def test_invalid_sample_does_not_replace_best_checkpoint(self):
        h = self.history(); h[-1]["development"]["tokens"] += 1
        control = {"best_development_loss": 5, "best_step": 1, "best_checkpoint": "step-00000001.pt",
                   "patience_count": 0, "learning_rate_scale": 1, "learning_rate_reductions": 0, "actions": []}
        c, diagnosis, action = update_learning_control(h, control, step=2, patience=3, min_delta=.01)
        self.assertEqual(action, "stop_invalid_metrics")
        self.assertEqual(c["best_checkpoint"], "step-00000001.pt")
        self.assertFalse(c["actions"][-1]["best_checkpoint_updated"])
        self.assertEqual(diagnosis["status"], "invalid_metrics")

    def test_overfitting_still_detected(self):
        h = self.history()
        h[1]["development"]["loss"] = 6
        h.append({"train": metrics(1, "a", 1), "development": metrics(7, "b", 7)})
        self.assertEqual(diagnose_learning(h)["status"], "overfitting")

    def test_invalid_numeric_evidence_stops(self):
        h = self.history(); h[-1]["development"]["loss"] = "invalid"
        control = {"best_development_loss": 5, "best_step": 1, "best_checkpoint": "step-00000001.pt",
                   "patience_count": 0, "learning_rate_scale": 1, "learning_rate_reductions": 0, "actions": []}
        c, _, action = update_learning_control(h, control, step=2, patience=3, min_delta=.01)
        self.assertEqual(action, "stop_invalid_metrics")
        self.assertEqual(c["best_step"], 1)


class MarkerFreeTemplateTests(unittest.TestCase):
    def setUp(self):
        from mentra.data.reasoning import PHASES
        self.labels = [label for _, label in PHASES]
        self.parts = ["Task requires addition; use the supplied operands.",
                      "Both operands are supplied; compute their sum.",
                      "2 + 2 = 4; check whether alternatives matter.",
                      "No alternative interpretation changes the sum.",
                      "Recomputed 2 + 2 = 4; deliver the result.",
                      "4."]

    def trajectory(self, parts=None):
        return "\n\n".join(f"{label}:\n{body}" for label, body in zip(self.labels, parts or self.parts))

    def test_v25_render_preserves_final_only(self):
        from mentra.data.reasoning_schema import render_final_output
        self.assertEqual(render_final_output(self.trajectory(), template_version="v2.5"), "4.")

    def test_v25_rejects_old_marker_even_with_complete_format(self):
        from mentra.data.reasoning_schema import render_final_output
        marked = [p + "\nPHASE OUTPUT Complete." for p in self.parts[:5]] + self.parts[5:]
        with self.assertRaisesRegex(ValueError, "prohibits PHASE OUTPUT"):
            render_final_output(self.trajectory(marked), template_version="v2.5")
        self.assertEqual(render_final_output(self.trajectory(marked), template_version="v2.4"), "4.")

    def test_v25_complete_loopback_not_partial_or_unannounced(self):
        from mentra.data.reasoning_schema import validate_passes
        first = list(enumerate(self.parts[:5]))
        first[-1] = (4, "Loop-back: correct the sum in a second pass.")
        repeated = [(i, "LOOP-BACK — SECOND PASS: " + self.parts[i]) for i in (2, 3, 4)]
        validate_passes(first + repeated + [(5, "4.")], template_version="v2.5")
        # MENTRA-020: Phase 4 stays inapplicable after correction; revalidation is mandatory.
        direct = [(2, "LOOP-BACK — SECOND PASS: correct arithmetic. Phase 4 remains not applicable."), repeated[-1]]
        validate_passes(first + direct + [(5, "4.")], template_version="v2.5")
        with self.assertRaisesRegex(ValueError, "ordered complete"):
            validate_passes(first + repeated[:1] + [(5, "4.")], template_version="v2.5")
        with self.assertRaisesRegex(ValueError, "preceding validation"):
            validate_passes(list(enumerate(self.parts[:5])) + repeated + [(5, "4.")], template_version="v2.5")

    def test_v25_rejects_preamble_and_empty_body(self):
        from mentra.data.reasoning_schema import render_final_output
        with self.assertRaises(ValueError):
            render_final_output("Private preamble\n" + self.trajectory(), template_version="v2.5")
        invalid = list(self.parts)
        invalid[2] = ""
        with self.assertRaises(ValueError):
            render_final_output(self.trajectory(invalid), template_version="v2.5")

    def test_v25_f2_normalizes_chronology_and_excludes_review(self):
        from mentra.data.reasoning import serialize_trajectory
        from mentra.data.reasoning_schema import normalize_generated_record, render_final_output
        headings = ["TASK ANALYSIS", "KNOWLEDGE CHECK", "STEP-BY-STEP REASONING",
                    "COMPARATIVE ANALYSIS", "VALIDATION"]
        row = {"id": "MENTRA-028", "dataset_version": "fixture", "template_version": "v2.5",
               "task_type": "Calculation", "stress_case": "clean", "language_in": "English",
               "language_out": "English", "difficulty": "easy", "length_bucket": "short",
               "user_prompt": "What is 2 + 2?", "internal_reasoning": "\n\n".join(
                   f"PHASE {i+1} — {heading}\n{self.parts[i]}" for i, heading in enumerate(headings)),
               "final_output": "4.", "validation_review": "DATASET REVIEW ONLY — fixture",
               "source_document": "fixture"}
        normalized = normalize_generated_record(row, split="train")
        serialized, _ = serialize_trajectory(normalized)
        self.assertNotIn("DATASET REVIEW ONLY", serialized)
        self.assertNotIn("PHASE OUTPUT", serialized)
        self.assertEqual(normalized["generation_metadata"]["template_version"], "v2.5")
        start = serialized.index("Intent Recognition:")
        self.assertEqual(render_final_output(serialized[start:], template_version="v2.5"), "4.")
        row["template_version"] = "v9"
        with self.assertRaisesRegex(ValueError, "unsupported"):
            normalize_generated_record(row, split="train")

if __name__ == "__main__":
    unittest.main()

