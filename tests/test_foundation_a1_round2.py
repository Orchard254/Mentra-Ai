"""Foundation V1 a1 round 2; no optimizer, no model, no baseline."""
import subprocess
import unittest
from mentra import foundation_harness as h


class Round2ZeroStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = h.protocol()
        cls.old, cls.new = cls.spec["skills"][:2]

    def row(self, skill, source="train"):
        split = h.split_for(skill)
        key = split.train[0] if source == "train" else split.selection[0]
        start = h.orders(key, skill["id"])[0]
        total = max(12, skill["min_prefix"] + 1)
        x, y = h.encode(skill, start, total)
        return {"origin_skill_id":skill["id"], "source_split":source,
                "start":start, "total":total, "x":x, "y":y, "offset":0}

    def test_clean_control(self):
        self.assertEqual(h.audit_training_batch(self.new,[self.row(self.new)])
                         ["verified_rows"], 1)
        print("ZERO_REHEARSAL_CLEAN_CONTROL_PASS")

    def test_negative_inject_old_shared_buffer_example(self):
        with self.assertRaisesRegex(AssertionError, "ZERO_REHEARSAL_VIOLATION_ROW_1"):
            h.audit_training_batch(self.new,[self.row(self.new),self.row(self.old)])
        print("NEGATIVE_CONTROL_OLD_SAMPLE_CAUSED_GATE_FAILURE")

    def test_negative_reused_eval_data(self):
        with self.assertRaisesRegex(AssertionError, "EVAL_OR_BUFFER_DATA_IN_TRAINING_ROW_0"):
            h.audit_training_batch(self.new,[self.row(self.new,"selection")])
        print("NEGATIVE_CONTROL_REUSED_EVAL_ROW_CAUSED_GATE_FAILURE")

    def test_negative_forged_provenance(self):
        stale = self.row(self.old)
        stale["origin_skill_id"] = self.new["id"]
        with self.assertRaises(AssertionError):
            h.audit_training_batch(self.new,[stale])
        print("NEGATIVE_CONTROL_FORGED_ORIGIN_CAUSED_GATE_FAILURE")

    def test_negative_missing_provenance(self):
        stale = self.row(self.new)
        del stale["origin_skill_id"]
        with self.assertRaisesRegex(AssertionError,"PROVENANCE_MISSING_ROW_0"):
            h.audit_training_batch(self.new,[stale])
        print("NEGATIVE_CONTROL_MISSING_PROVENANCE_CAUSED_GATE_FAILURE")

    def test_gap_purity_fixture(self):
        cases=[
            {"id":"handled","origin_skill_id":"S02","correct":True,"confidence":.99},
            {"id":"wrong","origin_skill_id":"S02","correct":False,"confidence":.90},
            {"id":"uncertain","origin_skill_id":"S02","correct":True,"confidence":.40},
        ]
        a=h.gap_fill_diagnostic(cases,cases[1:],.80)
        b=h.gap_fill_diagnostic(cases,cases,.80)
        self.assertEqual((a["needed_wrong_or_uncertain"],
                          a["already_correct_and_confident"]), (2,1))
        self.assertEqual(a["training_gap_purity"],1.0)
        self.assertEqual(b["unneeded_training_rows"],1)
        self.assertEqual(b["training_gap_purity"],2/3)
        print("GAP_PURITY_FIXTURE_PASS_NO_MODEL_MEASUREMENT")

    def test_scratch_identity_fixture(self):
        plan=h.scratch_reference_plan(4801,"S02")
        self.assertEqual(plan["scratch_initialization_seed"],480102)
        self.assertIn("same seed",plan["reference"])
        print("PAIRED_SCRATCH_PLAN_PASS_NO_SCRATCH_RUN")

    def test_non_gating_cue_cases_not_scores(self):
        cases=h.cue_ablation_cases(self.old,h.split_for(self.old).selection[:1],False)
        self.assertGreater(len(cases),0)
        self.assertTrue(all(row["cue_free_x"][1]==ord("?") for row in cases))
        self.assertTrue(all(row["scrambled_x"][1]==ord("1") for row in cases))
        self.assertTrue(all(row["original_x"][2:]==row["cue_free_x"][2:]
                            for row in cases))
        print("CUE_ABLATION_CASES_PREPARED_NOT_EVALUATED")

    def test_frozen_threshold_blob(self):
        actual=subprocess.run(
            ["git","hash-object","benchmarks/foundation_v1_thresholds.json"],
            cwd=h.ROOT,capture_output=True,text=True,check=True).stdout.strip()
        self.assertEqual(actual,"9e29c876ec584a629da3aa2fc056b532be0d47bf")
        print("FROZEN_THRESHOLD_BLOB_PASS",actual)


if __name__=="__main__":
    unittest.main()
