"""Foundation V1 amendment a2/round 3 pure-function tests: NO model or optimizer."""
import json
import unittest
from mentra import foundation_harness as h
from mentra.foundation_a1_ambiguity_preflight import SKILLS, audit_pair


class Round3A2NoTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = h.protocol()
        cls.seeds = cls.spec["seeds"]["fresh_confirmation"]

    def cost(self, censored=False, examples=10000, steps=400):
        return {"right_censored": censored, "examples_seen": examples,
                "optimizer_steps": steps,
                "trainable_parameters_touched": 100,
                "parameter_update_events": 40000,
                "wall_seconds": 10, "cpu_seconds": 9,
                "acquisition_examples": (examples - 2500 if not censored else None),
                "acquisition_steps": (steps - 100 if not censored else None)}

    def seeds_with(self, passing=10):
        rows = []
        for i, seed in enumerate(self.seeds):
            ok = i < passing
            rows.append({"seed": seed, "mastery": {"pass": ok},
                         "retention": True, "zero_rehearsal": True,
                         "marginal_cost": {"pass": True},
                         "cumulative_cost": True})
        return rows

    def test_cost_effective_bar_and_acquisition_reporting_only(self):
        c = self.cost(examples=5000, steps=200)
        s = self.cost(examples=10000, steps=400)
        result = h.scientific_cost_gate(c, s, self.spec)
        self.assertTrue(result["pass"])
        self.assertEqual(result["label"], "STRONG_COST_WIN")
        self.assertAlmostEqual(result["reported_only"]["acquisition_examples_ratio"], 2500/7500)
        self.assertAlmostEqual(result["reported_only"]["acquisition_steps_ratio"], 100/300)
        self.assertEqual(0.8*937.5-500, 250)
        self.assertEqual(0.5*3000-1250, 250)

    def test_candidate_censored_fails_including_when_scratch_observed(self):
        result = h.scientific_cost_gate(self.cost(censored=True), self.cost(), self.spec)
        self.assertFalse(result["pass"])
        self.assertEqual(result["status"], "CANDIDATE_CENSORED_FAIL")

    def test_both_censored_fails_inconclusive(self):
        result = h.scientific_cost_gate(self.cost(censored=True),
                                        self.cost(censored=True), self.spec)
        self.assertFalse(result["pass"])
        self.assertEqual(result["label"], "INCONCLUSIVE_BOTH_CENSORED")

    def test_scratch_censored_candidate_bounded_pass_both_dimensions(self):
        c = self.cost(examples=48000, steps=1920)
        s = self.cost(censored=True, examples=60000, steps=2400)
        result = h.scientific_cost_gate(c, s, self.spec)
        self.assertTrue(result["pass"])
        self.assertEqual(result["label"], "PASS_BOUNDED_SCRATCH_CENSORED")
        self.assertIsNone(result["ratios"])
        self.assertTrue(result["scratch_cost_is_lower_bound"])

    def test_scratch_censored_candidate_above_either_bound_fails(self):
        s = self.cost(censored=True, examples=60000, steps=2400)
        for ex, st in ((48001, 1920), (48000, 1921)):
            self.assertFalse(h.scientific_cost_gate(
                self.cost(examples=ex, steps=st), s, self.spec)["pass"])

    def test_seed_tally_eight_pass(self):
        result = h.seed_tally(self.seeds_with(8), self.spec)
        self.assertTrue(result["pass"])
        self.assertEqual((result["passing_seeds"], result["denominator"]), (8, 10))

    def test_seed_tally_seven_fails(self):
        result = h.seed_tally(self.seeds_with(7), self.spec)
        self.assertFalse(result["pass"])
        self.assertEqual(result["failing_seeds"], 3)

    def test_seed_tally_censored_candidate_stays_denominator(self):
        rows = self.seeds_with(8)
        rows[0]["candidate_right_censored"] = True
        result = h.seed_tally(rows, self.spec)
        self.assertFalse(result["pass"])
        self.assertEqual((result["passing_seeds"], result["denominator"]), (7, 10))

    def test_seed_tally_under_ten_is_inconclusive_even_when_eight_pass(self):
        rows = self.seeds_with(10)[:8]
        result = h.seed_tally(rows, self.spec)
        self.assertFalse(result["pass"])
        self.assertEqual(result["label"], "INCONCLUSIVE_INSUFFICIENT_SEEDS")

    def test_seed_tally_missing_any_gate_is_fail(self):
        rows = self.seeds_with(8)
        del rows[0]["retention"]
        result = h.seed_tally(rows, self.spec)
        self.assertFalse(result["pass"])
        self.assertIn("retention", result["failure_by_seed"][str(self.seeds[0])])

    def test_seed_tally_duplicate_seed_fails(self):
        rows = self.seeds_with(10)
        rows[-1]["seed"] = rows[0]["seed"]
        result = h.seed_tally(rows, self.spec)
        self.assertFalse(result["pass"])
        self.assertEqual(result["label"], "FAIL_INVALID_FRESH_SEED_SET")

    def test_preflight_joint_zero_vs_either_scored_divergence(self):
        pair = audit_pair(SKILLS[1], SKILLS[6])  # S02/S07
        self.assertEqual(pair["contradictory_scored_prefixes"], 0)
        self.assertEqual(pair["cue_resolved_either_scored_divergences"], 4)

    def test_gap_share_reported_next_to_purity(self):
        rows = [{"id":"need", "origin_skill_id":"S02", "correct":False, "confidence":.99},
                {"id":"handled", "origin_skill_id":"S02", "correct":True, "confidence":.99}]
        report = h.gap_fill_diagnostic(rows, rows[:1], .80)
        self.assertEqual(report["needed_screen_share"], .5)
        self.assertTrue(report["purity_informative"])
        all_need = h.gap_fill_diagnostic(rows[:1], rows[:1], .80)
        self.assertFalse(all_need["purity_informative"])

    def test_rotated_cue_never_relabels_original_target(self):
        skill = self.spec["skills"][0]
        row = h.cue_ablation_cases(skill, h.split_for(skill).selection[:1], False)[0]
        self.assertEqual(row["original_x"][2:], row["scrambled_x"][2:])
        self.assertEqual(row["scrambled_x"][1], ord("1"))
        self.assertEqual(row["rotated_skill_id"], "S02")

    def test_a2_unapproved_and_frozen_reference_unchanged(self):
        data = json.loads((h.ROOT/"benchmarks/foundation_v1_amendment_a2.json").read_text())
        self.assertFalse(data["owner_approved"])
        self.assertFalse(data["training_authorized"])
        self.assertEqual(data["frozen_threshold_blob"], "9e29c876ec584a629da3aa2fc056b532be0d47bf")
        self.assertEqual(self.spec["a1"]["costs"]["marginal_max_ratio"], .8)


if __name__ == "__main__":
    unittest.main()
