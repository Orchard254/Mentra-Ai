"""Zero-optimizer self-tests. No baseline or any training runs are permitted here."""
import copy
import unittest
from unittest.mock import patch

from mentra import foundation_harness as h


class FoundationV1ZeroStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = h.protocol()
        cls.skills = cls.spec["skills"]

    def test_skills_and_two_families_primary(self):
        self.assertEqual(len(self.skills), 10)
        self.assertEqual(len({s["cue"] for s in self.skills}), 10)
        self.assertEqual({s["family"] for s in self.skills[:5]},
                         {"periodic", "modular_recurrence"})
        self.assertEqual(self.spec["chain"]["primary"],
                         [x["id"] for x in self.skills[:5]])

    def test_splits_deterministic_no_train_start_tuple_leakage(self):
        for skill in self.skills:
            s = h.split_for(skill)
            self.assertEqual(s, h.split_for(skill))
            self.assertEqual(set(s.train) & set(s.heldout_all), set())
            self.assertEqual(set(s.selection) & set(s.sealed), set())
            self.assertGreater(len(s.selection), 0)
            self.assertEqual(len(s.selection), len(s.sealed))
            self.assertEqual(len({x for key in s.train for x in key}), 12)
            for key in s.selection:
                for ordered in h.orders(key, skill["id"]):
                    self.assertEqual("".join(sorted(ordered)), key)

    def test_recurrence_vs_periodic_are_distinct_formulas(self):
        periodic = self.skills[0]
        recurring = self.skills[1]
        self.assertEqual(h.payload(periodic, "ab", 8), "abababab")
        seq = h.payload(recurring, "bc", 12)
        self.assertEqual(seq[:2], "bc")
        for i in range(2, len(seq)):
            self.assertEqual(h.ALPHABET.index(seq[i]),
                             (h.ALPHABET.index(seq[i-2]) +
                              h.ALPHABET.index(seq[i-1])) % 12)
        self.assertNotEqual(seq, "bc" * 6)

    def test_no_target_leakage_mask_and_context(self):
        for skill in self.skills:
            for total in (skill["min_prefix"]+1, 24, 48, 63):
                if total < skill["min_prefix"]+1:
                    continue
                key = h.split_for(skill).selection[0]
                start = h.orders(key, skill["id"])[0]
                x, y = h.encode(skill, start, total)
                self.assertEqual(len(x), total+1)
                self.assertLessEqual(len(x), 64)
                self.assertEqual(x[0], ord("~"))
                self.assertEqual(x[1], ord(skill["cue"]))
                self.assertEqual(y[-1], ord(h.payload(skill, start, total)[-1]))
                masked = h.masked_target_indices(skill, total)
                self.assertEqual(masked[0], 1+skill["min_prefix"])
                self.assertTrue(all(i not in masked for i in range(2)))
            self.assertEqual(h.eval_lengths(skill, True), range(48,64))

    def test_fixed_sealed_never_in_selection(self):
        for skill in self.skills:
            split = h.split_for(skill)
            small = h.case_specs(skill, split.selection, False)
            large = h.case_specs(skill, split.selection, True)
            self.assertGreater(len(small), 0)
            self.assertGreater(len(large), 0)
            self.assertTrue(all(len(x) <= 64 and off + len(x) <= 64
                                for _,x,_,off in small + large))
            self.assertTrue(all(48 <= n <= 63 for n,_,_,_ in large))

    def _score(self, rate=0.98, low_length=None):
        scores = {str(n): {"accuracy":rate,"correct":98,"n":100} for n in range(7,25)}
        if low_length is not None:
            scores[str(low_length)] = {"accuracy":0.79,"correct":79,"n":100}
        return {"accuracy":rate,"correct":98*len(scores),"n":100*len(scores),
                "by_length":scores}

    def test_threshold_and_one_bad_length(self):
        self.assertTrue(h.passes_mastery(self._score(.98), self._score(.98), self.spec))
        self.assertFalse(h.passes_mastery(self._score(.94), self._score(.98), self.spec))
        self.assertFalse(h.passes_mastery(self._score(.98,7), self._score(.98), self.spec))

    def test_eleven_grid_streak_and_reset(self):
        grid = [(250*(i+1), True) for i in range(11)]
        self.assertEqual(h.streak_acquisition(grid, self.spec), 250)
        self.assertIsNone(h.streak_acquisition(grid[:10], self.spec))
        altered = grid[:5] + [(1500,False)] + [(250*i,True) for i in range(7,18)]
        self.assertEqual(h.streak_acquisition(altered, self.spec), 1750)
        with self.assertRaisesRegex(AssertionError, "GRID_NOT_CONTIGUOUS"):
            h.streak_acquisition([(250,True),(750,True)],self.spec)

    def test_forgetting_injected_on_purpose_detected(self):
        old = {"T1":self._score(.98),"T2":self._score(.98)}
        unchanged = copy.deepcopy(old)
        self.assertEqual(h.retention_check(old, unchanged, self.spec)["label"], "RETAINED")
        corrupted = copy.deepcopy(unchanged)
        corrupted["T2"]["accuracy"] = .70
        result = h.retention_check(old, corrupted, self.spec)
        self.assertFalse(result["retained"])
        self.assertEqual(result["label"], "FORGETTING_DETECTED")
        slight_drop = copy.deepcopy(old)
        slight_drop["T1"]["accuracy"] = .955  # still >= .95 but > .02 below .98
        self.assertEqual(h.retention_check(old, slight_drop,self.spec)["label"],
                         "FORGETTING_DETECTED")
        tiny_length_corruption = copy.deepcopy(old)
        tiny_length_corruption["T1"]["by_length"]["7"]["accuracy"] = .89
        self.assertEqual(h.retention_check(old,tiny_length_corruption,self.spec)["label"],
                         "FORGETTING_DETECTED")

    def test_censored_comparisons_are_never_imputed(self):
        a = {"right_censored":True,"examples_seen":60000,"optimizer_steps":2400,
             "trainable_parameters_touched":254592,"parameter_update_events":611020800,
             "wall_seconds":60.0,"cpu_seconds":60.0}
        b = dict(a,right_censored=False,examples_seen=15000,optimizer_steps=600)
        self.assertEqual(h.cost_ratio(a,b)["status"],"INCONCLUSIVE_CENSORED")
        self.assertIsNone(h.cost_ratio(a,b)["ratios"])
        a["right_censored"] = False
        self.assertEqual(h.cost_ratio(a,b)["ratios"]["examples_seen"], 4.)

    def test_cumulative_cost_includes_pretraining(self):
        phase = {"examples_seen":500,"optimizer_steps":20,
                 "trainable_parameters_touched":100, "parameter_update_events":2000,
                 "wall_seconds":2.,"cpu_seconds":1.}
        prior = dict(phase,examples_seen=100,optimizer_steps=4,
                     trainable_parameters_touched=50,parameter_update_events=200)
        summed = h.sum_costs([phase,phase],prior)
        self.assertEqual(summed["examples_seen"],1100)
        self.assertEqual(summed["optimizer_steps"],44)
        self.assertEqual(summed["parameter_update_events"],4200)
        self.assertEqual(summed["sum_trainable_parameter_slots_per_phase"],250)

    def test_outcome_level_control_accepts_float_noise_not_scientific_drift(self):
        original = {"durable":True,"first_pass_examples":4000,
                    "terminal_T1":.97,"terminal_T2":.96}
        rerun = dict(original,first_pass_examples=4250,terminal_T2=.945)
        self.assertTrue(h.outcome_level_control(original,rerun,self.spec)["pass"])
        rerun["durable"] = False
        self.assertFalse(h.outcome_level_control(original,rerun,self.spec)["pass"])
        rerun["durable"] = True
        rerun["terminal_T2"] = .93
        self.assertIn("TERMINAL_T2_EXCEEDS_0.02",
                      h.outcome_level_control(original,rerun,self.spec)["errors"])

    def test_no_owner_approval_no_model_setup_no_optimizer(self):
        # Explicitly injected mock crashes if a model/training method is reached.
        with patch.object(h,"new_model",side_effect=AssertionError("MODEL_CREATED_UNAUTHORIZED")):
            with patch.object(h,"train_skill",side_effect=AssertionError("OPTIMIZER_UNAUTHORIZED")):
                with self.assertRaisesRegex(PermissionError,"BASELINE_BLOCKED_OWNER_APPROVAL_REQUIRED"):
                    h.run_naive_baseline(4701)
        with patch.dict("os.environ", {"MENTRA_FOUNDATION_OWNER_APPROVAL":h.ALLOWED_APPROVAL}):
            with self.assertRaisesRegex(PermissionError,"BASELINE_BLOCKED_PROTOCOL_HASH_REQUIRED"):
                h.run_naive_baseline(4701,owner_approval=h.ALLOWED_APPROVAL)

    def test_primary_seal_is_decided_at_fifth_skill_not_extension(self):
        records = [{"skill":s["id"],"active":{"right_censored":False}}
                   for s in self.skills[:5]]
        self.assertTrue(h.primary_chain_ready(records,self.spec))
        records.append({"skill":"S06","active":{"right_censored":True}})
        self.assertTrue(h.primary_chain_ready(records,self.spec))
        records[4]["active"]["right_censored"] = True
        self.assertFalse(h.primary_chain_ready(records,self.spec))

    def test_model_signature_static_and_no_checkpoint_writes(self):
        c=self.spec["model"]
        self.assertEqual((c["vocab_size"],c["context_size"],c["n_layers"],
                          c["n_heads"],c["d_model"],c["parameters"]),
                         (256,64,2,4,96,254592))
        self.assertTrue(self.spec["infrastructure"]["model_weight_saves"] is False)


if __name__ == "__main__":
    unittest.main()
