"""Foundation a1 zero-optimizer behavioral tests; never call train_skill or any optimizer."""
import copy
import unittest
from mentra import foundation_harness as h


class FoundationA1ZeroOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = h.protocol()

    def _score(self, accuracy=.98):
        return {"accuracy": accuracy, "n":100,
                "by_length":{"12":{"accuracy":accuracy,"n":100}}}

    def test_amendment_overrides_cost_gates_without_editing_original_protocol(self):
        a = self.spec["a1"]
        self.assertEqual(a["version"], "FOUNDATION_V1_A1")
        self.assertEqual(a["costs"]["gating"], ["examples_seen","optimizer_steps"])
        self.assertIsNone(self.spec["breakthrough"]["maximum_marginal_wall_seconds_ratio_to_scratch"])
        self.assertIsNone(self.spec["breakthrough"]["maximum_marginal_trainable_slots_ratio_to_scratch"])
        self.assertTrue(self.spec["breakthrough"]["both_cost_dimensions_jointly_required"])

    def test_all_five_arms_fail_closed_to_optimizer_authorization(self):
        manifests = [
            h.prepare_arm("naive"),
            h.prepare_arm("gap_only", confidence_threshold=.80),
            h.prepare_arm("frozen_base_adapter",adapter_parameter_slots=256),
            h.prepare_arm("importance_regularized",importance_source="frozen_fisher"),
            h.prepare_arm("replay_reference",old_training_examples=10),
        ]
        self.assertEqual([x["arm"] for x in manifests],list(h.ARM_NAMES))
        self.assertTrue(all(x["optimizer_steps"]==0 and x["requires_future_authorization"]
                            for x in manifests))
        self.assertFalse(manifests[-1]["breakthrough_candidate"])
        with self.assertRaisesRegex(ValueError, "ZERO_REHEARSAL_VIOLATION"):
            h.prepare_arm("gap_only", confidence_threshold=.8,old_training_examples=1)
        with self.assertRaisesRegex(ValueError, "GAP_CONFIDENCE_THRESHOLD_REQUIRED"):
            h.prepare_arm("gap_only")

    def test_forgetting_negative_control_fails_gate_and_clean_control_passes(self):
        old={"T1":self._score(), "T2":self._score()}
        self.assertEqual(h.retained_or_fail(old, copy.deepcopy(old), self.spec)["label"],
                         "RETAINED")
        forgotten=copy.deepcopy(old)
        forgotten["T2"]["accuracy"]=.50
        with self.assertRaisesRegex(AssertionError,
                                    "RETENTION_GATE_FAILED_FORGETTING_DETECTED"):
            h.retained_or_fail(old, forgotten, self.spec)

    def test_gap_only_selects_wrong_or_uncertain_and_never_old(self):
        rows=[
            {"id":"a","correct":True,"confidence":.99},
            {"id":"b","correct":False,"confidence":.99},
            {"id":"c","correct":True,"confidence":.40},
            {"id":"b","correct":False,"confidence":.99},
        ]
        answer=h.choose_gap_examples(rows,.80)
        self.assertEqual(answer["selected_ids"],["b","c"])
        self.assertEqual(answer["duplicate_candidate_ids"],1)
        self.assertEqual(answer["gap_fill_efficiency"],2/3)
        with self.assertRaisesRegex(AssertionError,"ZERO_REHEARSAL_VIOLATION"):
            h.choose_gap_examples([{"id":"old","correct":False,"confidence":0,
                                    "old_skill":True}],.80)

    def test_understanding_cannot_be_certified_by_shortcut_or_missing_probe(self):
        score=self._score()
        self.assertEqual(h.full_mastery_gate(score,score,self.spec,None,None,0)["label"],
                         "UNDERSTANDING_PROBES_MISSING")
        probes={key:{"valid":True,"n":100,**self._score()}
                for key in self.spec["a1"]["understanding"]["probes"]}
        controls={key:{"fixed_lookback":self._score(),"lookup":self._score(.1)}
                  for key in probes}
        result=h.full_mastery_gate(score,score,self.spec,probes,controls,0)
        self.assertEqual(result["label"],"UNDERSTANDING_NOT_CERTIFIABLE_SHORTCUT_PASSES")
        self.assertFalse(result["pass"])

    def test_cost_strong_label_and_censor_safety(self):
        base={"right_censored":False,"examples_seen":100,"optimizer_steps":20,
              "trainable_parameters_touched":200, "parameter_update_events":4000,
              "wall_seconds":10, "cpu_seconds":9}
        small=dict(base,examples_seen=50,optimizer_steps=10,wall_seconds=200,
                   trainable_parameters_touched=1000)
        strong=h.scientific_cost_gate(small,base)
        self.assertTrue(strong["pass"])
        self.assertEqual(strong["label"],"STRONG_COST_WIN")
        self.assertEqual(strong["reported_only"]["wall_seconds"],20.0)
        this=dict(small,right_censored=True)
        self.assertEqual(h.scientific_cost_gate(this,base)["label"],
                         "INCONCLUSIVE_CENSORED")

    def test_ten_splits_have_zero_exact_full_sequence_overlap(self):
        for skill in self.spec["skills"]:
            self.assertEqual(h.confirm_zero_overlap_by_start_keys(skill)
                             ["exact_full_sequence_overlap"],0)

    def test_rehearsal_need_is_measured_not_invented(self):
        self.assertFalse(h.rehearsal_need(None)["verified"])
        self.assertFalse(h.rehearsal_need(1)["breakthrough_eligible"])
        self.assertTrue(h.rehearsal_need(0)["breakthrough_eligible"])


if __name__ == "__main__":
    unittest.main()
