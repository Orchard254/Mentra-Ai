"""V56 fail-closed cost accounting tests; zero optimizer, no fake native score."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark_v56_transfer_cost_dev import (
    validate_seeds, charge_cost, SOURCE_STEPS, FACTOR_BATCH,
    PRETRAINED_CHECKPOINTS, SCRATCH_CHECKPOINTS)


def stages():
    return [{'selected_teacher_labels': 8, 'right':128, 'coverage':128} for _ in range(6)]


class CostGate(unittest.TestCase):
    def test_only_existing_development_seeds_authorized(self):
        self.assertEqual(validate_seeds((64701,64702,64703)),(64701,64702,64703))
        for bad in [(64801,), (64802,), (64805,), (64704,), (64701,64701),
                    (True,), (), ('64701',), None]:
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                validate_seeds(bad)

    def test_source_pretraining_always_charged(self):
        p = charge_cost(pretrained=True, steps=50, stages=stages(),
                        training_seconds=5., source_seconds=12., source_qualified=True)
        s = charge_cost(pretrained=False, steps=50, stages=stages(),
                        training_seconds=5., source_seconds=12.)
        self.assertEqual(p['total_optimizer_steps'], 250)
        self.assertEqual(s['total_optimizer_steps'], 50)
        self.assertEqual(p['source_labeled_presentations'], 6400)
        self.assertEqual(s['source_labeled_presentations'], 0)
        self.assertEqual(p['total_training_cpu_seconds'], 17.)
        self.assertEqual(s['total_training_cpu_seconds'], 5.)
        self.assertEqual(p['anchor_pseudo_presentations'], 4*50*FACTOR_BATCH)

    def test_teacher_annotation_and_law_labels_remain_counted(self):
        x=charge_cost(pretrained=False,steps=1,stages=stages(),training_seconds=0.)
        self.assertEqual(x['action_triplet_requests'],512)
        self.assertEqual(x['verifier_one_bit_requests'],512)
        self.assertEqual(x['downstream_current_task_labels'],48)
        self.assertEqual(x['factor_state_truth_labels_supplied_to_optimizer'],0)
        self.assertEqual(x['old_task_labeled_rehearsal'],0)

    def test_expensive_nonoptimizer_phases_are_charged(self):
        p = charge_cost(pretrained=True, steps=50, stages=stages(),
                        training_seconds=5.0, source_seconds=12.0,
                        graph_seconds=2.0, arm_seconds=9.0,
                        source_qualified=True)
        self.assertEqual(p['total_training_cpu_seconds'], 17.0)
        self.assertEqual(p['graph_construction_cpu_seconds'], 2.0)
        self.assertEqual(p['arm_cpu_seconds_including_eval_and_calibration'], 9.0)
        self.assertEqual(p['measured_partial_pipeline_cpu_seconds'], 23.0)
        scratch = charge_cost(pretrained=False, steps=50, stages=stages(),
                              training_seconds=5.0, source_seconds=12.0,
                              graph_seconds=2.0, arm_seconds=9.0)
        self.assertEqual(scratch['measured_partial_pipeline_cpu_seconds'], 11.0)
        self.assertIsNone(charge_cost(pretrained=False, steps=0, stages=stages(),
                                      training_seconds=0.0)['measured_partial_pipeline_cpu_seconds'])
        for bad in (-1, True, 'x'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                charge_cost(pretrained=False, steps=1, stages=stages(),
                            training_seconds=1.0, graph_seconds=bad)

    def test_unqualified_source_refused(self):
        with self.assertRaisesRegex(ValueError, 'UNQUALIFIED_SOURCE'):
            charge_cost(pretrained=True, steps=50, stages=stages(),
                        training_seconds=1., source_qualified=False)

    def test_bad_cost_fields_refused(self):
        for kw in [{'steps':-1}, {'steps':True}, {'training_seconds':-1.},
                   {'stages':stages()[:5]}, {'stages': [dict(selected_teacher_labels=True)]*6},
                   {'pretrained':1}]:
            args=dict(pretrained=False,steps=1,stages=stages(),training_seconds=1.)
            args.update(kw)
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                charge_cost(**args)

    def test_checkpoint_protocol_fixed_before_evaluation(self):
        self.assertEqual(PRETRAINED_CHECKPOINTS,(0,1,5,10,20,50,100))
        self.assertEqual(SCRATCH_CHECKPOINTS,(0,1,5,10,20,50,100,200,250))
        self.assertEqual(SOURCE_STEPS,200)

if __name__=='__main__':unittest.main()
