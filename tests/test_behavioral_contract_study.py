"""V37 development-only guards; never execute registered fresh seeds here."""
import unittest
from mentra.behavioral_contract_study import dataset, select_32, source_agent_pointer, run_case, DEV_SEEDS

class BehavioralContractStudyTests(unittest.TestCase):
    def test_partition_and_grammar_form_counts(self):
        seed=DEV_SEEDS[0]
        pools={p:dataset(seed,p) for p in ('train','val','test')}
        self.assertEqual([len(pools[p]) for p in ('train','val','test')],[256,96,128])
        self.assertTrue({(s.agent,s.patient) for s in pools['train']}.isdisjoint(
                        {(s.agent,s.patient) for s in pools['val']}))
        self.assertTrue({(s.agent,s.patient) for s in pools['train']}.isdisjoint(
                        {(s.agent,s.patient) for s in pools['test']}))
        schedule=select_32({p:[s.tokens() for s in pools[p]] for p in ('train','val')},seed)
        observed={tuple(pools[p][i].tokens()[k] for k in (1,3,5,6))
                  for p in ('train','val') for i in schedule[p]}
        self.assertEqual((len(schedule['train']),len(schedule['val']),len(observed)),(24,8,32))

    def test_alias_teacher_kind_not_in_rng_seed(self):
        seed=DEV_SEEDS[0]
        a=run_case(seed,'REPEAT','quality96')
        b=run_case(seed,'FUTURE_TRUTH_SHIFT','quality96')
        self.assertEqual(a['labels_queried'],b['labels_queried'])
        self.assertEqual(a['certificate'],b['certificate'])

    def test_exact_rejects_known_rare_exception(self):
        for seed in DEV_SEEDS:
            a=run_case(seed,'NOUN_EXCEPTION','exact')
            self.assertEqual(a['decision'],'LEARN_NEW')
            self.assertFalse(a['accepts_not_exact'])

    def test_unseen_input_requires_representation_not_train(self):
        for case in ('UNSEEN_NOUN','UNSEEN_VOICE'):
            for arm in ('exact','quality96','full96'):
                x=run_case(DEV_SEEDS[0],case,arm)
                self.assertEqual(x['decision'],'EXPAND_REPRESENTATION')
                self.assertIsNone(x['projected_main_unique_labels_if_new'])
                self.assertEqual(x['labels_queried'],0)

    def test_truth_shift_is_not_solved_by_current_data(self):
        for arm in ('exact','quality96','full96'):
            x=run_case(DEV_SEEDS[0],'FUTURE_TRUTH_SHIFT',arm)
            self.assertEqual(x['decision'],'REUSE')
            self.assertGreater(x['potential_heldout_wrong_if_reused'],0)

if __name__=='__main__':unittest.main()
