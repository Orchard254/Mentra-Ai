"""V34 scoped tests: all training seeds and truth sources restricted to DEVELOPMENT."""
import unittest
import torch
from mentra.selective_skill_reuse import (
    DEV_SEEDS,FRESH_SEEDS,TASKS,MEANINGS,ARMS,TRAIN_STEPS,REUSE_MIN_FRAC,
    pair_partition,examples,answer_of,encode_stage,GrowingPointer,find_reusable,
    run_seed,study,novel_surface_probes,digest,
)
from mentra.compositional_language import N_NOUNS,Sentence,TRAIN_SENTENCES,VAL_SENTENCES,TEST_SENTENCES


class SelectiveSkillReuseTests(unittest.TestCase):
    def test_reserved_seeds_do_not_overlap(self):
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual((len(DEV_SEEDS),len(FRESH_SEEDS)),(3,5))

    def test_exact_stages_and_manually_distinct_novel_tasks(self):
        self.assertEqual((len(TASKS),len(set(TASKS)),len(set(MEANINGS))),(11,11,7))
        self.assertEqual(TASKS[6],'FIRST_NOUN')
        self.assertEqual(TASKS[8],'SECOND_NOUN')

    def test_balanced_disjoint_pair_splits(self):
        for seed in DEV_SEEDS:
            p=pair_partition(seed)
            self.assertFalse(p['teacher_used'])
            for part, expected in (('train',32),('val',8),('test',16)):
                pairs=p[part]
                self.assertEqual(len(pairs),expected)
                self.assertEqual(len(set(pairs)),expected)
                self.assertEqual({a for a,b in pairs},set(range(N_NOUNS)))
                self.assertEqual({b for a,b in pairs},set(range(N_NOUNS)))
            self.assertFalse(set(p['train'])&set(p['val']))
            self.assertFalse(set(p['train'])&set(p['test']))
            self.assertFalse(set(p['val'])&set(p['test']))

    def test_unique_sentence_sets(self):
        seed=DEV_SEEDS[0]
        for part,count in (('train',TRAIN_SENTENCES),('val',VAL_SENTENCES),('test',TEST_SENTENCES)):
            x=examples(seed,part,count)
            self.assertEqual(len(x),count)
            self.assertEqual(len(set(x)),count)

    def test_alias_targets_match_original(self):
        s=examples(DEV_SEEDS[0],'train',TRAIN_SENTENCES)
        for alias,original in ((5,0),(7,2),(9,4),(10,1)):
            a,ay,_=encode_stage(s,alias)
            b,by,_=encode_stage(s,original)
            self.assertTrue(bool((ay==by).all()))
            self.assertTrue(bool((a[:,:-1]==b[:,:-1]).all()))
            self.assertTrue(bool((a[:,-1]!=b[:,-1]).all()))

    def test_new_tasks_differ_from_old_roles_for_passive(self):
        passive=Sentence(0,1,2,1,1,0)
        self.assertNotEqual(answer_of(passive,0),answer_of(passive,6))
        self.assertNotEqual(answer_of(passive,1),answer_of(passive,8))
        active=Sentence(0,1,2,0,1,0)
        self.assertEqual(answer_of(active,0),answer_of(active,6))

    def test_answer_is_unambiguous_copy_of_five_slots(self):
        data=examples(DEV_SEEDS[0],'train',TRAIN_SENTENCES)
        for skill in range(len(TASKS)):
            xs,targets,answers=encode_stage(data,skill)
            self.assertEqual(tuple(xs.shape),(256,8))
            self.assertTrue(bool(((xs[:,2:7]==answers[:,None]).sum(-1)==1).all()))
            self.assertTrue(bool((targets>=0).all() and (targets<=4).all()))

    def test_frozen_base_after_skill_one_and_old_route_hashes(self):
        seed=DEV_SEEDS[0]
        r=run_seed(seed,'selective')
        self.assertTrue(r['base_frozen_after_first'])
        self.assertTrue(r['old_route_digests_stable'])
        self.assertEqual(r['net_forgetting'],0)
        self.assertTrue(all(v['old_example_rows_replayed']==0 for v in r['stages']))
        self.assertTrue(all(not v['test_truth_used_for_routing'] for v in r['stages']))

    def test_dev_seed_routes_at_full_training_budget(self):
        x=run_seed(DEV_SEEDS[0],'selective')
        self.assertEqual(x['reused'],4)
        self.assertEqual(x['allocated_routes'],7)
        self.assertEqual(x['false_reuse'],0)
        self.assertEqual(x['steps'],7*TRAIN_STEPS)
        self.assertEqual(x['verification_label_checks'],len(TASKS)*(256+96))

    def test_undertrained_route_can_falsely_reuse(self):
        x=run_seed(DEV_SEEDS[0],'selective',step_cap=20)
        # Negative diagnostic: an unmastered AGENT can behave like FIRST_NOUN.
        self.assertGreater(x['false_reuse'],0)
        self.assertLess(x['final_correct'],x['final_possible'])

    def test_reuse_vs_always_new_matched_accuracy_and_supervision(self):
        a=run_seed(DEV_SEEDS[0],'selective')
        b=run_seed(DEV_SEEDS[0],'always_new')
        self.assertEqual(a['final_correct'],b['final_correct'])
        self.assertEqual(a['verification_label_checks'],b['verification_label_checks'])
        self.assertEqual(a['allocated_routes'],7)
        self.assertEqual(b['allocated_routes'],11)
        self.assertEqual(b['steps']-a['steps'],4*TRAIN_STEPS)
        self.assertLess(a['model_parameter_count'],b['model_parameter_count'])

    def test_oracle_is_only_an_upper_bound_control(self):
        a=run_seed(DEV_SEEDS[0],'selective')
        o=run_seed(DEV_SEEDS[0],'oracle')
        self.assertEqual((a['reused'],a['final_correct'],a['steps']),
                         (o['reused'],o['final_correct'],o['steps']))

    def test_nominally_new_vocabulary_is_untrained_as_noun(self):
        x=run_seed(DEV_SEEDS[0],'selective')
        self.assertTrue(all(q['labels_used_for_training_or_route_selection']==0
                            for q in x['surface_ood_diagnostics'].values()))
        self.assertEqual(x['surface_ood_diagnostics']['AGENT']['possible'],128)

    def test_unobserved_truth_shift_defeats_current_label_only_router(self):
        x=run_seed(DEV_SEEDS[0],'selective')
        p=x['coherent_unobserved_shift']
        self.assertTrue(p['visible_evidence_identical_to_agent'])
        self.assertTrue(p['has_confident_reuse'])
        self.assertFalse(p['used_future_labels_for_routing'])
        self.assertLess(p['correct_after_unobserved_truth_shift'],128)

    def test_reject_invalid_seeds(self):
        with self.assertRaises(ValueError):run_seed(9999,'selective')
        with self.assertRaises(ValueError):run_seed(DEV_SEEDS[0],'unknown')
        with self.assertRaises(ValueError):study((DEV_SEEDS[0],DEV_SEEDS[0]))

if __name__=='__main__':unittest.main()
