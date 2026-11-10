import copy,unittest
import torch
from mentra.native_relational_chain import RoutedMentra,digest
from mentra.native_lora_factors import toggle_involution
from mentra.native_layer_transplant import (
    DEV_SEEDS,FRESH_SEEDS,GROUPS,ARMS,examples,triplets,make_arm_model,group_digest,
    copy_native_group,exact_model_difference,study_seed,study,
)

class NativeLayerTransplantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_seeds_and_arm_names(self):
        self.assertEqual(len(DEV_SEEDS),3)
        self.assertEqual(len(FRESH_SEEDS),5)
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual(len(GROUPS),4)
        self.assertEqual(len(ARMS),10)
        self.assertEqual(len(set(ARMS)),10)

    def test_invalid_groups_and_arms_rejected(self):
        m=RoutedMentra(DEV_SEEDS[0]);m.add_route(DEV_SEEDS[0],0)
        with self.assertRaises(ValueError):group_digest(m,'bad')
        with self.assertRaises(ValueError):copy_native_group(m,m,'bad')
        with self.assertRaises(ValueError):make_arm_model(m,m,'bad')

    def test_source_is_not_modified_by_transplants(self):
        seed=DEV_SEEDS[0]
        donor=RoutedMentra(seed);donor.add_route(seed,0)
        target=copy.deepcopy(donor)
        with torch.no_grad():donor.native.token_embedding.weight.add_(.123)
        src_sha=digest(donor.native.parameters())
        for g in GROUPS:
            candidate=copy_native_group(copy.deepcopy(target),donor,g)
            self.assertEqual(group_digest(candidate,g),group_digest(donor,g))
            self.assertEqual(digest(donor.native.parameters()),src_sha)

    def test_weight_group_isolation_both_directions(self):
        seed=DEV_SEEDS[0];initial=RoutedMentra(seed);initial.add_route(seed,0)
        source=copy.deepcopy(initial)
        with torch.no_grad():
            for p in source.native.parameters():p.add_(.2)
        initial_hash=digest(initial.native.parameters());source_hash=digest(source.native.parameters())
        for g in GROUPS:
            selected=make_arm_model(source,initial,'scratch_with_'+g)
            reversed=make_arm_model(source,initial,'source_reset_'+g)
            for h in GROUPS:
                self.assertEqual(group_digest(selected,h),group_digest(source if h==g else initial,h))
                self.assertEqual(group_digest(reversed,h),group_digest(initial if h==g else source,h))
        self.assertEqual(digest(initial.native.parameters()),initial_hash)
        self.assertEqual(digest(source.native.parameters()),source_hash)

    def test_full_baseline_copy(self):
        seed=DEV_SEEDS[0];initial=RoutedMentra(seed);initial.add_route(seed,0)
        with torch.no_grad():initial.native.position_embedding.weight.add_(.01)
        self.assertEqual(digest(make_arm_model(initial,initial,'source').native.parameters()),digest(initial.native.parameters()))
        self.assertEqual(digest(make_arm_model(initial,initial,'scratch').native.parameters()),digest(initial.native.parameters()))

    def test_train_group_difference_accounting(self):
        seed=DEV_SEEDS[0];initial=RoutedMentra(seed);initial.add_route(seed,0)
        source=copy.deepcopy(initial)
        with torch.no_grad():source.native.token_embedding.weight.add_(.1)
        x=exact_model_difference(source,initial)
        self.assertTrue(x['embeddings']['changed_by_source_training'])
        self.assertFalse(x['attention']['changed_by_source_training'])
        self.assertEqual(set(x),set(GROUPS))

    def test_all_interventions_involutive(self):
        seed=DEV_SEEDS[0];base=examples(seed,'train')
        for s in base[:30]:
            for action in range(4):
                self.assertEqual(toggle_involution(toggle_involution(s,action),action),s)
        sample=triplets(seed,base,count=32)
        self.assertTrue(all(a==c for a,b,c,i in sample))

    def test_split_actor_patient_disjoint(self):
        seed=DEV_SEEDS[0]
        pools=[{(r.agent,r.patient) for r in examples(seed,p)} for p in ('train','val','test')]
        self.assertTrue(pools[0].isdisjoint(pools[1]))
        self.assertTrue(pools[1].isdisjoint(pools[2]))
        self.assertTrue(pools[0].isdisjoint(pools[2]))

    def test_short_run_two_arms_invariants(self):
        report=study_seed(DEV_SEEDS[0],source_steps=2,factor_steps=2,arms=('source','scratch'))
        self.assertEqual(set(report['runs']),{'source','scratch'})
        self.assertTrue(report['source_native_digest_unchanged'])
        self.assertTrue(report['source_route_digest_unchanged'])
        self.assertEqual(report['source_presentations'],64)
        for arm in ('source','scratch'):
            rec=report['runs'][arm]
            self.assertEqual(rec['factor_cost']['steps'],2)
            self.assertEqual(rec['factor_cost']['factor_label_presentations'],128)
            self.assertEqual(rec['possible_new'],640)
            self.assertEqual(len(rec['stages']),6)
            self.assertFalse(rec['token_id_shortcut'])

    def test_short_run_all_transplants(self):
        report=study_seed(DEV_SEEDS[0],source_steps=2,factor_steps=2)
        self.assertEqual(set(report['runs']),set(ARMS))
        self.assertTrue(report['source_native_digest_unchanged'])
        self.assertTrue(all(r['frozen_base_intact'] for r in report['runs'].values()))

    def test_invalid_run_configuration(self):
        with self.assertRaises(ValueError):study_seed(899,source_steps=2,factor_steps=2)
        with self.assertRaises(ValueError):study_seed(DEV_SEEDS[0],source_steps=0,factor_steps=2)
        with self.assertRaises(ValueError):study_seed(DEV_SEEDS[0],source_steps=2,factor_steps=301)
        with self.assertRaises(ValueError):study([DEV_SEEDS[0],DEV_SEEDS[0]],2,2)
        with self.assertRaises(ValueError):study_seed(DEV_SEEDS[0],2,2,arms=('source','source'))

if __name__=='__main__':unittest.main()
