"""Pretraining lock / no optimizer. Test the untrained study's data boundary."""
import unittest
from collections import Counter
import torch

from mentra.stage_a_layout_diversity import (
    ARMS, BASE_GEOMETRIES, GEOMETRIES, SEEDS, STUDY, assemble, batches,
    geometry_map, prepare_bank, template, new_model,
)
from mentra.relation_study_v2 import make_case, split


class StageALayoutPreflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.bank=prepare_bank()

    def test_all_sixteen_layouts_twice_and_no_development_layout(self):
        for seed in SEEDS:
            for count in (3,6):
                seen=[]
                for epoch in range(8):
                    mapping=geometry_map(seed,epoch,count,'rotating16')
                    self.assertEqual(set(mapping),set(BASE_GEOMETRIES))
                    seen.extend(mapping.values())
                    self.assertNotIn('h0', mapping.values())
                    self.assertNotIn('h1', mapping.values())
                self.assertEqual(Counter(seen),Counter({geom:2 for geom in GEOMETRIES}))
                self.assertEqual(geometry_map(seed,0,count,'fixed4'),
                                 dict(zip(BASE_GEOMETRIES,BASE_GEOMETRIES)))

    def test_complete_paired_batch_source_order_and_rectangular_inputs(self):
        for seed in SEEDS:
            epoch_batches=batches(seed,0)
            self.assertEqual(len(epoch_batches),162)
            self.assertEqual(len({x for group in epoch_batches for x in group}),10368)
            self.assertEqual(Counter(group[0].demonstrations for group in epoch_batches),
                             Counter({3:81,6:81}))
            self.assertEqual(epoch_batches,batches(seed,0))
            for group in (epoch_batches[0], epoch_batches[-1]):
                for arm in ARMS:
                    x,q,y=assemble(group,arm,seed,0,self.bank)
                    self.assertEqual(x.shape,(64,group[0].demonstrations,3))
                    self.assertEqual(q.shape,(64,2))
                    self.assertEqual(y.shape,(64,))
                    self.assertTrue(((y>=0)&(y<12)).all())

    def test_fixed_arm_identical_to_canonical_original_v2(self):
        keys=batches(SEEDS[0],0)[0]
        demos,query,labels=assemble(keys,'fixed4',SEEDS[0],0,self.bank)
        for i,k in enumerate(keys):
            canonical=make_case('train',(k.u,k.v,k.c),k.geometry,k.demonstrations)
            payload=canonical.learner_payload()
            self.assertEqual(demos[i].tolist(),[list(row) for row in payload['demonstrations']])
            self.assertEqual(query[i].tolist(),list(payload['query']))
            self.assertEqual(int(labels[i]),payload['target'])

    def test_hidden_law_cannot_change_positions_of_any_geometry(self):
        for geom in GEOMETRIES:
            for n in (3,6):
                xy,query=template(geom,n)
                self.assertEqual(len(xy),n)
                self.assertEqual(len(set(xy)),n)
                self.assertNotIn(query,xy)

    def test_invalid_seed_epoch_arm_and_geometry_fail_closed(self):
        with self.assertRaises(ValueError): batches(5201,0)
        with self.assertRaises(ValueError): batches(SEEDS[0],8)
        with self.assertRaises(ValueError): geometry_map(SEEDS[0],0,3,'shuffled_labels')
        with self.assertRaises(ValueError): geometry_map(SEEDS[0],0,2,'rotating16')
        with self.assertRaises(ValueError): template('h0',3)
        with self.assertRaises(ValueError): template('g0',2)
        with self.assertRaises(ValueError): new_model(5201)

    def test_only_allowed_training_laws_and_no_optimizer_in_preflight(self):
        allowed=set(split().train)
        reserved=set(split().public_reserved)
        selected=set(split().selection)
        self.assertFalse(allowed&reserved or allowed&selected)
        self.assertTrue(all((k.u,k.v) in allowed for group in batches(SEEDS[0],0) for k in group))
        self.assertEqual(new_model(SEEDS[0]).config.parameter_budget,16588)
        self.assertTrue(STUDY.startswith('MENTRA_STAGE_A_LAYOUT_DIVERSITY'))


if __name__=='__main__':
    unittest.main()
