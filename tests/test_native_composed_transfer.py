"""V39 composition module tests, development only."""
import unittest
import torch
from mentra.native_relational_chain import DEV_SEEDS,TASKS,examples,tensors,RoutedMentra
from mentra.native_composed_transfer import CompositionalMentra,run_seed,ARMS,CONTEXT_POSITIONS

class CompositionTests(unittest.TestCase):
    def test_composer_initialized_for_new_task_only(self):
        m=CompositionalMentra(DEV_SEEDS[0]);m.add_route(DEV_SEEDS[0],0)
        with self.assertRaises(ValueError):m.add_composer(DEV_SEEDS[0],0)
        m.add_composer(DEV_SEEDS[0],1)
        with self.assertRaises(ValueError):m.add_composer(DEV_SEEDS[0],1)
        self.assertGreater(sum(p.numel() for p in m.compose_params(1)),624)

    def test_output_shape_and_masked_task_marker(self):
        m=CompositionalMentra(DEV_SEEDS[0]);m.add_route(DEV_SEEDS[0],0);m.add_composer(DEV_SEEDS[0],1)
        x=tensors(examples(DEV_SEEDS[0],'train'),1)[0][:4]
        y=x.clone();y[:,-1]=31
        with torch.no_grad():
            self.assertTrue(torch.equal(m(x,1),m(y,1)))
            self.assertEqual(tuple(m(x,1).shape),(4,5))
            self.assertTrue(bool((m(x,1)[:,[1,3,4]] < -9000).all()))

    def test_only_selected_hidden_positions(self):
        self.assertEqual(CONTEXT_POSITIONS,(1,3,5,6))

    def test_short_run_retains_prior_modules(self):
        r=run_seed(DEV_SEEDS[0],steps=8)
        self.assertEqual(set(r['arms']),set(ARMS))
        frozen=r['arms']['frozen_composer']
        self.assertEqual(len(frozen['stages']),5)
        self.assertEqual(frozen['forgotten_old_correct'],0)
        self.assertTrue(frozen['old_native_hash_unchanged'])
        self.assertTrue(frozen['old_route_hash_unchanged'])
        self.assertTrue(all(s['no_old_example_gradient_rehearsal'] for s in frozen['stages']))

    def test_wrong_seed_refused(self):
        with self.assertRaises(ValueError):run_seed(0,steps=8)
        with self.assertRaises(ValueError):run_seed(DEV_SEEDS[0],steps=0)

if __name__=='__main__':unittest.main()
