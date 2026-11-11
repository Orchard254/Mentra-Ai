"""V57 synthetic negative control: zero rehearsal and real shared updates."""
import importlib.util
import unittest
from unittest.mock import patch
from pathlib import Path
import torch

spec=importlib.util.spec_from_file_location('v57',Path(__file__).resolve().parents[1]/'scripts'/'benchmark_v57_shared_plasticity_dev.py')
v57=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v57)

class V57Gates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_locked_seed_pool_and_protected_repo_seed_rejected(self):
        for seed in (64801,64802,64803,64804,64805,91034,True,-1):
            with self.subTest(seed=seed),self.assertRaises(ValueError):v57.run_seed(seed)

    def test_data_seed_and_train_test_random_streams_separated(self):
        w,offset=v57.generator(91031)
        a=torch.Generator().manual_seed(91031*1111+1*113+31)
        b=torch.Generator().manual_seed(91031*31+87665)
        xa,_=v57.sample(16,a,w,offset)
        xb,_=v57.sample(16,b,w,offset)
        self.assertFalse(torch.equal(xa,xb))

    def test_task_families_include_parity_and_non_parity(self):
        bits=torch.tensor([[0,0,0,0],[1,1,0,0],[1,1,1,1]])
        self.assertEqual(v57.target(bits,1).flatten().tolist(),[0.,0.,0.])
        self.assertEqual(v57.target(bits,4).flatten().tolist(),[0.,1.,1.])
        self.assertEqual(len(v57.TASKS),6)

    def test_shared_network_changes_without_old_labels_or_old_head_updates(self):
        w,o=v57.generator(91031);n=v57.Net(91031)
        v57.train_task(n,0,'naive',91031,w,o,steps=3)
        old=[p.detach().clone() for p in n.heads[0].parameters()]
        digest=v57.trunk_digest(n)
        original=v57.target
        used=[]
        def recorder(b,task):
            used.append(task)
            if task!=1:raise AssertionError('REPLAYED_OLD_OR_OTHER_LABEL')
            return original(b,task)
        with patch.object(v57,'target',side_effect=recorder):
            result=v57.train_task(n,1,'naive',91031,w,o,steps=3)
        self.assertTrue(used and all(x==1 for x in used))
        self.assertTrue(result['trunk_changed'])
        self.assertNotEqual(digest,v57.trunk_digest(n))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(old,n.heads[0].parameters())))

    def test_frozen_source_survives_but_trunk_never_updates(self):
        w,o=v57.generator(91031);n=v57.Net(91031)
        v57.train_task(n,0,'naive',91031,w,o,steps=3)
        digest=v57.trunk_digest(n)
        result=v57.train_task(n,1,'frozen',91031,w,o,steps=3)
        self.assertFalse(result['trunk_changed'])
        self.assertEqual(digest,v57.trunk_digest(n))

    def test_ewc_snapshot_charges_new_labels_and_never_retrains_old(self):
        w,o=v57.generator(91031);n=v57.Net(91031)
        v57.train_task(n,0,'naive',91031,w,o,steps=3)
        e=v57.EWC()
        e.snapshot(n,0,w,o,91031)
        self.assertEqual(e.snapshot_label_bits,2048)
        self.assertEqual(e.snapshot_input_rows,512)
        original=v57.target
        called=[]
        def mark(bits,task):
            called.append(task)
            if task!=1:raise AssertionError('EWC_OLD_TASK_DATA_REUSED')
            return original(bits,task)
        with patch.object(v57,'target',side_effect=mark):e.snapshot(n,1,w,o,91031)
        self.assertEqual(e.snapshot_label_bits,2560)
        self.assertTrue(called and set(called)=={1})
        self.assertEqual(len(e.mem),2)
        self.assertEqual(sum(2*sum(p.numel() for p in snap[0]) for snap in e.mem),7296)

    def test_projection_summary_uses_only_current_unlabelled_inputs(self):
        w,o=v57.generator(91031);n=v57.Net(91031)
        v57.train_task(n,0,'naive',91031,w,o,steps=3)
        p=v57.GradientProjection()
        with patch.object(v57,'target',side_effect=AssertionError('PROJECTION_USED_LABELS')):
            p.snapshot(n,0,w,o,91031)
        self.assertGreater(len(p.basis),0)
        self.assertEqual(p.snapshot_input_rows,24)
        self.assertEqual(p.stored_floats,len(p.basis)*1824)

    def test_parameter_accounting_fair_portfolio(self):
        n=v57.Net(91031)
        self.assertEqual(sum(p.numel() for p in n.trunk.parameters()),1824)
        self.assertEqual(sum(p.numel() for p in n.parameters()),2049)
        self.assertEqual(6*2049,12294)

if __name__=='__main__':unittest.main()
