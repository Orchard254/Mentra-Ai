"""V41 scoped, developmental tests only; never train registered fresh seeds."""
from __future__ import annotations
import itertools
import unittest
import torch
from mentra.native_relational_chain import RoutedMentra, Sentence, TASKS
from mentra.native_intervention_factors import (
    DEV_SEEDS, FRESH_SEEDS, ARMS, examples, pair_pool, NativePositionFactors,
    NativeFactors, fit_factors, factor_loss, factors_eval, factor_matrix,
    recovery, query_positions, learn_task, run_seed, study,
)
from mentra.interventional_graph import identify_factors, polynomial_features, Unidentifiable

class V41Tests(unittest.TestCase):
    def test_distinct_reserved_seeds_and_arms(self):
        self.assertEqual((len(DEV_SEEDS),len(FRESH_SEEDS)),(3,5))
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual(len(ARMS),8)

    def test_train_val_test_actor_pairs_do_not_overlap(self):
        rows={p:examples(DEV_SEEDS[0],p) for p in ('train','val','test')}
        self.assertEqual([len(rows[p]) for p in rows],[256,96,128])
        groups=[{(s.agent,s.patient) for s in rows[p]} for p in rows]
        for a,b in itertools.combinations(groups,2):self.assertTrue(a.isdisjoint(b))

    def test_action_labels_are_not_factor_bit_truth(self):
        pool=pair_pool(DEV_SEEDS[0])
        self.assertEqual(len(pool),512)
        self.assertEqual([sum(x[3]==a for x in pool) for a in range(4)],[128]*4)
        for b,a,c,act in pool:
            self.assertEqual(len(b),8)
            self.assertEqual(len(a),8)
            self.assertEqual(len(c),8)
            self.assertEqual({k for k in range(8) if b[k]!=a[k]},
                             ({1,2,4} if act==0 else {(1,3,5,6)[act]}))

    def test_double_intervention_restores_state_not_necessarily_token(self):
        for b,a,c,act in pair_pool(DEV_SEEDS[0]):
            if act!=1:self.assertEqual(b,c)
            else:self.assertEqual((b[3]-c[3])%2,0)

    def test_teacher_labels_not_exposed_to_encoder(self):
        pool=pair_pool(DEV_SEEDS[0],16)
        self.assertTrue(all(len(row)==4 and type(row[3]) is int for row in pool))
        self.assertFalse(any(len(row)>4 for row in pool))

    def test_native_encoder_uses_native_transformer(self):
        base=RoutedMentra(DEV_SEEDS[0]);base.add_route(DEV_SEEDS[0],0)
        f=NativePositionFactors(base,DEV_SEEDS[0])
        xs=torch.tensor([s.tokens() for s in examples(DEV_SEEDS[0],'train')[:5]])
        self.assertIs(f.native,base.native)
        self.assertEqual(f(xs).shape,(5,4))
        self.assertTrue(bool((f(xs).abs()<=1).all()))

    def test_action_loss_has_finite_gradients(self):
        base=RoutedMentra(DEV_SEEDS[0]);base.add_route(DEV_SEEDS[0],0)
        f=NativePositionFactors(base,DEV_SEEDS[0])
        pool=pair_pool(DEV_SEEDS[0],16)
        arr=[torch.tensor([r[i] for r in pool],dtype=torch.long) for i in range(3)]
        ids=torch.tensor([r[3] for r in pool],dtype=torch.long)
        loss=factor_loss(f,*arr,ids);loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in f.head.parameters()))

    def test_head_only_factor_training_keeps_native_parameters(self):
        base=RoutedMentra(DEV_SEEDS[0]);base.add_route(DEV_SEEDS[0],0)
        f=NativePositionFactors(base,DEV_SEEDS[0]);old=[p.detach().clone() for p in f.native.parameters()]
        result=fit_factors(f,pair_pool(DEV_SEEDS[0],32),DEV_SEEDS[0],steps=2)
        self.assertEqual(result['steps'],2)
        self.assertTrue(all(torch.equal(b,a) for b,a in zip(old,f.native.parameters())))

    def test_sparse_mask_preserves_nonfactor_embedding_rows(self):
        base=RoutedMentra(DEV_SEEDS[0]);base.add_route(DEV_SEEDS[0],0)
        f=NativePositionFactors(base,DEV_SEEDS[0]);before=f.native.token_embedding.weight.detach().clone()
        fit_factors(f,pair_pool(DEV_SEEDS[0],32),DEV_SEEDS[0],steps=3,sparse=True)
        after=f.native.token_embedding.weight.detach()
        eligible=set(range(4,8))|set(range(24,28))
        self.assertTrue(all(torch.equal(before[i],after[i]) for i in range(32) if i not in eligible))
        self.assertTrue(any(not torch.equal(before[i],after[i]) for i in eligible))

    def test_unknown_factor_token_abstains_despite_32_token_native_vocab(self):
        base=RoutedMentra(DEV_SEEDS[0]);base.add_route(DEV_SEEDS[0],0)
        f=NativePositionFactors(base,DEV_SEEDS[0])
        fit_factors(f,pair_pool(DEV_SEEDS[0],32),DEV_SEEDS[0],steps=1,sparse=True)
        x=torch.tensor([list(examples(DEV_SEEDS[0],'test')[0].tokens())])
        x[:,3]=31
        with self.assertRaisesRegex(Unidentifiable,'UNSEEN_FACTOR_TOKEN'):factors_eval(f,x)

    def test_unlabeled_cover_selection_is_deterministic_and_complete(self):
        z=torch.tensor(list(itertools.product((0,1),repeat=4)),dtype=torch.float32)
        positions=query_positions(z)
        self.assertEqual(positions,tuple(range(16)))
        self.assertIsNone(query_positions(z[:-1]))

    def test_no_fourway_parity_from_degree_three_terms(self):
        z=torch.tensor(list(itertools.product((0.,1.),repeat=4)))
        p3=polynomial_features(z,3);p4=polynomial_features(z,4)
        self.assertEqual((p3.shape,p4.shape),((16,15),(16,16)))
        self.assertTrue(torch.allclose(p3.T@p4[:,-1],torch.zeros(15)))

    def test_missing_state_makes_readout_abstain(self):
        z=torch.zeros((16,4),dtype=torch.float32)
        y=torch.zeros(16,dtype=torch.long)
        outcome,_=learn_task(z,y,z,y,z,y,DEV_SEEDS[0],2,steps=1)
        self.assertTrue(outcome['abstained'])
        self.assertEqual(outcome['selected_current_labels'],0)

    def test_run_validations(self):
        with self.assertRaises(ValueError):run_seed(0)
        with self.assertRaises(ValueError):run_seed(DEV_SEEDS[0],factor_steps=0)
        with self.assertRaises(ValueError):run_seed(DEV_SEEDS[0],task_steps=161)
        with self.assertRaises(ValueError):study([DEV_SEEDS[0],DEV_SEEDS[0]])

    def test_small_developmental_smoke_no_replay(self):
        r=run_seed(DEV_SEEDS[0],source_steps=20,factor_steps=20,task_steps=20)
        self.assertEqual(set(r['results']),set(ARMS))
        self.assertEqual(r['actions']['unique_triplets'],512)
        self.assertEqual(r['results']['native_local_branch']['old_source_retention_delta'],0)
        self.assertTrue(r['results']['native_local_branch']['old_route_unchanged'])
        self.assertTrue(r['results']['native_local_branch']['source_native_unchanged'])
        self.assertEqual(r['results']['native_local_branch']['ood_guard'],'REFUSE_UNSEEN_FACTOR_TOKEN')
        for name,arm in r['results'].items():
            self.assertEqual(arm['old_labeled_examples_in_factor_or_new_task_gradients'],0)
            self.assertEqual(len(arm['stages']),6)
            self.assertTrue(all(s['selected_current_labels'] in (0,16) for s in arm['stages']))

if __name__=='__main__':unittest.main()
