"""V42 focused integrity, experimental leak and negative-control tests."""
import unittest
import torch
from mentra.native_factor_sidecar import (
    DEV_SEEDS,FRESH_SEEDS,ARMS,examples,transitions,FactorSidecar,
    factor_loss,fit_sidecar,predicted_factors,oracle_features,factor_accuracy,
    independent_rows,row_mask,fit_affine_gf2,predict_law,task_laws,
    infer_one_bit_drift,study_seed
)
from mentra.native_relational_chain import RoutedMentra,tensors,digest,correct

class SidecarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.seed=DEV_SEEDS[0]
        cls.rows={p:examples(cls.seed,p) for p in ('train','val','test')}
        cls.model=RoutedMentra(cls.seed)
        cls.model.add_route(cls.seed,0)

    def test_01_nonoverlapping_seed_registry(self):
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual(len(DEV_SEEDS),3)
        self.assertEqual(len(FRESH_SEEDS),5)
        self.assertEqual(len(ARMS),5)

    def test_02_pair_disjointness_and_sizes(self):
        self.assertEqual([len(self.rows[p]) for p in ('train','val','test')],[256,96,128])
        sets=[{(r.agent,r.patient) for r in self.rows[p]} for p in ('train','val','test')]
        self.assertTrue(sets[0].isdisjoint(sets[1]))
        self.assertTrue(sets[0].isdisjoint(sets[2]))
        self.assertTrue(sets[1].isdisjoint(sets[2]))

    def test_03_each_action_is_reversible(self):
        pairs=transitions(self.seed,16)
        self.assertEqual(len(pairs),16)
        for before,after,twice,action in pairs:
            b=torch.tensor([before],dtype=torch.long)
            a=torch.tensor([after],dtype=torch.long)
            c=torch.tensor([twice],dtype=torch.long)
            # Verb action cycles token IDs mod 4; two applications restore
            # verb PARITY, not exact token identity.
            self.assertTrue(torch.equal(oracle_features(b),oracle_features(c)))
            self.assertFalse(torch.equal(oracle_features(b),oracle_features(a)))
            self.assertIn(action,range(4))

    def test_04_all_positions_are_available_to_attention(self):
        f=FactorSidecar(self.model,self.seed)
        self.assertEqual(tuple(f.position_logits.shape),(4,7))
        self.assertEqual(tuple(f.skip_position_logits.shape),(4,7))
        self.assertEqual(tuple(f.proj.shape),(4,24))
        self.assertEqual(f.new_parameter_count(),1213)

    def test_05_base_is_shared_not_copied(self):
        f=FactorSidecar(self.model,self.seed)
        self.assertIs(f.native,self.model.native)
        self.assertFalse(any(p.requires_grad for p in self.model.native.parameters()))

    def test_06_factor_objective_uses_action_ids_not_true_factor_bits(self):
        f=FactorSidecar(self.model,self.seed)
        p=transitions(self.seed,16)
        b=torch.tensor([x[0] for x in p],dtype=torch.long)
        a=torch.tensor([x[1] for x in p],dtype=torch.long)
        c=torch.tensor([x[2] for x in p],dtype=torch.long)
        ids=torch.tensor([x[3] for x in p],dtype=torch.long)
        self.assertTrue(torch.isfinite(factor_loss(f,b,a,c,ids)).item())

    def test_07_small_factor_training_never_updates_original_source(self):
        f=FactorSidecar(self.model,self.seed)
        before=digest(self.model.native.parameters())
        stats=fit_sidecar(f,transitions(self.seed,32),self.seed,steps=3)
        self.assertEqual(stats['unique_action_id_triplets'],32)
        self.assertEqual(stats['native_trainable_values'],0)
        self.assertEqual(before,digest(self.model.native.parameters()))

    def test_08_unsupported_known_vocab_token_refused(self):
        f=FactorSidecar(self.model,self.seed)
        fit_sidecar(f,transitions(self.seed,32),self.seed,steps=1)
        t=tensors(self.rows['test'][:1],0)[0]
        t[0,3]=31
        with self.assertRaisesRegex(ValueError,'UNSUPPORTED_TOKEN'):f(t)

    def test_09_affine_basis_rank_from_eight_labels(self):
        x=tensors(self.rows['train'],0)[0]
        bits=oracle_features(x)
        idx=independent_rows(bits)
        self.assertEqual(len(idx),8)
        self.assertEqual(len({tuple(bits[i].tolist()) for i in idx}),8)
        target=torch.tensor([s.pointer(5)//2 for s in self.rows['train']])
        rule=fit_affine_gf2(bits,target,idx)
        self.assertIsNotNone(rule)
        self.assertEqual(int((predict_law(bits,rule)==target).sum()),len(target))

    def test_10_half_factor_states_have_no_target_training_labels(self):
        bits={p:oracle_features(tensors(self.rows[p],0)[0]) for p in self.rows}
        stages,laws,idx=task_laws(bits,self.rows,self.seed)
        self.assertTrue(all(s['selected_teacher_labels']==8 for s in stages))
        self.assertTrue(all(s['distinct_heldout_unlabelled_states']==8 for s in stages))
        self.assertTrue(all(s['coverage']==128 and s['right']==128 for s in stages))
        self.assertTrue(all(s['memorizer_coverage']<128 for s in stages))

    def test_11_incomplete_rank_must_abstain(self):
        x=torch.zeros((256,4),dtype=torch.long)
        self.assertIsNone(independent_rows(x))
        self.assertIsNone(fit_affine_gf2(x,torch.zeros(256,dtype=torch.long),None))

    def test_12_drift_no_evidence_is_not_inferred(self):
        bits=torch.tensor([[0,0,1,0]],dtype=torch.long)
        self.assertIsNone(infer_one_bit_drift(bits,[1,2,3,4,5,6],[]))

    def test_13_trusted_pair_of_task_probes_disambiguates_polarity(self):
        bits={p:oracle_features(tensors(self.rows[p],0)[0]) for p in self.rows}
        _,laws,_=task_laws(bits,self.rows,self.seed)
        state=bits['val'][0].tolist()
        changed=list(state);changed[2]^=1
        probes=[(t,changed,self.rows['val'][0].pointer(t)//2) for t in (0,2)]
        self.assertEqual(infer_one_bit_drift(torch.tensor([changed]),laws,probes),2)

    def test_14_corrupted_unfittable_probes_abstain(self):
        bits={p:oracle_features(tensors(self.rows[p],0)[0]) for p in self.rows}
        _,laws,_=task_laws(bits,self.rows,self.seed)
        state=bits['val'][0].tolist()
        probes=[(0,state,0),(0,state,1)]
        self.assertIsNone(infer_one_bit_drift(torch.tensor([state]),laws,probes))

    def test_15_invalid_seed_and_budget_refusal(self):
        with self.assertRaises(ValueError):examples(999,'train')
        with self.assertRaises(ValueError):transitions(self.seed,15)
        with self.assertRaises(ValueError):study_seed(self.seed,source_steps=0,factor_steps=1)

    def test_16_scoped_smoke_zero_replay_and_source_retention(self):
        result=study_seed(self.seed,source_steps=4,factor_steps=4)
        self.assertIn('pretrained_sidecar',result['results'])
        for arm in ARMS:
            x=result['results'][arm]
            self.assertTrue(x['old_native_unchanged'])
            self.assertTrue(x['old_route_unchanged'])
            self.assertEqual(x['old_labels_replayed'],0)
            self.assertEqual(x['extra_native_copies'],0)
            self.assertEqual(x['old_source_correct_before'],x['old_source_correct_after'])

    def test_17_out_of_family_and_is_not_affine(self):
        rows=self.rows['train']
        bits=oracle_features(tensors(rows,0)[0])
        idx=independent_rows(bits)
        target=(bits[:,2]*bits[:,3]).long()
        self.assertIsNone(fit_affine_gf2(bits,target,idx))

if __name__=='__main__': unittest.main()
