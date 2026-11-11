"""Exact-repo V46 integration gates for V47 experimental reader.

When the private V46 modules aren't installed (e.g. the local source-derived
mirror bundle), these tests skip rather than pretending to run repo-native.
In the full GitHub checkout they are mandatory and must not skip.
"""
import copy
import unittest
import torch
from mentra.native_factor_recovery_v47 import (
    DEV_SEEDS,SEALED_V46_SEEDS,NativeNormalizedActionReader,infer_token_positions,
    train_anchors,run_development_seed,
)
from mentra.verifier_graph_v47 import infer_verifier_anchors,ContradictoryFeedback
from scripts.v47_exact_checkout_gate import audit_graph_provenance

try:
    from mentra import native_verifier_feedback_v46 as v46
    from mentra.native_relational_chain import RoutedMentra,learn,tensors,correct,digest
    from mentra.native_factor_sidecar import predicted_factors,factor_accuracy,task_laws
    from mentra.native_lora_factors import toggle_involution
    AUTHENTIC_V46_IMPORTABLE=True
except ImportError:
    AUTHENTIC_V46_IMPORTABLE=False

@unittest.skipUnless(AUTHENTIC_V46_IMPORTABLE,'Exact-repository native V46 modules not present; local mirror is NOT a substitute')
class V47NativeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.seed=DEV_SEEDS[0]
        cls.rows={k:v46.examples(cls.seed,k) for k in ('train','val','test')}
        initial=RoutedMentra(cls.seed);initial.add_route(cls.seed,0)
        cls.source=copy.deepcopy(initial)
        source_train=tensors(cls.rows['train'],0)
        source_val=tensors(cls.rows['val'],0)
        cls.first,_=learn(cls.source,0,source_train,source_val,cls.seed,0,200,True)
        cls.original_source_native_digest=digest(cls.source.native.parameters())
        cls.triples=v46.action_triplets(cls.seed,cls.rows['train'])
        cls.feedback=v46.verifier_pairs(cls.seed,cls.rows['train'])
        v46.validate_feedback(cls.feedback,cls.rows['train'])

    def test_original_source_is_qualified(self):
        self.assertIsNotNone(self.first)
        self.assertGreaterEqual(correct(self.source,tensors(self.rows['val'],0),0),92)

    def test_positions_are_inferred_not_hardcoded(self):
        self.assertEqual(infer_token_positions(self.triples),(1,3,5,6))
        self.assertEqual(len(self.triples),512)
        self.assertEqual(len(self.feedback),512)

    def test_native_reader_capacity_and_frozen_weights(self):
        m=NativeNormalizedActionReader(copy.deepcopy(self.source),self.seed,self.triples,self.feedback)
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),100)
        self.assertTrue(all(not p.requires_grad for p in m.native.parameters()))
        self.assertTrue(bool(torch.isfinite(m.feature_scale).all()))

    def test_training_uses_original_teacher_budget(self):
        m=NativeNormalizedActionReader(copy.deepcopy(self.source),self.seed,self.triples,self.feedback)
        meta=train_anchors(m,self.triples,self.feedback,self.seed,steps=1)
        self.assertEqual(meta['extra_direct_factor_state_labels'],0)
        self.assertEqual(meta['distinct_teacher_action_records'],512)
        self.assertEqual(meta['distinct_teacher_equivalence_bits'],512)
        self.assertEqual(meta['graph_edges_processed'],2560)
        self.assertEqual(meta['pseudo_anchor_presentations'],256)

    def test_main_native_50step_repair_chain(self):
        # This deliberately fails when native repair does not replicate.
        # It must not be replaced by a local-mirror success claim.
        result=run_development_seed(self.seed,arms=('pretrained_repaired',))
        arm=result['results']['pretrained_repaired']
        self.assertTrue(result['source_digest_unchanged'])
        self.assertTrue(result['source_qualified'])
        self.assertTrue(arm['factor_accuracy']['joint_full_state'])
        self.assertEqual(arm['factor_accuracy']['individual_correct_up_to_sign'],[128]*4)
        self.assertTrue(arm['complete_chain'])
        self.assertEqual(arm['new_five_correct'],640)
        self.assertEqual(arm['new_five_covered'],640)
        self.assertEqual(arm['factor_training_cost']['optimizer_steps'],50)
        self.assertEqual(arm['factor_training_cost']['readout_trainable_params'],100)

    def test_native_source_weights_never_change_from_factor_training(self):
        before=digest(self.source.native.parameters())
        m=NativeNormalizedActionReader(copy.deepcopy(self.source),self.seed,self.triples,self.feedback)
        train_anchors(m,self.triples,self.feedback,self.seed,steps=2)
        self.assertEqual(digest(m.native.parameters()),before)

    def test_heldout_factor_states_not_used_to_form_anchors(self):
        anchors=infer_verifier_anchors(self.triples,self.feedback)
        # Audit the actual training origins and every action-transformed graph
        # vertex, NOT incidental intersections with disjoint evaluation rows.
        result=audit_graph_provenance(
            self.triples,self.feedback,anchors,self.rows['train'],
            v46.HELDOUT_STATES,v46.state,v46.allowed,toggle_involution)
        self.assertGreater(result['checked_source_vertices'],0)
        self.assertGreater(result['checked_transformed_vertices'],0)
        self.assertGreater(result['checked_anchored_vertices'],0)
        self.assertEqual(result['checked_records'],1024)

    def test_redundant_inconsistent_feedback_fails_closed(self):
        a,b,j,eq=self.feedback[0]
        with self.assertRaises(ContradictoryFeedback):
            infer_verifier_anchors(self.triples,tuple(self.feedback)+((a,b,j,1-eq),))

    def test_sealed_seeds_are_refused(self):
        for seed in SEALED_V46_SEEDS:
            with self.assertRaises(ValueError):run_development_seed(seed,arms=('pretrained_repaired',))

if __name__=='__main__':unittest.main()
