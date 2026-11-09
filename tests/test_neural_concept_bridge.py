"""V14 development-only neural integration tests; no fresh seeds are used."""
import unittest
import torch
from mentra.model import MentraLM, ModelConfig
from mentra.neural_concept_bridge import (
    CFG, STATES, TARGETS, native_tokens, source_label, target_label,
    backbone_features, feature_bank, task_features, ConceptHead, digest_module,
    learn_source, train_head, accuracy, source_accuracy,
)
from mentra.neural_concept_bridge_study import DEV_SEEDS, split_states, run_seed


class NativeBridgeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_uses_native_mentra_transformer(self):
        self.assertEqual(MentraLM(CFG).__class__.__name__, 'MentraLM')
        self.assertEqual(MentraLM(CFG).parameter_count(), 8232)

    def test_input_tokens_contain_no_labels(self):
        s = torch.arange(64)
        x = native_tokens(s)
        self.assertEqual(x.shape, (64,7))
        self.assertEqual(set(x[:,-1].tolist()), {14})
        self.assertTrue(all(int(v) in range(2, 14) for v in x[:,:6].flatten()))

    def test_bad_states_rejected_before_forward(self):
        with self.assertRaisesRegex(ValueError, 'STATE_OUT_OF_DOMAIN'):
            native_tokens(torch.tensor([64]))
        with self.assertRaisesRegex(ValueError, 'LONG_VECTOR'):
            native_tokens(torch.tensor([[1]]))

    def test_source_target_or_and_xor_truth(self):
        s = torch.arange(64)
        for i in (0,1,2,3,4,5,63):
            a=int(i&1)|int((i>>1)&1)
            self.assertEqual(int(source_label(s)[i]),a)
            self.assertEqual(int(target_label(s,TARGETS[0])[i]),a ^ ((i>>2)&1))
            self.assertEqual(int(target_label(s,TARGETS[1])[i]),a & ((i>>3)&1))
            self.assertEqual(int(target_label(s,TARGETS[2])[i]),a | ((i>>4)&1))

    def test_unknown_target_rejected(self):
        with self.assertRaisesRegex(ValueError,'UNKNOWN_TARGET'):
            target_label(torch.tensor([1]),'invalid')

    def test_feature_bank_is_exact_native_forward_representation(self):
        torch.manual_seed(8)
        model=MentraLM(CFG).eval()
        tokens=native_tokens(torch.arange(8))
        with torch.no_grad():
            hidden=backbone_features(model,tokens)
            logits,_=model(tokens)
            self.assertTrue(torch.allclose(model.head(hidden),logits[:,-1,:],atol=1e-7))
            bank=feature_bank(model,expose_concept=True)
            self.assertEqual(bank.shape,(64,31))
            self.assertEqual(task_features(bank,TARGETS[0]).shape,(64,34))

    def test_no_supervision_in_input_bank(self):
        model=MentraLM(CFG)
        a=feature_bank(model,expose_concept=True)
        b=feature_bank(model,expose_concept=False)
        self.assertTrue(torch.equal(a[:,:24],b[:,:24]))
        self.assertTrue(torch.equal(a[:,25:],b[:,25:]))
        self.assertTrue(torch.all(b[:,24]==0.5))

    def test_task_identity_is_explicit_and_distinct(self):
        x=feature_bank(MentraLM(CFG),expose_concept=False)
        a=task_features(x,TARGETS[0]);b=task_features(x,TARGETS[1])
        self.assertTrue(torch.equal(a[:,:31],b[:,:31]))
        self.assertFalse(torch.equal(a[:,31:],b[:,31:]))

    def test_equal_parameter_count_in_all_target_arms(self):
        self.assertEqual(sum(p.numel() for p in ConceptHead().parameters()),594)

    def test_frozen_source_training_changes_weights(self):
        torch.manual_seed(31501)
        model=MentraLM(CFG);before=digest_module(model)
        tr,held,*_=split_states(DEV_SEEDS[0])
        c=learn_source(model,tr,steps=80,seed=DEV_SEEDS[0])
        self.assertNotEqual(before,digest_module(model))
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertEqual(source_accuracy(model,held),(16,16))
        self.assertEqual(c['source_example_presentations'],2560)

    def test_head_can_learn_with_no_backbone_gradients(self):
        torch.manual_seed(31501)
        model=MentraLM(CFG);tr,_,targets,test=split_states(DEV_SEEDS[0])
        learn_source(model,tr,steps=80,seed=DEV_SEEDS[0]);finger=digest_module(model)
        bank=task_features(feature_bank(model,expose_concept=True),TARGETS[1])
        head=ConceptHead();train_head(head,bank,targets[TARGETS[1]],TARGETS[1],steps=180,seed=DEV_SEEDS[0])
        self.assertEqual(finger,digest_module(model))
        self.assertGreaterEqual(accuracy(head,bank,test,TARGETS[1])[0],10)

    def test_split_partitions_have_no_test_leak(self):
        for seed in DEV_SEEDS:
            src,held,tr,test=split_states(seed)
            self.assertEqual((len(src),len(held),len(test)),(48,16,16))
            self.assertEqual(len(set(test)),16)
            self.assertFalse(set(src)&set(held))
            self.assertTrue(all(len(set(v))==24 and not set(v)&set(test) for v in tr.values()))

    def test_reject_invalid_training_controls(self):
        with self.assertRaisesRegex(ValueError,'INVALID_TRAINING_CONFIG'):
            learn_source(MentraLM(CFG),[0],steps=0)
        with self.assertRaisesRegex(ValueError,'INVALID_HEAD_TRAINING_CONFIG'):
            train_head(ConceptHead(),torch.zeros(64,34),[0],'bad')

    def test_tiny_step_preserves_source_weights_when_training_head(self):
        torch.manual_seed(5);model=MentraLM(CFG)
        before=digest_module(model)
        feature=task_features(feature_bank(model,expose_concept=True),TARGETS[2])
        head=ConceptHead();train_head(head,feature,range(16),TARGETS[2],steps=2)
        self.assertEqual(before,digest_module(model))

    def test_development_run_source_and_retention(self):
        result=run_seed(DEV_SEEDS[1])
        self.assertTrue(result['source_weights_remain_frozen'])
        self.assertTrue(result['all_previous_adapter_digests_preserved'])
        self.assertTrue(result['all_target_training_heldout_disjoint'])
        self.assertEqual(result['old_target_example_labels_replayed'],0)
        self.assertEqual(result['source_accuracy_heldout'],[16,16])
        self.assertEqual(len(result['isolated_results']),18)
        self.assertEqual(len(result['naive_shared_head_results']),6)


if __name__=='__main__':unittest.main()
