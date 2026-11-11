"""Fail-closed tests for read-only V46 source-checkpoint diagnostics."""
import copy
import unittest

import torch

from scripts import diagnose_v46_source_checkpoint_readability as d


class SourceCheckpointReadabilityTests(unittest.TestCase):
    def test_guard_accepts_only_single_development_seed(self):
        d.assert_seed(64703)
        for other in (64701, 64702, 64801, 64802, 64803, 64804, 64805, 65001, 64703.0, True):
            with self.subTest(other=other), self.assertRaises(ValueError):
                d.assert_seed(other)

    def test_probe_shapes_and_forbidden_selection(self):
        data = torch.zeros(3, 7, 24)
        self.assertEqual(tuple(d.matrix(data, 'pooled', 0).shape), (3, 24))
        self.assertEqual(tuple(d.matrix(data, 'localized', 1).shape), (3, 24))
        self.assertEqual(tuple(d.matrix(data, 'all_tokens', 2).shape), (3, 168))
        with self.assertRaises(ValueError):
            d.matrix(data, 'not_supported', 0)

    def test_readonly_probe_requires_valid_shape(self):
        x = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
        with self.assertRaises(ValueError):
            d.ridge_predict(x, torch.ones(2), x)
        with self.assertRaises(ValueError):
            d.ridge_predict(x, torch.ones(3), torch.randn(3, 4))

    def test_ridge_probe_does_not_mutate_inputs_and_learns_simple_signal(self):
        x = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]])
        y = torch.tensor([0.0, 0.0, 1.0, 1.0])
        frozen = (x.clone(), y.clone())
        pred = d.ridge_predict(x, y, x)
        self.assertEqual((pred > 0).long().tolist(), [0, 0, 1, 1])
        self.assertTrue(torch.equal(x, frozen[0]))
        self.assertTrue(torch.equal(y, frozen[1]))

    def test_summary_rejects_missing_checkpoint(self):
        rows = [{'step': s, 'hashes': {'native': f'changed-{s}', 'route': f'route-{s}'},
                 'source_correct': {'test': 128}, 'readability': {}}
                for s in d.CHECKPOINT_STEPS]
        on = {'source_mkldnn': True, 'checkpoints': copy.deepcopy(rows)}
        off = {'source_mkldnn': False, 'checkpoints': copy.deepcopy(rows)}
        for x in (on, off):
            x['checkpoints'][-1]['hashes']['native'] += x['source_mkldnn'].__str__()
        control = {'records': [on, off]}
        self.assertTrue(d.summarize(control)['final_weights_different'])
        broken = copy.deepcopy(control)
        broken['records'][0]['checkpoints'].pop()
        with self.assertRaisesRegex(AssertionError, 'MISSING_SOURCE_CHECKPOINTS'):
            d.summarize(broken)

    def test_summary_rejects_inconsistent_initialization_and_no_divergence(self):
        base = [{'step': s, 'hashes': {'native': f'h{s}', 'route': f'r{s}'},
                 'source_correct': {'test': 128}, 'readability': {}}
                for s in d.CHECKPOINT_STEPS]
        on = {'source_mkldnn': True, 'checkpoints': copy.deepcopy(base)}
        off = {'source_mkldnn': False, 'checkpoints': copy.deepcopy(base)}
        with self.assertRaisesRegex(AssertionError, 'SOURCE_HASH_MUST_DIVERGE'):
            d.summarize({'records': [on, off]})
        off['checkpoints'][0]['hashes']['route'] = 'forged'
        with self.assertRaisesRegex(AssertionError, 'DIFFERENT_INITIAL_MODELS'):
            d.summarize({'records': [on, off]})

    def test_checkpoint_predictions_match_exact_source_module(self):
        # Real sources are hash checked before training. This check is small
        # enough to be rerun under any compatible CPU PyTorch runtime.
        from mentra import native_verifier_feedback_v46 as v46
        from mentra.native_relational_chain import RoutedMentra
        torch.set_num_threads(2)
        rows = {p: v46.examples(64703, p) for p in ('train', 'val', 'test')}
        model = RoutedMentra(64703)
        model.add_route(64703, 0)
        hashes_before = d.git_digest(model)
        scores = d.score_probes(rows, model)
        self.assertEqual(hashes_before, d.git_digest(model))
        self.assertEqual(scores['embedding']['all_tokens']['correct_per_factor'], [128] * 4)
        self.assertEqual(scores['final_norm']['localized']['correct_per_factor'], [128] * 4)
        for layer in d.FEATURE_KINDS:
            for kind in d.PROBE_KINDS:
                self.assertEqual(scores[layer][kind]['rule_labels_added_to_model_training'], 0)


if __name__ == '__main__':
    unittest.main()
