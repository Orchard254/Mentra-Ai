import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_v56_skill_portfolio_dev import analyze, InvalidV56Evidence


def sample():
    def cp(step, arm, mastered):
        return {
            'factor_steps':step,'new_correct':640 if mastered else 0,
            'new_covered':640 if mastered else 0,'new_possible':640,
            'complete_chain':bool(mastered),
            'cost':{'source_optimizer_steps':200 if arm=='pretrained' else 0,
                    'factor_optimizer_steps':step,
                    'total_optimizer_steps':(200 if arm=='pretrained' else 0)+step,
                    'action_triplet_requests':512,'verifier_one_bit_requests':512,
                    'factor_state_truth_labels_supplied_to_optimizer':0,
                    'old_task_labeled_rehearsal':0,
                    'measured_partial_pipeline_cpu_seconds':
                        (12.0 if arm=='pretrained' else 0.0) + step/10.0}}
    return {'experiment':'V56_NATIVE_PRETRAINED_VS_SCRATCH_ACQUISITION_CURVES',
            'status':'development_only','seeds':[64701],
            'records':[{'seed':64701,'source_qualified':True,
                        'source_preserved_by_freezing':True,'source_old_test_correct':128,
                        'source_pretraining_seconds':12.0,
                        'factor_supervision':{'action_triplets':512,'verifier_bits':512,
                                              'direct_factor_state_labels':0},
                        'outcomes':{
                            'pretrained':{'checkpoints':[cp(0,'pretrained',False),cp(20,'pretrained',True)]},
                            'scratch':{'checkpoints':[cp(0,'scratch',False),cp(50,'scratch',True)]}}}]}


class PortfolioGate(unittest.TestCase):
    def test_equal_portfolio_charges_source_to_both(self):
        r=analyze(sample())['records'][0]
        self.assertEqual(r['pretrained_old_plus_new_portfolio_steps'],220)
        self.assertEqual(r['scratch_old_plus_new_portfolio_steps'],250)
        self.assertEqual(r['scratch_new_only_steps_without_old_skill'],50)
        self.assertEqual(r['pretrained_old_plus_new_portfolio_partial_cpu_seconds'],14.0)
        self.assertEqual(r['scratch_old_plus_new_portfolio_partial_cpu_seconds'],17.0)
        self.assertTrue(r['checkpoint_selection_uses_development_test'])
        self.assertFalse(r['portfolio_memory_bytes_measured'])
    def test_no_mastery_is_not_relabelled_success(self):
        s=sample()
        s['records'][0]['outcomes']['scratch']['checkpoints'][-1]['complete_chain']=False
        r=analyze(s)['records'][0]
        self.assertIsNone(r['scratch_old_plus_new_portfolio_steps'])
    def test_protected_and_repeated_seeds_rejected(self):
        for seeds in [[64801], [64701,64701], [True], [64701,'64702'], []]:
            s=sample();s['seeds']=seeds
            with self.subTest(seeds=seeds), self.assertRaises(InvalidV56Evidence):analyze(s)
    def test_missing_or_unqualified_old_skill_refused(self):
        for field,value in [('source_qualified',False),('source_preserved_by_freezing',False),
                            ('source_old_test_correct',0),('outcomes',{})]:
            s=sample();s['records'][0][field]=value
            with self.subTest(field=field), self.assertRaises(InvalidV56Evidence):analyze(s)
    def test_fabricated_zero_source_cost_refused(self):
        s=sample()
        s['records'][0]['outcomes']['pretrained']['checkpoints'][1]['cost']['source_optimizer_steps']=0
        with self.assertRaisesRegex(InvalidV56Evidence,'HIDDEN_COST'):analyze(s)
    def test_hidden_label_and_rehearsal_refused(self):
        for key,value in [('factor_state_truth_labels_supplied_to_optimizer',1),('old_task_labeled_rehearsal',4)]:
            s=sample()
            s['records'][0]['outcomes']['scratch']['checkpoints'][1]['cost'][key]=value
            with self.subTest(key=key),self.assertRaisesRegex(InvalidV56Evidence,'HIDDEN_COST'):analyze(s)
    def test_portfolio_cpu_requires_source_charge(self):
        s=sample();s['records'][0]['source_pretraining_seconds']=None
        with self.assertRaisesRegex(InvalidV56Evidence,'MISSING_SOURCE_CPU'):
            analyze(s)
        s=sample();s['records'][0]['outcomes']['scratch']['checkpoints'][-1]['cost'].pop('measured_partial_pipeline_cpu_seconds')
        with self.assertRaisesRegex(InvalidV56Evidence,'MISSING_PARTIAL_PIPELINE'):
            analyze(s)

    def test_bad_outcome_counts_refused(self):
        for key,value in [('new_correct',641),('new_covered',641),('new_possible',0)]:
            s=sample();s['records'][0]['outcomes']['scratch']['checkpoints'][-1][key]=value
            with self.subTest(key=key),self.assertRaisesRegex(InvalidV56Evidence,'BAD_OUTCOME'):analyze(s)
    def test_out_of_order_checkpoints_refused(self):
        s=sample()
        s['records'][0]['outcomes']['scratch']['checkpoints'].reverse()
        with self.assertRaisesRegex(InvalidV56Evidence,'OUT_OF_ORDER'):analyze(s)
    def test_wrong_experiment_refused(self):
        s=sample();s['experiment']='V55'
        with self.assertRaisesRegex(InvalidV56Evidence,'NOT_THE_ORIGINAL'):analyze(s)
    def test_incomplete_records_refused(self):
        s=sample();s['records']=[]
        with self.assertRaisesRegex(InvalidV56Evidence,'MISSING_SEED'):analyze(s)

if __name__=='__main__':unittest.main()
