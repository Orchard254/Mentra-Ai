"""V47 exact-checkout gate: fail closed on every reproduction blind spot.

The fakes exercise the gate without expensive neural training; they are not
claimed as evidence that the actual V46/V47 repair works.
"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.v47_exact_checkout_gate import run_gate, DEV_SEEDS, ARMS_V46, ARMS_V47


def stages(mastered):
    return [{'task':f'T{i}', 'coverage':128 if mastered else 0,
             'right':128 if mastered else 0, 'possible':128,
             'selected_teacher_labels':8 if mastered else 0,
             'coefficient':i if mastered else None}
            for i in range(6)]


def pretend_v46(seed, arms):
    assert seed in DEV_SEEDS and arms == ARMS_V46
    data = {'source_feedback': (False, 0, 0), 'scratch_feedback': (True, 640, 640)}
    return {'source_qualified':True, 'source_test_correct':128,
            'source_val_correct':96,
            'runs':{arm:{'complete_chain':data[arm][0], 'new_correct':data[arm][1],
                         'new_covered':data[arm][2], 'possible_new':640,
                         'stages':stages(arm=='scratch_feedback')}
                    for arm in arms}}


def pretend_v47(seed, arms):
    assert seed in DEV_SEEDS and arms == ARMS_V47
    mastered={'pretrained_repaired':True, 'scratch_repaired':True,
              'pretrained_baseline':False, 'scratch_baseline':True}
    return {'source_qualified':True, 'source_digest_unchanged':True,
            'source_test_correct':128, 'source_validation_correct':96,
            'results': {a:{'complete_chain':mastered[a],
                          'new_five_correct':640 if mastered[a] else 0,
                          'new_five_covered':640 if mastered[a] else 0,
                          'possible_new':640, 'stages':stages(mastered[a]),
                          'factor_accuracy':{'joint_full_state':mastered[a],
                                             'possible_each':128,
                                             'individual_correct_up_to_sign':[128]*4 if mastered[a] else [100]*4},
                          'factor_training_cost':{'optimizer_steps':50}}
                        for a in arms}}


class ExactGateChecks(unittest.TestCase):
    def invoke(self, original=pretend_v46, repaired=pretend_v47):
        with TemporaryDirectory() as d:
            return run_gate(Path(d), v46_study_seed=original,
                            v47_run_development_seed=repaired)

    def test_healthy_matching_result(self):
        with TemporaryDirectory() as d:
            out=run_gate(Path(d),v46_study_seed=pretend_v46,
                         v47_run_development_seed=pretend_v47)
            self.assertTrue(out['matches_historical_v46'])
            self.assertTrue(out['v47_full_recovery'])
            self.assertTrue(out['v47_scratch_recovery'])
            self.assertTrue(out['v46_v47_baseline_equivalent'])
            self.assertEqual(sorted(p.name for p in Path(d).glob('exact_*.json')),
                             [f'exact_{s}.json' for s in DEV_SEEDS])

    def test_historical_mismatch_detected(self):
        def broken(*a,**k):
            r=deepcopy(pretend_v46(*a,**k))
            r['runs']['source_feedback']['new_covered']=1
            return r
        with self.assertRaisesRegex(AssertionError,'EXACT_V46_REPRODUCTION_MISMATCH'):
            self.invoke(original=broken)

    def test_baseline_aggregate_mismatch_detected_even_if_both_families_pass(self):
        def broken(*a,**k):
            r=deepcopy(pretend_v47(*a,**k))
            r['results']['pretrained_baseline']['new_five_correct']=1
            return r
        with self.assertRaisesRegex(AssertionError,'V46_V47_BASELINE_MISMATCH'):
            self.invoke(repaired=broken)

    def test_baseline_stage_mismatch_detected_with_same_totals(self):
        def broken(*a,**k):
            r=deepcopy(pretend_v47(*a,**k))
            r['results']['scratch_baseline']['stages'][2]['coefficient']=999
            return r
        with self.assertRaisesRegex(AssertionError,'V46_V47_BASELINE_MISMATCH'):
            self.invoke(repaired=broken)

    def test_baseline_coverage_mismatch_detected(self):
        def broken(*a,**k):
            r=deepcopy(pretend_v47(*a,**k))
            r['results']['scratch_baseline']['new_five_covered']=639
            return r
        with self.assertRaisesRegex(AssertionError,'V46_V47_BASELINE_MISMATCH'):
            self.invoke(repaired=broken)

    def test_repair_failure_detected(self):
        def broken(*a,**k):
            r=deepcopy(pretend_v47(*a,**k))
            r['results']['pretrained_repaired']['new_five_correct']=639
            return r
        with self.assertRaisesRegex(AssertionError,'V47_EXACT_REPAIR_NOT_REPLICATED'):
            self.invoke(repaired=broken)

    def test_incomplete_pretrained_factor_audit_on_second_seed_rejected(self):
        def broken(*a,**k):
            r=deepcopy(pretend_v47(*a,**k))
            if a[0] == DEV_SEEDS[1]:
                r['results']['pretrained_repaired']['factor_accuracy']['individual_correct_up_to_sign'][2]=127
            return r
        with self.assertRaisesRegex(AssertionError,'V47_PRETRAINED_FACTOR_RECOVERY_FAILED'):
            self.invoke(repaired=broken)

    def test_incomplete_scratch_factor_audit_on_third_seed_rejected(self):
        def broken(*a,**k):
            r=deepcopy(pretend_v47(*a,**k))
            if a[0] == DEV_SEEDS[2]:
                r['results']['scratch_repaired']['factor_accuracy']['joint_full_state']=False
            return r
        with self.assertRaisesRegex(AssertionError,'V47_SCRATCH_FACTOR_RECOVERY_FAILED'):
            self.invoke(repaired=broken)

    def test_scratch_downstream_failure_independent_gate(self):
        def broken(*a,**k):
            r=deepcopy(pretend_v47(*a,**k))
            if a[0] == DEV_SEEDS[1]:
                r['results']['scratch_repaired']['new_five_correct']=639
            return r
        with self.assertRaisesRegex(AssertionError,'V47_SCRATCH_REPAIR_NOT_REPLICATED'):
            self.invoke(repaired=broken)

    def test_missing_factor_audit_is_not_counted_as_recovered(self):
        def broken(*a,**k):
            r=deepcopy(pretend_v47(*a,**k))
            del r['results']['pretrained_repaired']['factor_accuracy']['individual_correct_up_to_sign']
            return r
        with self.assertRaisesRegex((AssertionError,KeyError),'V47_PRETRAINED_FACTOR_RECOVERY_FAILED|individual_correct'):
            self.invoke(repaired=broken)

    def test_protected_or_partial_seeds_refused_before_execution(self):
        def must_not_run(*a,**k):raise AssertionError('BAD_RUN_REACHED')
        for seeds in ((64801,), (64701,), (64701,64702,64801),
                      (64701,64701,64703), []):
            with self.subTest(seeds=seeds), TemporaryDirectory() as d, self.assertRaisesRegex(ValueError,'EXACT_ONLY_THREE'):
                run_gate(Path(d),seeds,v46_study_seed=must_not_run,
                         v47_run_development_seed=must_not_run)

# Lightweight fake-sentence audit of provenance, including transformed vertices.
# The actual exact-repository integration test supplies authentic V46 Sentence,
# toggle_involution, state, and heldout-state predicates.
from dataclasses import dataclass
from types import SimpleNamespace
from scripts.v47_exact_checkout_gate import audit_graph_provenance

@dataclass(frozen=True)
class FakeRow:
    code: int
    factor: tuple
    def tokens(self):return (1,2,self.code,24,16,4,6,8)


def fake_graph_fixture():
    base=FakeRow(16,(1,0,0,0))
    changed=FakeRow(17,(0,0,0,0))
    transitions=((base.tokens(),changed.tokens(),base.tokens(),0),)
    feedback=((base.tokens(),base.tokens(),0,1),)
    anchors=(SimpleNamespace(anchors=((base.tokens(),0),(changed.tokens(),1))),)
    return base,changed,transitions,feedback,anchors


class GraphProvenanceTest(unittest.TestCase):
    def audit(self,*,heldout=(),transform_override=None,anchor_override=None):
        base,changed,triples,feedback,anchors=fake_graph_fixture()
        if anchor_override is not None:anchors=anchor_override
        move=lambda row,j: changed if transform_override is None else transform_override
        return audit_graph_provenance(triples,feedback,anchors,(base,),heldout,
                                      lambda row:row.factor,
                                      lambda row:row.factor not in heldout,move)

    def test_real_origin_and_transformed_vertex_control(self):
        x=self.audit()
        self.assertEqual(x['checked_source_vertices'],2)
        self.assertEqual(x['checked_transformed_vertices'],1)
        self.assertEqual(x['checked_anchored_vertices'],2)

    def test_injected_forbidden_state_in_transformed_vertex_must_fail(self):
        with self.assertRaisesRegex(AssertionError,'GRAPH_FORBIDDEN_FACTOR_STATE'):
            self.audit(heldout=((0,0,0,0),))

    def test_wrong_transformation_rejected(self):
        with self.assertRaisesRegex(AssertionError,'GRAPH_TRANSFORMATION_NOT_FROM_SOURCE'):
            self.audit(transform_override=FakeRow(18,(0,0,0,0)))

    def test_anchor_not_in_training_or_transforms_is_rejected(self):
        unknown=(1,2,19,24,16,4,6,8)
        with self.assertRaisesRegex(AssertionError,'GRAPH_ANCHOR_NOT_FROM_TRAIN_OR_TRANSFORM'):
            self.audit(anchor_override=(SimpleNamespace(anchors=((unknown,0),)),))


if __name__ == "__main__":
    unittest.main()
