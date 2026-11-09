"""Functional equivalence, deliberate insufficiency and disjoint probe tests."""
import unittest

from mentra.semantic_anchor_repair import FunctionalAnchorRepair
from mentra.semantic_anchor_study import DEV_SEEDS,split,run_seed


class FrozenToyConcept:
    def __init__(self,fn,name):
        self._fn=fn;self.features=tuple(range(8));self.fingerprint=name
    def predict(self,x):return bool(self._fn(x))
    def verify_unchanged(self):pass


def prior_concepts():
    return (FrozenToyConcept(lambda x:x[0]^x[1]^x[2],'source'),
            FrozenToyConcept(lambda x:x[0]^x[1]^x[2]^x[3],'target'))


def responses(mapping, concepts):
    return tuple(tuple(concept.predict(tuple(i==mapping[obs] for i in range(8)))
                       for concept in concepts) for obs in range(8))


class FunctionalAnchorContractTests(unittest.TestCase):
    def test_learns_equivalence_not_invented_unique_factor_identity(self):
        concepts=prior_concepts()
        align=FunctionalAnchorRepair(concepts)
        mapping=tuple((i+3)%8 for i in range(8))
        verdict=align.calibrate(responses(mapping,concepts))
        self.assertEqual(verdict.status,'VERIFIED_FOR_FROZEN_CONCEPTS')
        self.assertEqual(verdict.compatible_mappings,144)
        for bits in range(256):
            observed=tuple(bool(bits>>i&1) for i in range(8))
            canonical=[False]*8
            for action,phys in enumerate(mapping):canonical[phys]=observed[action]
            for k,concept in enumerate(concepts):
                self.assertEqual(align.predict(observed,k),concept.predict(tuple(canonical)))
        self.assertEqual(align.audit()['trusted_probe_labels'],16)
        self.assertEqual(align.audit()['raw_example_rows_saved'],0)

    def test_insufficient_probes_or_unexplained_labels_fail_closed(self):
        concepts=prior_concepts();align=FunctionalAnchorRepair(concepts)
        good=responses(tuple(range(8)),concepts)
        with self.assertRaises(ValueError):align.calibrate(good[:7])
        with self.assertRaises(ValueError):align.calibrate(tuple(tuple(0 for _ in range(2)) for _ in range(8)))
        self.assertIsNone(align.predict(tuple(False for _ in range(8)),0))
        corrupted=list(good);corrupted[0]=(True,False)
        verdict=align.calibrate(tuple(corrupted))
        self.assertEqual(verdict.status,'CONTRADICTION')
        self.assertIsNone(align.predict(tuple(False for _ in range(8)),0))

    def test_underdetermined_simple_probes_refuse_overconfident_identity(self):
        # AND is false for every one-hot input. These probes cannot identify
        # even its two relevant physical factors: 8! possible assignments.
        concepts=(FrozenToyConcept(lambda x:x[0] and x[1],'and'),)
        align=FunctionalAnchorRepair(concepts)
        verdict=align.calibrate(responses(tuple(range(8)),concepts))
        self.assertEqual(verdict.status,'UNDERIDENTIFIED')
        self.assertIsNone(align.predict(tuple(True for _ in range(8)),0))

    def test_all_consistent_mappings_must_agree_before_answering(self):
        # A new conjunctive concept does not have distinctive singleton effects,
        # so all 144 mappings consistent with the two parity priors remain.
        # A conjunctive question can vary across those mappings: abstain.
        base=prior_concepts()
        concepts=base+(FrozenToyConcept(lambda x:x[0] and x[1],'new_and'),)
        align=FunctionalAnchorRepair(concepts)
        mapping=tuple(range(8))
        verdict=align.calibrate(responses(mapping,concepts))
        self.assertEqual(verdict.compatible_mappings,144)
        test=tuple(i in (0,2) for i in range(8))
        self.assertIsNone(align.predict(test,2))

    def test_stale_alignment_is_revoked_when_corrective_probes_conflict(self):
        concepts=prior_concepts();align=FunctionalAnchorRepair(concepts)
        valid=responses(tuple(range(8)),concepts)
        self.assertEqual(align.calibrate(valid).status,'VERIFIED_FOR_FROZEN_CONCEPTS')
        bad=list(valid);bad[0]=(True,False)
        self.assertEqual(align.calibrate(tuple(bad)).status,'CONTRADICTION')
        self.assertIsNone(align.predict(tuple(False for _ in range(8)),1))

    def test_no_overlap_among_supervision_probes_and_heldout(self):
        probe_states={tuple(i==j for i in range(8)) for j in range(8)}
        for seed in DEV_SEEDS:
            a,b,test=split(seed)
            self.assertEqual((len(a),len(b),len(test)),(80,64,104))
            self.assertEqual(len(set(a+b+test)|probe_states),256)
            self.assertFalse(probe_states & set(a+b+test))

    def test_adversarial_timing_repaired_by_trusted_functional_probes(self):
        for seed in DEV_SEEDS:
            result=run_seed(seed)
            self.assertEqual(result['anchor_verdict']['status'],'VERIFIED_FOR_FROZEN_CONCEPTS')
            self.assertEqual(result['anchor_verdict']['possible_action_permutations'],144)
            self.assertEqual(result['target']['correct'],104)
            self.assertEqual(result['source_retention']['correct'],104)
            self.assertFalse(result['misleading_temporal_signature']['mastered'])
            self.assertFalse(result['no_repair']['mastered'])
            self.assertTrue(result['missing_probe_rejected'])
            self.assertTrue(result['source_frozen'] and result['target_frozen'])
            self.assertEqual(result['real_costs']['new_room_anchor_labels'],16)

if __name__=='__main__':unittest.main()
