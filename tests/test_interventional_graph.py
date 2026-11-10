"""V40 bounded intervention graph and generic neural combination verification."""
import itertools
import unittest
import torch
from mentra.factor_transfer import (DEV_SEEDS,FRESH_SEEDS,Sentence,examples_map,
                                    pair_pool,change)
from mentra.interventional_graph import (ARM_NAMES, TASK_STEPS, IdentifiedFactors,
    Unidentifiable, identify_factors, polynomial_features, encoded, run_seed,
    LABEL_BUDGET)

class FactorGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=DEV_SEEDS[0]
        cls.pool=pair_pool(cls.seed)
        cls.g=identify_factors(cls.pool)

    def test_reserved_seeds_separate(self):
        self.assertEqual((len(DEV_SEEDS),len(FRESH_SEEDS)),(3,5))
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual(len(ARM_NAMES),6)

    def test_split_disjoint_pairs(self):
        d={p:examples_map(self.seed,p) for p in ('train','val','test')}
        self.assertEqual([len(d[p]) for p in d],[256,96,128])
        groups=[{(s.agent,s.patient) for s in d[p]} for p in d]
        for x,y in itertools.combinations(groups,2):self.assertTrue(x.isdisjoint(y))

    def test_pair_changes_are_labeled_actions_not_bit_targets(self):
        self.assertEqual(len(self.pool),512)
        self.assertEqual({p[3] for p in self.pool},{0,1,2,3})
        self.assertEqual({len(p) for p in self.pool},{4})
        self.assertEqual([sum(p[3]==a for p in self.pool) for a in range(4)],[128]*4)

    def test_two_step_verb_cycle_is_parity_preserving(self):
        s=Sentence(0,1,0,0,0,0)
        self.assertEqual(change(s,1).verb,1)
        self.assertEqual(change(change(s,1),1).verb,2)
        self.assertEqual(change(change(change(change(s,1),1),1),1).verb,0)

    def test_factor_localization_without_rule_answers(self):
        self.assertEqual(self.g.positions,(1,3,5,6))
        self.assertEqual(self.g.support,(128,128,128,128))
        self.assertEqual(len(self.g.maps[1]),4)

    def test_four_values_verb_parity_colored(self):
        colors=self.g.maps[1]
        self.assertEqual(colors[24],colors[26]);self.assertEqual(colors[25],colors[27])
        self.assertNotEqual(colors[24],colors[25])

    def test_intervention_factor_matches_true_states_up_to_flip(self):
        rows=examples_map(self.seed,'test')
        signals=[[s.voice,s.verb%2,s.negative,s.past] for s in rows]
        codes=[self.g.encode(s.tokens()) for s in rows]
        for j in range(4):
            same=sum(codes[i][j]==signals[i][j] for i in range(len(rows)))
            self.assertIn(same,(0,len(rows)))

    def test_unknown_tokens_fail_closed(self):
        x=list(examples_map(self.seed,'test')[0].tokens());x[3]=31
        with self.assertRaisesRegex(Unidentifiable,'UNSEEN_FACTOR_TOKEN'):self.g.encode(x)

    def test_snapshot_has_no_observation_history(self):
        d=self.g.snapshot()
        self.assertEqual(d['raw_example_rows_retained'],0)
        self.assertEqual(d['positions'],[1,3,5,6])
        self.assertNotIn('pairs',d)

    def test_scrambled_action_ids_fail_identification(self):
        from random import Random
        shuffled=list(self.pool)
        ids=[p[3] for p in shuffled];Random('corrupt').shuffle(ids)
        corrupt=[(p[0],p[1],p[2],ids[i]) for i,p in enumerate(shuffled)]
        with self.assertRaises(Unidentifiable):identify_factors(corrupt)

    def test_missing_actions_fail(self):
        with self.assertRaises(Unidentifiable):identify_factors(self.pool[:3])
        with self.assertRaises(Unidentifiable):identify_factors([])

    def test_odd_cycle_refused(self):
        pool=list(self.pool)
        # Inject 24--26 into previously bipartite verb cycle 24--25--26--27--24.
        base=Sentence(0,1,0,0,0,0)
        a=list(base.tokens());b=list(a);b[3]=26
        pool.append((tuple(a),tuple(b),tuple(a),1))
        with self.assertRaises(Unidentifiable):identify_factors(pool)

    def test_degree4_generic_basis_complete(self):
        states=torch.tensor(list(itertools.product((0.,1.),repeat=4)))
        self.assertEqual(polynomial_features(states,4).shape,(16,16))
        self.assertEqual(polynomial_features(states,3).shape,(16,15))
        target=polynomial_features(states,4)[:,-1]
        lower=polynomial_features(states,3)
        self.assertTrue(torch.allclose(lower.T@target,torch.zeros(15)))

    def test_input_validation(self):
        with self.assertRaises(ValueError):polynomial_features(torch.zeros(2,4),5)
        with self.assertRaises(ValueError):run_seed(42,steps=40)
        with self.assertRaises(ValueError):run_seed(self.seed,steps=0)

    def test_no_target_formula_in_factor_discovery(self):
        a=identify_factors(self.pool)
        # No task number, task labels, heldout labels, or target-function formula
        # is passed to the discovery routine, and results are deterministic.
        b=identify_factors(tuple(reversed(self.pool)))
        self.assertEqual(a.snapshot(),b.snapshot())

    def test_development_smoke_no_replay_and_query_budgets(self):
        r=run_seed(self.seed,steps=20)
        self.assertTrue(r['ood_unseen_token_refused'])
        self.assertEqual(r['active_state_coverage'],16)
        self.assertEqual(r['arms']['graph_active16']['distinct_current_labels_per_task'],16)
        self.assertEqual(r['arms']['raw_mlp_random64']['distinct_current_labels_per_task'],64)
        self.assertEqual(len(r['arms']),6)
        for arm,record in r['arms'].items():
            self.assertEqual(record['forgotten_old_correct'],0)
            self.assertTrue(record['old_native_source_stable'])
            self.assertTrue(record['old_source_route_stable'])
            self.assertTrue(all(x['old_labeled_replay']==0 and x['future_test_labels_in_gradients']==0
                                for x in record['stages']))
            self.assertTrue(all(x['previous_readout_hashes_unchanged'] for x in record['stages']))

if __name__=='__main__':unittest.main()
