import unittest
from mentra.behavioral_contract import (ReuseContract, KnownInputSchema,
    independent_verification_size, hypergeom_zero_miss, verify_reuse, guard_inference)


def token(a=16,b=17,voice=2,verb=24,polarity=4,tense=6):
    return (1,voice,a,verb,b,polarity,tense,8)


class BehavioralContractTests(unittest.TestCase):
    def setUp(self):
        self.inputs={'train':[token(a=16+(i%8),b=16+((i+1)%8)) for i in range(256)],
                     'val':[token(a=16+(i%8),b=16+((i+2)%8)) for i in range(96)]}
        self.preds={'train':[0]*256,'val':[0]*96}
        self.selected={'train':list(range(24)),'val':list(range(8))}
        self.calls=[]

    def run_route(self,kind='exact',changed=None, inputs=None, alpha=.05):
        changed=changed or set()
        def teacher(split,i):
            self.calls.append((split,i))
            return 2 if (split,i) in changed else 0
        return verify_reuse(inputs=inputs or self.inputs,predicted=self.preds,
            teacher=teacher,selection=self.selected,
            contract=ReuseContract(kind,max_false_acceptance_probability=alpha),
            independent_seed='dev-57001')

    def test_exact_match_requires_census(self):
        r=self.run_route()
        self.assertEqual((r['decision'],r['queried_labels']),('REUSE',352))
        self.assertEqual(len(set(self.calls)),352)
        self.assertEqual(r['certificate']['false_acceptance_probability_bound'],0)

    def test_exact_one_hidden_noun_exception_cannot_be_reused(self):
        r=self.run_route(changed={('val',95)})
        self.assertEqual(r['decision'],'LEARN_NEW')
        self.assertEqual(r['reason'],'OBSERVED_CONTRADICTION')
        self.assertEqual(self.calls[-1],('val',95))

    def test_quality_has_150_probes_not_352(self):
        r=self.run_route('quality')
        self.assertEqual((r['decision'],r['queried_labels']),('REUSE',150))
        self.assertEqual(r['certificate']['independent_additional_samples'],{'train':65,'val':53})
        self.assertEqual(r['certificate']['false_acceptance_probability_bound'],.05)

    def test_quality_may_accept_rare_exception_but_does_not_claim_exact(self):
        base=self.run_route('quality')
        observed={(x['split'],x['index']) for x in base['asked']}
        concealed=next((split,i) for split,n in [('train',256),('val',96)]
                       for i in range(n) if (split,i) not in observed)
        self.calls.clear()
        r=self.run_route('quality',changed={concealed})
        self.assertEqual(r['decision'],'REUSE')
        self.assertEqual(r['certificate']['scope'],'static known train+validation pools only')

    def test_unknown_noun_refused_before_spending_labels(self):
        inp={k:list(v) for k,v in self.inputs.items()}
        inp['train'][30]=token(a=28)
        r=self.run_route(inputs=inp)
        self.assertEqual((r['decision'],r['reason'],r['queried_labels']),
                         ('EXPAND_REPRESENTATION','UNSEEN_NOUN',0))
        self.assertFalse(self.calls)
        self.assertEqual(guard_inference(token(a=28)),'ABSTAIN_UNSUPPORTED_DOMAIN')

    def test_unknown_voice_refused_and_old_input_permitted(self):
        inp={k:list(v) for k,v in self.inputs.items()}
        inp['val'][20]=token(voice=13)
        r=self.run_route(inputs=inp)
        self.assertEqual((r['decision'],r['reason']),('EXPAND_REPRESENTATION','UNSEEN_VOICE'))
        self.assertEqual(guard_inference(token()),'REUSE_ALLOWED_DOMAIN')
        self.assertEqual(guard_inference(token(voice=13)),'ABSTAIN_UNSUPPORTED_DOMAIN')

    def test_hypergeometric_exact_validation(self):
        self.assertEqual(independent_verification_size(232,11,.025),65)
        self.assertEqual(independent_verification_size(88,4,.025),53)
        self.assertLessEqual(hypergeom_zero_miss(232,11,65),.025)
        self.assertGreater(hypergeom_zero_miss(232,11,64),.025)

    def test_zero_remaining_selection_sample(self):
        self.assertEqual(independent_verification_size(0,1,.025),0)
        self.assertEqual(hypergeom_zero_miss(0,0,0),1.0)
        with self.assertRaises(ValueError):hypergeom_zero_miss(2,3,1)

    def test_validation_fails_closed(self):
        with self.assertRaises(ValueError):ReuseContract('quality',minimum_accuracy=1.0)
        with self.assertRaises(ValueError):ReuseContract('exhaustive')
        with self.assertRaises(ValueError):ReuseContract('quality',max_false_acceptance_probability=1.0)
        with self.assertRaises(ValueError):
            verify_reuse(inputs=self.inputs,predicted=self.preds,teacher=lambda x,y:0,
                         selection={'train':[0,0],'val':[]},contract=ReuseContract('exact'),
                         independent_seed='dev')

    def test_callback_invalid_teacher_label(self):
        with self.assertRaises(ValueError):
            verify_reuse(inputs=self.inputs,predicted=self.preds,teacher=lambda x,y:9,
                         selection=self.selected,contract=ReuseContract('exact'),
                         independent_seed='dev')

    def test_reject_in_initial_selection(self):
        r=self.run_route(changed={('train',0)})
        self.assertEqual(r['decision'],'LEARN_NEW')
        self.assertEqual(r['queried_labels'],1)

if __name__=='__main__':unittest.main()
