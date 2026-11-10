"""V38 focused deterministic checks. No reserved fresh seed is trained here."""
import unittest
import torch
from mentra.native_lexical_transfer import (
    DEV_SEEDS,FRESH_SEEDS,ARMS,OLD_CFG,NEW_CFG,Case,make_split,to_tensors,
    NativePointer,expand_source,run_seed,accuracy,digest
)

class V38Tests(unittest.TestCase):
    def test_seed_sets_are_disjoint(self):
        self.assertEqual((len(DEV_SEEDS),len(FRESH_SEEDS)),(3,5))
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual(len(ARMS),4)

    def test_train_val_test_holdout_pairs(self):
        for syntax in ('old','new'):
            d={p:make_split(DEV_SEEDS[0],p,syntax) for p in ('train','val','test')}
            self.assertEqual([len(d[p]) for p in ('train','val','test')],[256,96,128])
            pairs=[{(v.actor,v.patient) for v in d[p]} for p in ('train','val','test')]
            self.assertTrue(pairs[0].isdisjoint(pairs[1]))
            self.assertTrue(pairs[1].isdisjoint(pairs[2]))
            self.assertTrue(pairs[0].isdisjoint(pairs[2]))
            for p in pairs:self.assertEqual(len(p),{'train':32,'val':8,'test':16}[('train','val','test')[pairs.index(p)]])

    def test_unseen_vocab_and_reordered_voice(self):
        case=Case(1,2,3,1,1,1)
        old=case.tokens('old');new=case.tokens('new')
        self.assertEqual(old,(1,3,18,27,17,5,7,8))
        self.assertEqual(new,(1,27,34,41,33,5,7,8))
        self.assertEqual(case.answer(),2)
        self.assertTrue(set(new[2:5])&set(range(32,42)))

    def test_old_new_teacher_labels_balanced(self):
        for syntax in ('old','new'):
            rows=make_split(DEV_SEEDS[0],'train',syntax)
            x,y=to_tensors(rows,syntax)
            self.assertEqual(x.shape,(256,8));self.assertEqual(y.shape,(256,))
            self.assertGreater(int((y==0).sum()),100)
            self.assertGreater(int((y==2).sum()),100)
            self.assertEqual(int((y==0).sum())+int((y==2).sum()),256)

    def test_bad_tokens_and_seed_refused(self):
        with self.assertRaises(ValueError):Case(1,1,1,0,0,0).tokens('old')
        with self.assertRaises(ValueError):make_split(58201,'training','new')
        with self.assertRaises(ValueError):make_split(57001,'train','old')

    def test_source_expansion_exact_old_predictions(self):
        seed=DEV_SEEDS[0]
        source=NativePointer(OLD_CFG,seed);source.add_route(seed,0)
        enlarged=expand_source(source,seed)
        train=to_tensors(make_split(seed,'test','old'),'old')
        with torch.no_grad():
            self.assertTrue(torch.equal(source(train[0],0),enlarged(train[0],0)))
        self.assertEqual(digest(source.route_params(0)),digest(enlarged.route_params(0)))
        self.assertEqual(enlarged.language_model.cfg.vocab_size,42)

    def test_source_old_input_within_old_vocabulary(self):
        seed=DEV_SEEDS[0]
        old=to_tensors(make_split(seed,'train','old'),'old')[0]
        new=to_tensors(make_split(seed,'train','new'),'new')[0]
        self.assertLess(int(old.max()),32)
        self.assertEqual(int(new.max()),41)
        self.assertTrue(bool((new[:,3]>=40).all()))
        self.assertTrue(bool((new[:,2]>=32).all()))

    def test_old_route_masked_query(self):
        seed=DEV_SEEDS[0]
        model=NativePointer(OLD_CFG,seed);model.add_route(seed,0)
        x=to_tensors(make_split(seed,'train','old'),'old')[0][:5]
        alternative=x.clone();alternative[:,-1]=11
        with torch.no_grad():self.assertTrue(torch.equal(model(x,0),model(alternative,0)))

    def test_two_routes_and_new_head_same_dimensions(self):
        model=NativePointer(NEW_CFG,DEV_SEEDS[0]);model.add_route(DEV_SEEDS[0],0)
        r=model.add_route(DEV_SEEDS[0],1)
        x=to_tensors(make_split(DEV_SEEDS[0],'train','new'),'new')[0][:3]
        self.assertEqual(tuple(model(x,r).shape),(3,5))
        self.assertEqual(sum(p.numel() for p in model.route_params(1)),624)

    def test_dev_one_seed_short_smoke_with_retention(self):
        result=run_seed(DEV_SEEDS[0],old_steps=40,new_steps=40)
        self.assertEqual(set(result['arms']),set(ARMS))
        frozen=result['arms']['frozen_new_rows']
        self.assertTrue(frozen['old_route_frozen'])
        self.assertTrue(frozen['old_embedding_rows_frozen'])
        self.assertEqual(frozen['old_retention_delta'],0)
        self.assertTrue(frozen['new_vocab_rows_updated'])
        self.assertEqual(frozen['old_examples_in_new_optimizers'],0)
        self.assertEqual(frozen['new_steps'],40)
        self.assertEqual(result['arms']['scratch']['old_test_before'],None)
        self.assertEqual(result['arms']['zero_shot']['new_steps'],0)

    def test_invalid_steps_rejected(self):
        with self.assertRaises(ValueError):run_seed(DEV_SEEDS[0],old_steps=0,new_steps=1)
        with self.assertRaises(ValueError):run_seed(DEV_SEEDS[0],old_steps=241,new_steps=1)

if __name__=='__main__':unittest.main()
