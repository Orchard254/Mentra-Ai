import unittest
import torch
from mentra.native_lora_factors import (
 DEV_SEEDS,FRESH_SEEDS,ARMS,NativeAttentionLoRAFactors,
 examples,triplets,fit_factor,run_seed,RoutedMentra,RANK
)
from mentra.native_relational_chain import tensors,correct,digest

class NativeLoRATests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2)
 def test_seeds_distinct(self):
  self.assertEqual(len(set(DEV_SEEDS+FRESH_SEEDS)),8)
  self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
 def test_arms_fixed(self):
  self.assertEqual(len(ARMS),4)
 def test_complete_split_lengths(self):
  self.assertEqual([len(examples(DEV_SEEDS[0],p)) for p in ('train','val','test')],[256,96,128])
 def test_disjoint_noun_pair_groups(self):
  sets=[{(s.agent,s.patient) for s in examples(DEV_SEEDS[0],p)} for p in ('train','val','test')]
  self.assertTrue(sets[0].isdisjoint(sets[1]))
  self.assertTrue(sets[0].isdisjoint(sets[2]))
  self.assertTrue(sets[1].isdisjoint(sets[2]))
 def test_intervention_labels_are_correct(self):
  for before,after,twice,action in triplets(DEV_SEEDS[0],examples(DEV_SEEDS[0],'train')):
   self.assertEqual(before,twice)
   self.assertIn(action,range(4))
   self.assertNotEqual(before,after)
 def test_no_new_embedding(self):
  s=RoutedMentra(DEV_SEEDS[0]);s.add_route(DEV_SEEDS[0],0)
  model=NativeAttentionLoRAFactors(s,DEV_SEEDS[0])
  names=[n for n,p in model.named_parameters() if p.requires_grad]
  self.assertFalse(any('embedding' in n or 'skip' in n or 'delta' in n for n in names))
  self.assertEqual(model.native is s.native,True)
  self.assertEqual(model.trainable_values(),512)
 def test_head_control_has_no_lora(self):
  s=RoutedMentra(DEV_SEEDS[0]);s.add_route(DEV_SEEDS[0],0)
  m=NativeAttentionLoRAFactors(s,DEV_SEEDS[0],0)
  self.assertIsNone(m.down)
  self.assertIsNone(m.up)
  self.assertEqual(m.trainable_values(),128)
 def test_lowrank_update_shape(self):
  s=RoutedMentra(DEV_SEEDS[0]);s.add_route(DEV_SEEDS[0],0)
  for r in (1,2,4,8):
   m=NativeAttentionLoRAFactors(s,DEV_SEEDS[0],r)
   self.assertEqual(tuple((m.up@m.down).shape),(72,24))
   self.assertEqual(m.trainable_values(),128+96*r)
 def test_zero_lora_exact_head_equivalence(self):
  s=RoutedMentra(DEV_SEEDS[0]);s.add_route(DEV_SEEDS[0],0)
  head=NativeAttentionLoRAFactors(s,DEV_SEEDS[0],0)
  lora=NativeAttentionLoRAFactors(s,DEV_SEEDS[0],4)
  x=torch.tensor([v.tokens() for v in examples(DEV_SEEDS[0],'train')[:10]])
  with torch.no_grad():self.assertTrue(torch.equal(head(x),lora(x)))
 def test_source_unchanged_after_short_factor_fit(self):
  seed=DEV_SEEDS[0]
  s=RoutedMentra(seed);s.add_route(seed,0)
  native_before=digest(s.native.parameters());route_before=digest(s.route_params(0))
  m=NativeAttentionLoRAFactors(s,seed)
  fit_factor(m,triplets(seed,examples(seed,'train')),seed,steps=3)
  self.assertEqual(native_before,digest(s.native.parameters()))
  self.assertEqual(route_before,digest(s.route_params(0)))
 def test_lora_parameters_update_during_fit(self):
  seed=DEV_SEEDS[0];s=RoutedMentra(seed);s.add_route(seed,0);m=NativeAttentionLoRAFactors(s,seed)
  before=m.up.detach().clone()
  fit_factor(m,triplets(seed,examples(seed,'train')),seed,steps=5)
  self.assertFalse(torch.equal(before,m.up.detach()))
 def test_unsupported_token_rejected(self):
  seed=DEV_SEEDS[0];s=RoutedMentra(seed);s.add_route(seed,0);m=NativeAttentionLoRAFactors(s,seed)
  fit_factor(m,triplets(seed,examples(seed,'train')),seed,steps=1)
  x=torch.tensor([examples(seed,'train')[0].tokens()]);x[0,3]=31
  with self.assertRaisesRegex(ValueError,'UNSUPPORTED_TOKEN'):m(x)
 def test_budget_checks(self):
  with self.assertRaises(ValueError):run_seed(DEV_SEEDS[0],factor_steps=0)
  with self.assertRaises(ValueError):run_seed(DEV_SEEDS[0],source_steps=201)
 def test_seed_checks(self):
  with self.assertRaises(ValueError):examples(62999,'train')
  with self.assertRaises(ValueError):examples(DEV_SEEDS[0],'unknown')
 def test_one_seed_smoke_retention(self):
  r=run_seed(DEV_SEEDS[0],source_steps=10,factor_steps=10)
  self.assertEqual(set(r['arms']),set(ARMS))
  for a in ARMS:
   v=r['arms'][a]
   self.assertEqual(v['old_correct_before'],v['old_correct_after'])
   self.assertEqual(v['factor_cost']['steps'],10)
   self.assertTrue(v['old_native_frozen'] and v['old_route_frozen'])
   self.assertFalse(v['learned_token_embeddings'])

if __name__=='__main__':unittest.main()
