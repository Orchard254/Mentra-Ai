"""Finite, deterministic development-only transfer protocol checks."""
import unittest
from scripts.benchmark_continual_transfer_dev import dataset,PEOPLE,VERBS,DEV_SEEDS

class ProtocolChecks(unittest.TestCase):
 def test_split_disjoint_in_complete_sentences(self):
  for s in DEV_SEEDS:
   data=dataset(s)
   assert (len(data['train']),len(data['val']),len(data['test']))==(504,72,144)
   sets={p:{r['sentence'] for r in v} for p,v in data.items()}
   self.assertFalse(sets['train']&sets['val'])
   self.assertFalse(sets['train']&sets['test'])
   self.assertFalse(sets['val']&sets['test'])
 def test_source_target_roles_swap_in_passive(self):
  data=dataset(722)
  for item in data['train']:
   sentence=item['sentence']
   actor=item['actor'].answer;recipient=item['recipient'].answer
   self.assertNotEqual(actor,recipient)
   if item['voice']=='active':
    self.assertTrue(sentence.startswith(actor+' '))
    self.assertTrue(sentence.endswith(' '+recipient+'.'))
   else:
    self.assertTrue(sentence.startswith(recipient+' is '))
    self.assertTrue(sentence.endswith(' by '+actor+'.'))
 def test_fresh_seeds_refused(self):
  for s in [64801,0,724,True]:
   with self.subTest(s=s),self.assertRaises(ValueError):dataset(s)
 def test_four_verb_pairs_and_names(self):
  self.assertEqual(len(PEOPLE),10)
  self.assertEqual(len(VERBS),4)
  self.assertEqual(len(set(PEOPLE)),10)

if __name__=='__main__':unittest.main()

# Verify batched decoding does not redefine the performance metric.
class BatchDecodingEquivalence(unittest.TestCase):
 def test_equals_original_greedy_decoder(self):
  import torch
  from mentra.model import MentraLM,ModelConfig
  from mentra.continual import ContinualMentra,Example
  from scripts.benchmark_continual_transfer_dev import batch_greedy
  torch.set_num_threads(2);torch.manual_seed(112)
  m=ContinualMentra(MentraLM(ModelConfig(context_size=64,n_layers=1,n_heads=4,d_model=32)),rank=4,readout_rank=8)
  m.add_skill('question')
  p=[Example('What happened '+str(i)+'? ','Ada') for i in range(8)]
  a=batch_greedy(m,'question',p,max_bytes=5)
  b=[m.complete(r.prompt,skill='question',max_bytes=5) for r in p]
  self.assertEqual(a,b)
