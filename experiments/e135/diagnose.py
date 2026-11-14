"""Post-primary, no-training E135 error analysis and counterfactual probes."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from e135_experiment import *

def load(seed,ordered):
 name='ordered_neural' if ordered else 'bag_neural'
 m=EvidenceNet(ordered=ordered)
 m.load_state_dict(torch.load(HERE/f'{name}_seed{seed}.pt',map_location='cpu',weights_only=True));m.eval()
 return m

def judge(m,entity,cat,sentences,threshold):
 rows=[(s,entity,cat,0) for s in sentences]
 p=score(m,rows);rank=np.argsort(p)[::-1]
 return {'member':bool(float(p.max())>=threshold),'score':round(float(p.max()),5),'best_evidence':sentences[int(rank[0])],
         'top':[{'evidence':sentences[int(i)],'score':round(float(p[int(i)]),5)} for i in rank[:3]]}

def main():
 r=json.loads((HERE/'RESULTS.json').read_text())
 q=['the cow is a type of animal','today the horse belongs to the animal category','the sheep is classified as animal',
    'the goat eats grass','the goat drinks water','the goat is near the animal poster',
    'the truck is not a type of animal','the truck is a type of vehicle',
    'a sign for animal stands near the tractor','the cactus is a type of plant',
    'the rose is a type of plant','someone mentioned animal and goat together']
 entities=['cow','horse','sheep','goat','truck','tractor','cactus','rose']
 gold=['cow','horse','sheep']
 out={'corpus':q,'known_members':gold,'entity_status':{'goat':'no explicit category label; do not auto-promote from similarities'},'runs':{}}
 for seed in [41,42,43]:
  m=load(seed,True);threshold=r['runs'][str(seed)]['ordered_neural']['threshold']
  pred={e:judge(m,e,'animal',q,threshold) for e in entities}
  src='the cow is a type of animal'
  variants={'direct':src,'remove_type':'the cow is a of animal','remove_identity':'the deer is a type of animal','add_negation':'the cow is not a type of animal',
            'irrelevant_prefix':'according to the notes the cow is a type of animal','reverse_roles':'the animal is a type of cow',
            'unrelated_mention':'someone mentioned animal and cow together'}
  scores=score(m,[(s,'cow','animal',0) for s in variants.values()])
  occlusion={k:round(float(v),6) for k,v in zip(variants,scores)}
  sample_fps=[x for x in r['runs'][str(seed)]['ordered_neural']['failures'] if x['predicted']==1 and x['actual']==0][:4]
  sample_fns=[x for x in r['runs'][str(seed)]['ordered_neural']['ood_failures'] if x['predicted']==0 and x['actual']==1][:4]
  out['runs'][str(seed)]={'animal_members':[e for e in entities if pred[e]['member']],'decisions':pred,'counterfactual':occlusion,
     'false_positive_examples':sample_fps,'heldout_paraphrase_false_negatives':sample_fns,
     'top_correct_known':r['runs'][str(seed)]['ordered_neural']['world_list_known_templates']['top_evidence_recall'],
     'top_correct_unseen':r['runs'][str(seed)]['ordered_neural']['world_list_UNSEEN_templates']['top_evidence_recall']}
 (HERE/'DIAGNOSIS.json').write_text(json.dumps(out,indent=2))
 print('E135 CONTROLLED REAL-WORD EXAMPLE (NO MODEL TRAINING)')
 for seed,s in out['runs'].items():
  print('seed',seed,'animals',s['animal_members'])
  print('  cf',s['counterfactual'])
  print('  wrong examples:',[(v['top_evidence'],v['score']) for v in s['false_positive_examples'][:2]])
 print('Saved',HERE/'DIAGNOSIS.json')

if __name__=='__main__':main()