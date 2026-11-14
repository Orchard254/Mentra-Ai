"""Measure actual category-conditioning of original E132/E133 cloze heads, no training."""
import sys,json,torch,numpy as np
from pathlib import Path
sys.path.insert(0,'/mnt/data/mentra_e134_animal_list_probe')
import run_probe as P
E=P.E
obs=E.build_observations();lex=E.Lexicon(obs)
animals={'cow','horse','sheep','goat'}
generating='give me a list of animals'
oov=sorted(set(E.tokenize(generating))-set(lex.words))
results=[]
for sd in P.SEEDS:
 for arm in P.ARMS:
  model,sha=P.get_model(sd,arm,lex)
  dists={}
  for label in ['animal','vehicle','plant']:
   pr=P.make_rec(f'the [MASK] is a type of {label}')
   p,a=E.score_one(model,lex,pr)
   dists[label]=p
  tv_av=0.5*float(np.abs(dists['animal']-dists['vehicle']).sum())
  tv_ap=0.5*float(np.abs(dists['animal']-dists['plant']).sum())
  ranks=np.argsort(dists['animal'])[-12:][::-1]
  top5=[lex.words[int(i)] for i in ranks[:5]]
  results.append({'seed':sd,'arm':arm,'top1_by_category':{k:lex.words[int(np.argmax(v))] for k,v in dists.items()},
                 'animal_top5':top5,'animal_words_top5':len(animals&set(top5)),
                 'TV_animal_vs_vehicle':tv_av,'TV_animal_vs_plant':tv_ap})
summary={'open_instruction':generating,'unknown_words_in_open_instruction':oov,
         'category_taught_in_observations':P.observed_category_examples(obs),
         'entity_category_mask_query':'the [MASK] is a type of animal',
         'notes':'Top-k is NOT a generated list. It is a diagnostic sorting 63 vocabulary probabilities for a single cloze position. No category-word filtering at inference.',
         'per_model':results}
Path('/mnt/data/mentra_e134_animal_list_probe/SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
print('OOV instruction words:',oov)
for z in results:
 print(z['seed'],z['arm'],'top1 by category',z['top1_by_category'],'top5 animal',z['animal_words_top5'],'TV',round(z['TV_animal_vs_vehicle'],4),round(z['TV_animal_vs_plant'],4))