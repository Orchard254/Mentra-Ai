"""E134: query existing E132/E133 saved models without training or filtering outputs.

The models predict one masked vocabulary word, NOT a free-form list. We use
inverse category assertions to test category->member retrieval. All top-k words
are taken from the model's whole learned vocabulary, not a provided animal list.
"""
from __future__ import annotations
import sys, json, hashlib, os
from pathlib import Path
import torch
import numpy as np
BASE=Path(os.environ.get('MENTRA_E133_DIR', Path(__file__).resolve().parent/'e133_parent'))
if not BASE.is_dir():
    BASE=Path('/mnt/data/mentra_e133_failure_debug')
sys.path.insert(0,str(BASE/'e132_parent'))
import e132_foundation as E
OUT=Path(__file__).resolve().parent
SEEDS=(1301,1302,1303)
ARMS=('PARENT','A','B','C')
PROMPTS=[
 'the [MASK] is a type of animal',
 'the classification for the [MASK] is animal',
 'the category of the [MASK] is animal',
 'the [MASK] is a type of vehicle',
 'the [MASK] is a type of plant',
]

def get_model(seed,arm,lex):
 path=(BASE/'e132_parent'/f'seed_{seed}_neural.pt' if arm=='PARENT' else BASE/f'seed_{seed}_arm_{arm}.pt')
 ck=torch.load(path,map_location='cpu',weights_only=True)
 assert ck['fingerprint'] == hashlib.sha256(b''.join(w.detach().numpy().tobytes() for w in ck['weights'].values())).hexdigest(),str(path)
 assert (arm!='PARENT' or ck['lexicon']==lex.words)
 model=E.AttentionCloze(len(lex.words));model.load_state_dict(ck['weights']);model.eval()
 return model,hashlib.sha256(path.read_bytes()).hexdigest()

def make_rec(prompt):
 # Avoid changing raw punctuation/structure; E.tokenize tokenizes [MASK] as mask.
 tokens=E.tokenize(prompt)
 assert tokens.count('mask')==1,prompt
 at=tokens.index('mask');tokens[at]='<mask>'
 return {'tokens':tokens,'mask':at}

def observed_category_examples(obs):
 # Read explicit animal relationships from actual observations, not KINDS mapping.
 a=set()
 for s in obs:
  t=E.tokenize(s)
  if 'animal' in t:
   for ix,w in enumerate(t):
    if w in ['the','a'] and ix+1 < len(t):
     candidate=t[ix+1]
     if candidate not in ('category','classification','type') and candidate!='animal':
      a.add(candidate)
 return sorted(a)

def probe():
 torch.set_num_threads(1)
 obs=E.build_observations()
 lex=E.Lexicon(obs)
 result={'description':'Frozen E132/E133 next-token masked-slot probe. The models cannot respond to open-ended list instructions; no new training, no candidate filtering.',
         'prompts':PROMPTS,'explicitly_category_taught_animals':observed_category_examples(obs),
         'vocabulary_size':len(lex.words)-3,'predictions':[]}
 for sd in SEEDS:
  for arm in ARMS:
   model,sha=get_model(sd,arm,lex)
   cases=[]
   for prompt in PROMPTS:
    rec=make_rec(prompt)
    p,a=E.score_one(model,lex,rec)
    top=np.argsort(p)[::-1][:12]
    raw=[{'word':lex.words[int(i)],'probability':round(float(p[int(i)]),5)} for i in top]
    ent_pos=rec['mask']
    context=[(rec['tokens'][i],round(float(a[i]),4)) for i in range(len(a)) if i!=ent_pos]
    context.sort(key=lambda x:x[1],reverse=True)
    cases.append({'prompt':prompt,'raw_top12':raw,'attention_top6':context[:6],
                  'known_animal_top4':[(word,round(float(p[lex.ids[word]]),5)) for word in ['cow','goat','horse','sheep']]})
   result['predictions'].append({'seed':sd,'arm':arm,'checkpoint_sha256':sha,'cases':cases})
 (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
 print('Observed explicit animal examples:',result['explicitly_category_taught_animals'])
 for pred in result['predictions']:
  print('MODEL',pred['seed'],pred['arm'])
  for c in pred['cases'][:3]:
   print(' ',c['prompt'],'=>',[(x['word'],x['probability']) for x in c['raw_top12'][:8]])
 return result
if __name__=='__main__':probe()