"""Post-run diagnostics; never updates weights or alters heldout labels."""
from __future__ import annotations
import collections,hashlib,json,random
from pathlib import Path
import numpy as np,torch
import e132_foundation as E
HERE=Path(__file__).resolve().parent

def diagnose():
 observations=E.build_observations();lex=E.Lexicon(observations);facts,cats=E.split_evaluation()
 rng=random.Random(41170)
 # Prespecified in diagnostic: repeat 300 random (sentence,mask) probes, same for each seed.
 train_probes=[]
 for _ in range(300):
  t=E.tokenize(rng.choice(observations));i=rng.randrange(len(t))
  train_probes.append({'tokens':t,'mask':i,'answer':t[i]})
 summaries=[]
 for seed in [1301,1302,1303]:
  ck=torch.load(HERE/f'seed_{seed}_neural.pt',weights_only=True)
  model=E.AttentionCloze(len(lex.words));model.load_state_dict(ck['weights']);model.eval()
  before=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
  train_correct=sum(lex.words[int(np.argmax(E.score_one(model,lex,x)[0]))]==x['answer'] for x in train_probes)
  by_template={}
  for tmpl in E.CATEGORY_TEMPLATES:
   ps={}
   attention={}
   for ent,kind in E.HELD.items():
    tokens=E.tokenize(tmpl.format(entity=ent,kind=kind));query={'tokens':tokens,'mask':len(tokens)-1}
    p,a=E.score_one(model,lex,query)
    ps[ent]={c:round(float(p[lex.ids[c]]),4) for c in ['animal','vehicle','plant']}
    attention[ent]=sorted([(tokens[i],round(float(a[i]),4)) for i in range(len(tokens)-1)],key=lambda q:-q[1])[:3]
   by_template[tmpl]={'category_probability_by_entity':ps,'top_attention':attention}
  final=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
  assert final==before==ck['fingerprint']
  summaries.append({'seed':seed,'train_mask_exact':train_correct,'train_mask_total':len(train_probes),'model_unchanged':True,'category_context_probe':by_template})
 out={'description':'Frozen-checkpoint training fit and entity influence diagnostics. Training probe answers seen in observed sentences, unlike the heldout transfer tests.', 'summaries':summaries}
 (HERE/'DIAGNOSIS.json').write_text(json.dumps(out,indent=2))
 print([(x['seed'],x['train_mask_exact']) for x in summaries])
 return out
if __name__=='__main__':diagnose()