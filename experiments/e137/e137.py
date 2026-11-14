"""E137: unsupervised recurring-span + slot induction from raw controlled sentences.

NOT neural and NOT a general grammar learner. Training input exclusively list[str].
The world hidden-feature metadata is accessible only to oracle/evaluation code.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, math, random, re, statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
CATS={
 'animal':['eats grass','drinks water','makes sounds','has hooves','sleeps in a barn','produces milk'],
 'vehicle':['uses fuel','travels on roads','has wheels','carries goods','needs servicing','parks indoors'],
 'plant':['needs soil','grows leaves','absorbs sunlight','has roots','produces flowers','absorbs water'],
 'appliance':['uses electricity','has switches','processes signals','produces heat','needs cleaning','stays indoors'],
}
SHARED=['is found on a farm','is seen outside','is near water','is next to a fence','is painted green','is observed in town','is seen in a photograph','appears in a report']
INCIDENTAL=[f'is noted by observer {c}' for c in 'abcdefghijk']
STYLES=[
 'The {entity} {fact}.',
 'Today the {entity} {fact}.',
 'A witness reported that the {entity} {fact}.',
 'According to a diary the {entity} {fact}.',
 'In the report someone observed that the {entity} {fact}.',
 'People recorded that the {entity} {fact}.',
]

def tok(s):return tuple(re.findall(r"[a-z]+",s.lower()))

def nonce(rng,seen):
 while True:
  s=''.join(rng.choice('bcdfghjklmnpqrstvwxyz') for _ in range(6))
  if s not in seen:
   seen.add(s);return s

def make_world(seed,style_mode='balanced'):
 rng=random.Random(seed); seen=set(); sentences=[]; features={};truth={};anchors={};held=[];hard=[]
 for cat,feat in CATS.items():
  en=[nonce(rng,seen) for _ in range(8)]
  anchors[cat]=en[:2]
  for i,e in enumerate(en):
   ishard=i>=6
   core=rng.sample(feat,2 if ishard else 4)
   shared=rng.sample(SHARED,4 if ishard else 2)
   chosen=core+shared+rng.sample(INCIDENTAL,1)
   rng.shuffle(chosen)
   features[e]=chosen;truth[e]=cat
   if i>=2:held.append(e)
   if ishard:hard.append(e)
   for f in chosen:
    style=rng.randrange(len(STYLES)) if style_mode=='balanced' else 0
    sentences.append(STYLES[style].format(entity=e,fact=f))
 rng.shuffle(sentences)
 return {'sentences':sentences,'features':features,'truth':truth,'anchors':anchors,'held':held,'hard':hard}

class PatternMemory:
 """Data-driven single-hole templates and reusable multiword context motifs."""
 def __init__(self,min_slot_frames=2,min_motif_entities=2):
  self.min_slot_frames=min_slot_frames;self.min_motif_entities=min_motif_entities

 def fit(self,sentences):
  self.sentences=list(sentences); seq=[tok(s) for s in sentences]
  self.seq=seq
  frequency=collections.Counter(t for row in seq for t in row)
  frames=collections.defaultdict(lambda:collections.defaultdict(set))
  for rowid,row in enumerate(seq):
   for size in range(4,7):
    for i in range(len(row)-size+1):
     window=row[i:i+size]
     for hole in range(1,size-2):
      frame=window[:hole]+('*',)+window[hole+1:]
      frames[frame][window[hole]].add(rowid)
  slot_evidence=collections.defaultdict(set)
  example_frames=collections.defaultdict(list)
  for frame,alts in frames.items():
   if len(alts)<2:continue
   right=frame[frame.index('*')+1:]
   # Independent varying predicate contexts, not merely duplicate windows.
   rel_context=right[:2]
   for t,source_rows in alts.items():
    if not (3<=frequency[t]<=int(0.18*len(seq))+1):continue
    slot_evidence[t].add(rel_context)
    if len(example_frames[t])<6:example_frames[t].append(' '.join(frame))
  self.inferred_entities={e for e,ctxs in slot_evidence.items() if len(ctxs)>=self.min_slot_frames}
  self.slot_support={e:len(contexts) for e,contexts in slot_evidence.items()}
  self.slot_examples=dict(example_frames)

  # Candidate contexts from each inferred entity: no supplied feature names.
  entity_contexts=collections.defaultdict(list)
  motif_docs=collections.defaultdict(set)
  for e in self.inferred_entities:
   for rowid,row in enumerate(seq):
    if e not in row:continue
    pos=row.index(e)
    suffix=row[pos+1:]
    if not suffix:continue
    cand=set()
    for n in (2,3,4):
     for i in range(min(2,max(0,len(suffix)-n+1))):
      if i+n<=len(suffix):cand.add(tuple(suffix[i:i+n]))
    entity_contexts[e].append((rowid,cand))
    for c in cand:motif_docs[c].add(e)
  # Dynamic, MDL-inspired reduction: prefer recurring spans; exclude one-off/style fragments.
  accepted={m for m,entities in motif_docs.items()
            if len(entities)>=self.min_motif_entities and len(m)>=2
            and len(entities)*(len(m)-1) > len(m)+1}
  # Keep all supported spans; rank and consolidate by independent entity evidence.
  self.motif_support={m:len(motif_docs[m]) for m in accepted}
  self.provisional={m for m,es in motif_docs.items() if len(es)==1}
  self.entity_motifs={e:set().union(*(cs for _,cs in ex)) & accepted
                      for e,ex in entity_contexts.items()}
  self.frames_count=sum(1 for a in frames.values() if len(a)>=2)
  self.motifs=accepted
  return self

 def score(self, e, anchors, method='mdl'):
  features=self.entity_motifs.get(e,set())
  if method=='count':weights={m:1 for m in self.motifs}
  else:
   n=len(self.inferred_entities)
   weights={m: math.log((n+1)/(self.motif_support[m]+1))+1 for m in self.motifs}
  scores={}
  for cat,ens in anchors.items():
   vals=[]
   for a in ens:
    others=self.entity_motifs.get(a,set())
    inter=features & others;union=features|others
    num=sum(weights[m] for m in inter)
    denom=sum(weights[m] for m in union)
    vals.append(num/max(1e-12,denom))
   scores[cat]=sum(vals)/len(vals)
  return scores


def raw_tfidf(sentences,entities,anchors,min_n=1,max_n=1):
 """Generic lexical baseline; only query names used to gather raw sentences."""
 seq=[tok(s) for s in sentences]
 docs={}
 for e in entities:
  feats=set()
  for row in seq:
   if e not in row:continue
   row=tuple('<name>' if x==e else x for x in row)
   for n in range(min_n,max_n+1):
    feats.update(tuple(row[i:i+n]) for i in range(len(row)-n+1))
  docs[e]=feats
 df=collections.Counter(m for v in docs.values() for m in v)
 n=len(entities)
 def score(e):
  f=docs[e];out={}
  for cat,es in anchors.items():
   vals=[]
   for a in es:
    g=docs[a];inter=f&g;union=f|g
    weight=lambda s:math.log((n+1)/(df[s]+1))+1
    vals.append(sum(map(weight,inter))/max(1e-12,sum(map(weight,union))))
   out[cat]=sum(vals)/len(vals)
  return out
 return score

def oracle_predict(w,e):
 f=set(w['features'][e]);scores={}
 for cat,as_ in w['anchors'].items():
  vals=[]
  for a in as_:
   aa=set(w['features'][a]);vals.append(len(f&aa)/len(f|aa))
  scores[cat]=sum(vals)/len(vals)
 return scores

def prediction(scores):return max(sorted(scores),key=lambda k:scores[k])

def run_world(i):
 w=make_world(100003+i*13007)
 model=PatternMemory().fit(w['sentences'])
 all_entities=list(w['features'])
 uni=raw_tfidf(w['sentences'],all_entities,w['anchors'],1,1)
 bi=raw_tfidf(w['sentences'],all_entities,w['anchors'],2,3)
 rng=random.Random(3291+i)
 # Shuffled-context null: preserve motif counts, break query/entity alignment.
 es=sorted(model.entity_motifs);permutation=es.copy();rng.shuffle(permutation)
 shuffled=dict(zip(es,(model.entity_motifs[x] for x in permutation)))
 null=PatternMemory();null.__dict__.update(model.__dict__);null.entity_motifs=shuffled
 evals={k:[] for k in ['pattern_mdl','pattern_count','raw_unigram','raw_2_3gram','shuffled_motifs','oracle_feature_jaccard']}
 for e in w['held']:
  methods={
    'pattern_mdl':model.score(e,w['anchors'],'mdl'),
    'pattern_count':model.score(e,w['anchors'],'count'),
    'raw_unigram':uni(e),
    'raw_2_3gram':bi(e),
    'shuffled_motifs':null.score(e,w['anchors'],'mdl'),
    'oracle_feature_jaccard':oracle_predict(w,e)}
  for method,scores in methods.items():
   guess=prediction(scores)
   evals[method].append({'entity':e,'truth':w['truth'][e],'guess':guess,'correct':guess==w['truth'][e], 'hard':e in w['hard'],'scores':scores})
 true_set=set(w['features']);induced=model.inferred_entities
 intro={'world':i,'observation_count':len(w['sentences']),'total_true_entities':len(true_set),
         'inferred_entity_count':len(induced),'true_entity_recall':len(induced&true_set)/len(true_set),
         'entity_precision':len(induced&true_set)/max(1,len(induced)),
         'nonentity_false_positives':sorted(induced-true_set),
         'missed_entities':sorted(true_set-induced),
         'candidate_frames':model.frames_count,'recurrent_motifs':len(model.motifs),
         'provisional_unique_motifs':len(model.provisional),
         'prominent_motifs':[{'words':' '.join(m),'support':model.motif_support[m]} for m in sorted(model.motifs,key=lambda x:(-model.motif_support[x],-len(x),x))[:18]],
         'slot_examples':{e:model.slot_examples.get(e,[])[:3] for e in sorted(true_set)[:3]},
         'sample_observations':w['sentences'][:15],
         'prediction_rows':evals}
 return intro

def main():
 p=argparse.ArgumentParser();p.add_argument('--worlds',type=int,default=12);a=p.parse_args()
 results=[run_world(i) for i in range(a.worlds)]
 methods=list(results[0]['prediction_rows'])
 summary={'n_worlds':a.worlds,'n_eval':24*a.worlds,
          'entity_recall':statistics.mean(r['true_entity_recall'] for r in results),
          'entity_precision':statistics.mean(r['entity_precision'] for r in results),
          'count_motifs':statistics.mean(r['recurrent_motifs'] for r in results),
          'by_method':{m:{'correct':sum(x['correct'] for w in results for x in w['prediction_rows'][m]),
                          'total':24*a.worlds,
                          'hard_correct':sum(x['correct'] for w in results for x in w['prediction_rows'][m] if x['hard']),
                          'hard_total':8*a.worlds} for m in methods}}
 for x in summary['by_method'].values():
  x['accuracy']=x['correct']/x['total'];x['hard_accuracy']=x['hard_correct']/x['hard_total']
 (HERE/'RESULTS.json').write_text(json.dumps(results,indent=2))
 (HERE/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2))

if __name__=='__main__':main()