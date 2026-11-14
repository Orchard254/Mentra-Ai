"""Frozen E137 pattern miner under prior-committed altered raw sentence styles."""
import json,random,statistics
from pathlib import Path
from e137 import PatternMemory,make_world,raw_tfidf,oracle_predict,prediction
from posthoc_prune import make_pruned_copy,score_pruned
HERE=Path(__file__).resolve().parent
STRESS=[
 'Today observers stated that the {entity} {fact}.',
 'As noted in the log the {entity}, according to witnesses, {fact}.',
 'According to local notes {entity} {fact}.',
 'A report about {entity} stated that it {fact}.',
 'It is documented that the {entity} {fact}.',
 'The {entity} {fact}, as observers confirmed.',
]

def run(i):
 w=make_world(100003+i*13007);rng=random.Random(30005+i)
 sentences=[]
 for e,ff in w['features'].items():
  for f in ff:
   sentences.append(STRESS[rng.randrange(len(STRESS))].format(entity=e,fact=f))
 rng.shuffle(sentences)
 pm=PatternMemory().fit(sentences);pruned,_=make_pruned_copy(pm)
 u=raw_tfidf(sentences,list(w['features']),w['anchors'],1,1)
 out={k:[] for k in ('pattern_mdl','pattern_pruned','raw_unigram','oracle')}
 for e in w['held']:
  scores={'pattern_mdl':pm.score(e,w['anchors']), 'pattern_pruned':score_pruned(pruned,e,w['anchors']),
    'raw_unigram':u(e), 'oracle':oracle_predict(w,e)}
  for k,sc in scores.items():
   guess=prediction(sc);out[k].append({'entity':e,'guess':guess,'truth':w['truth'][e],'correct':guess==w['truth'][e],'hard':e in w['hard']})
 return {'world':i,'entity_recall':len(pm.inferred_entities&set(w['features']))/32,
    'entity_precision':len(pm.inferred_entities&set(w['features']))/max(1,len(pm.inferred_entities)),
    'slot_count':len(pm.inferred_entities),'false_positive_slots':sorted(pm.inferred_entities-set(w['features'])),
    'example_sentences':sentences[:10],'predictions':out}

def main():
 rows=[run(i) for i in range(200,212)]
 metrics={}
 for method in rows[0]['predictions']:
  es=[x for w in rows for x in w['predictions'][method]]
  metrics[method]={'correct':sum(x['correct'] for x in es),'total':len(es),'accuracy':sum(x['correct'] for x in es)/len(es)}
 summary={'worlds':len(rows),'mean_slot_recall':statistics.mean(x['entity_recall'] for x in rows),
  'mean_slot_precision':statistics.mean(x['entity_precision'] for x in rows),'metrics':metrics}
 (HERE/'STYLE_STRESS_RESULTS.json').write_text(json.dumps(rows,indent=2))
 (HERE/'STYLE_STRESS_SUMMARY.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()