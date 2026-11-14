"""Single preregistered post-E137 diagnostic: nested-motif deduplication + zeroed ubiquitous IDF.
EXPLORATORY only. No access to synthetic class labels during mining or scoring.
"""
from __future__ import annotations
import json, math, statistics
from pathlib import Path
from e137 import PatternMemory,make_world,run_world,prediction
HERE=Path(__file__).resolve().parent

def contained(smaller,bigger):
 n=len(smaller)
 return any(tuple(bigger[i:i+n])==tuple(smaller) for i in range(len(bigger)-n+1))

def make_pruned_copy(mem):
 support={m:frozenset(e for e,feat in mem.entity_motifs.items() if m in feat) for m in mem.motifs}
 remove=set()
 for m in mem.motifs:
  for other in mem.motifs:
   if m!=other and len(other)>len(m) and support[m]==support[other] and contained(m,other):
    remove.add(m);break
 keep=set(mem.motifs)-remove
 new=PatternMemory();new.__dict__.update(mem.__dict__)
 new.motifs=keep
 new.motif_support={m:mem.motif_support[m] for m in keep}
 new.entity_motifs={e:fs&keep for e,fs in mem.entity_motifs.items()}
 return new,len(remove)

def score_pruned(mem,e,anchors):
 n=len(mem.inferred_entities)
 w={m:max(0.0,math.log((n+1)/(mem.motif_support[m]+1))) for m in mem.motifs}
 fs=mem.entity_motifs.get(e,set());scores={}
 for cat,aa in anchors.items():
  vv=[]
  for a in aa:
   ff=mem.entity_motifs.get(a,set())
   vv.append(sum(w[m] for m in fs&ff)/max(1e-12,sum(w[m] for m in fs|ff)))
  scores[cat]=sum(vv)/len(vv)
 return scores

def run(ids):
 rows=[]
 for i in ids:
  baseline=run_world(i)
  w=make_world(100003+i*13007)
  mm=PatternMemory().fit(w['sentences'])
  nm,pruned=make_pruned_copy(mm)
  rows_for_world=[]
  for e in w['held']:
   scores=score_pruned(nm,e,w['anchors'])
   guess=prediction(scores)
   rows_for_world.append({'entity':e,'truth':w['truth'][e],'guess':guess,'correct':guess==w['truth'][e],
    'hard':e in w['hard'],'scores':scores})
  data={'world':i,'pattern_mdl':baseline['prediction_rows']['pattern_mdl'],
   'raw_unigram':baseline['prediction_rows']['raw_unigram'],
   'raw_2_3gram':baseline['prediction_rows']['raw_2_3gram'],
   'shuffled_motifs':baseline['prediction_rows']['shuffled_motifs'],
   'oracle_feature_jaccard':baseline['prediction_rows']['oracle_feature_jaccard'],
   'after_pruning':rows_for_world,'motifs_before':len(mm.motifs),'motifs_after':len(nm.motifs),
   'removed_motifs':pruned,'inferred_entities':len(mm.inferred_entities)}
  rows.append(data)
 metrics={}
 for method in ['pattern_mdl','after_pruning','raw_unigram','raw_2_3gram','shuffled_motifs','oracle_feature_jaccard']:
  vals=[x for row in rows for x in row[method]]
  hard=[x for x in vals if x['hard']]
  metrics[method]={'correct':sum(x['correct'] for x in vals),'total':len(vals),
   'accuracy':sum(x['correct'] for x in vals)/len(vals),
   'hard_correct':sum(x['correct'] for x in hard),'hard_total':len(hard)}
 return {'worlds':list(ids),'metrics':metrics,'removed_mean':statistics.mean(r['removed_motifs'] for r in rows),'results':rows}

if __name__=='__main__':
 old=run(range(12));new=run(range(100,112))
 output={'old':old,'fresh':new}
 (HERE/'POSTHOC_RESULTS.json').write_text(json.dumps(output,indent=2))
 (HERE/'POSTHOC_SUMMARY.json').write_text(json.dumps({part:{'worlds':len(res['worlds']),'removed_mean':res['removed_mean'],'metrics':res['metrics']} for part,res in output.items()},indent=2))
 print((HERE/'POSTHOC_SUMMARY.json').read_text())