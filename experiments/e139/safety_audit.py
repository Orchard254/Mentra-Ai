"""E139 post-primary adversarial controls, frozen in SAFETY_AUDIT_PLAN.md."""
import json
import random
from pathlib import Path
from e139 import (KnownExperienceGraph,ProvisionalPatternMemory,WrapperMatcher,
                  REL_KEYS,novel,phrase,normalize)

HERE=Path(__file__).resolve().parent
CONTRAST={
'admire':'{x} thinks poorly of {y}',
'follow':'{x} goes ahead of {y}',
'protect':'{x} exposes {y} to harm',
'own':'{x} has {y} on loan',
'help':'{x} refuses to help {y}',
'avoid':'{x} approaches {y}'
}

def reverse(s):return s.replace('enta','_tmp_').replace('entb','enta').replace('_tmp_','entb')
def bad_phrase(rel,d):
    x,y=('aaaaaaaa','zzzzzzzz') if d==0 else ('zzzzzzzz','aaaaaaaa')
    return normalize(CONTRAST[rel].format(x=x,y=y),x,y)

def run():
    known=KnownExperienceGraph()
    rows=[];counts={k:{'false_accepted':0,'total':0,'examples':[]} for k in ['negation','reverse','quotation','contrast']}
    wrong_source=0;total_wrong_source=0
    for seed in (13901,13902,13903):
        rng=random.Random(seed)
        for rel in REL_KEYS:
            for d in (0,1):
                n=novel(rel,d);mem=ProvisionalPatternMemory(known)
                mem.observe(n,phrase(rel,rng.randrange(4),d),f'{seed}-1')
                mem.observe(n,phrase(rel,rng.randrange(4),d),f'{seed}-2')
                assert mem.status(n)[0]=='consolidated'
                # Match against all known forms plus new pattern, not an artificially unique candidate.
                matcher=WrapperMatcher(set(known.component)|set(mem.proposals))
                probes={
                    'negation':'it is not true that '+n,
                    'reverse':reverse(n),
                    'quotation':'a poster displayed the words '+n,
                    'contrast':'according to an observer, '+bad_phrase(rel,d),
                }
                for kind,q in probes.items():
                    match=matcher.match(q)
                    accepted=match is not None and mem.status(match)[0]=='consolidated'
                    counts[kind]['total']+=1
                    counts[kind]['false_accepted']+=int(accepted)
                    if accepted and len(counts[kind]['examples'])<5:
                        counts[kind]['examples'].append({'relation':rel,'direction':d,'query':q,
                            'matched':match,'known_or_new':mem.status(match)[0]})
                    rows.append({'seed':seed,'relation':rel,'direction':d,'kind':kind,
                        'query':q,'matched':match,'false_accepted':bool(accepted)})
                wrong=ProvisionalPatternMemory(known)
                other=rng.choice([r for r in REL_KEYS if r!=rel])
                anchor=phrase(other,rng.randrange(4),d)
                wrong.observe(n,anchor,f'{seed}-bad1')
                wrong.observe(n,anchor,f'{seed}-bad2')
                st,comp=wrong.status(n)
                wrong_source+=int(st=='consolidated' and comp!=known.component_of(phrase(rel,0,d)))
                total_wrong_source+=1
    result={'design':'E139 post-primary safety audit; no updates to model or pattern matcher',
        'case_counts':counts,'bad_correlated_evidence':{'false_consolidated':wrong_source,'total':total_wrong_source},
        'rows':rows}
    (HERE/'SAFETY_AUDIT.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    summary={'by_case':{k:{t:d[t] for t in ['false_accepted','total']} for k,d in counts.items()},
             'two_bad_sources':result['bad_correlated_evidence']}
    (HERE/'SAFETY_SUMMARY.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,indent=2,sort_keys=True))
    return summary

if __name__=='__main__':run()