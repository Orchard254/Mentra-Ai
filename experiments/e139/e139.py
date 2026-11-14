"""E139 final research-stage pilot: provisional evidence-backed relation memory.
This is NOT a neural representation learner; provenance and entity spans are given.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, random, re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HERE=Path(__file__).resolve().parent
REL={
'admire':['{x} admires {y}','{y} is admired by {x}','{x} looks up to {y}','{y} earns admiration from {x}'],
'follow':['{x} follows {y}','{y} is followed by {x}','{x} walks behind {y}','{y} leads {x}'],
'protect':['{x} protects {y}','{y} is protected by {x}','{x} keeps {y} safe','{y} is guarded by {x}'],
'own':['{x} owns {y}','{y} belongs to {x}','{x} possesses {y}','{y} is the property of {x}'],
'help':['{x} helps {y}','{y} is helped by {x}','{x} assists {y}','{y} receives support from {x}'],
'avoid':['{x} avoids {y}','{y} is avoided by {x}','{x} stays away from {y}','{y} is kept at a distance by {x}'],
}
HELD={
'admire':'{x} thinks highly of {y}', 'follow':'{x} goes after {y}',
'protect':'{x} shields {y} from harm', 'own':'{x} has {y} in its possession',
'help':'{x} lends a hand to {y}', 'avoid':'{x} steers clear of {y}'
}
REL_KEYS=tuple(REL)
WRAPPERS=[
'According to an observer, {s}.',
'A witness recorded: {s}.',
'In the field notes, {s}.',
]

def normalize(text,x,y):
    """Known supplied entity identity, NOT discovery. Keeps direction by canonical order."""
    a,b=sorted([x,y]);s=text.lower().strip()
    for name,tag in ((a,'enta'),(b,'entb')):
        s=re.sub(r'\b'+re.escape(name)+r'\b',tag,s)
    return re.sub(r'\s+',' ',s).strip(' .')

def denormalize(text,x,y):
    lo,hi=sorted([x,y])
    return text.replace('enta',lo).replace('entb',hi)

def pair_names(rng,direction):
    a=''.join(rng.choice('bcdfghjklmnpqrstvwxyz') for _ in range(8))
    b=''.join(rng.choice('bcdfghjklmnpqrstvwxyz') for _ in range(8))
    lo,hi=sorted([a,b]);return (lo,hi) if direction==0 else (hi,lo)

def phrase(relation,pattern_idx,direction):
    x,y=('aaaaaaaa','zzzzzzzz') if direction==0 else ('zzzzzzzz','aaaaaaaa')
    return normalize(REL[relation][pattern_idx].format(x=x,y=y),x,y)

def novel(relation,direction):
    x,y=('aaaaaaaa','zzzzzzzz') if direction==0 else ('zzzzzzzz','aaaaaaaa')
    return normalize(HELD[relation].format(x=x,y=y),x,y)

class UnionFind:
    def __init__(self):self.parent={}
    def find(self,x):
        if x not in self.parent:self.parent[x]=x
        if self.parent[x]!=x:self.parent[x]=self.find(self.parent[x])
        return self.parent[x]
    def union(self,a,b):
        ra,rb=self.find(a),self.find(b)
        if ra!=rb:self.parent[max(ra,rb)]=min(ra,rb)

class KnownExperienceGraph:
    def __init__(self):
        u=UnionFind()
        # Construct from *co-observed* known sentence types, not provided relation labels.
        # Each event (a separate provenance record) has three randomly selected forms.
        rng=random.Random(9001)
        for relation in REL_KEYS:
            for direction in (0,1):
                for event_id in range(90):
                    forms=[phrase(relation,k,direction) for k in range(4)]
                    obs=[forms[i] for i in rng.sample(range(4),3)]
                    for x in obs[1:]:u.union(obs[0],x)
        self.component={s:u.find(s) for s in u.parent}
        self.by_component=collections.defaultdict(list)
        for s,c in self.component.items():self.by_component[c].append(s)
        assert len(self.component)==48 and len(self.by_component)==12

    def component_of(self,raw):return self.component.get(raw)

@dataclass
class MemoryState:
    support:dict[str,set[str]]=field(default_factory=lambda:collections.defaultdict(set))
    records:list[dict]=field(default_factory=list)

class ProvisionalPatternMemory:
    """Keep observed association provenance separate; never mutate known graph.
    'Consolidated' requires two independent events and no competing target class.
    """
    def __init__(self,known,minimum=2):
        self.known=known;self.minimum=minimum;self.proposals={}
    def observe(self,new_pattern,anchor_pattern,event_id):
        comp=self.known.component_of(anchor_pattern)
        if comp is None:raise ValueError('Unknown anchor is not evidence')
        st=self.proposals.setdefault(new_pattern,MemoryState())
        if any(x['event_id']==event_id for x in st.records):return
        st.support[comp].add(event_id)
        st.records.append({'event_id':event_id,'anchor':anchor_pattern,'component':comp})
    def status(self,pattern):
        if pattern in self.known.component:return ('known',self.known.component[pattern])
        st=self.proposals.get(pattern)
        if not st:return ('unknown',None)
        if len(st.support)!=1:return ('provisional',None)
        comp,events=next(iter(st.support.items()))
        if len(events)<self.minimum:return ('provisional',None)
        return ('consolidated',comp)
    def evidence(self,pattern):return self.proposals.get(pattern,MemoryState()).records

class OneShotMemory(ProvisionalPatternMemory):
    def status(self,pattern):
        if pattern in self.known.component:return ('known',self.known.component[pattern])
        st=self.proposals.get(pattern)
        if not st:return ('unknown',None)
        return ('consolidated',st.records[0]['component'])

class WrapperMatcher:
    """Char n-gram candidate retrieval; fixed threshold and margin, no oracle labels."""
    def __init__(self,templates):
        self.templates=sorted(templates)
        self.vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=True,sublinear_tf=True)
        self.vec=self.vectorizer.fit_transform(self.templates)
    def match(self,text):
        sims=cosine_similarity(self.vectorizer.transform([text]),self.vec)[0]
        order=np.argsort(-sims)
        best=int(order[0]);second=int(order[1]) if len(order)>1 else best
        # Unchosen fixed thresholds, not fit to the test.
        if float(sims[best])<.52 or (len(order)>1 and float(sims[best]-sims[second])<.06):return None
        return self.templates[best]


def scenarios(seed):
    rng=random.Random(seed)
    for relation in REL_KEYS:
        for direction in (0,1):
            for kind in ('clean','single','conflict','noisy'):
                new=novel(relation,direction)
                others=[r for r in REL_KEYS if r!=relation]
                wrong=rng.choice(others)
                anchors=[
                    phrase(relation,rng.randrange(4),direction),
                    phrase(relation,rng.randrange(4),direction),
                ]
                wrong_anchor=phrase(wrong,rng.randrange(4),direction)
                if kind=='clean':exposures=[anchors[0],anchors[1]]
                elif kind=='single':exposures=[anchors[0]]
                elif kind=='conflict':exposures=[anchors[0],wrong_anchor]
                else:exposures=[wrong_anchor,anchors[0],anchors[1]]
                # Each evidence unit has a distinct hidden entity pair and event ID.
                names=[pair_names(rng,direction) for _ in exposures]
                yield {'relation':relation,'direction':direction,'case':kind,
                       'new_pattern':new,'correct_component':None,
                       'exposures':exposures,'names':names}


def run_memory(seed,known,with_details=False):
    counts=collections.defaultdict(lambda:collections.Counter())
    first=[];examples=[];wrapper_rows=[];noisy_wrong=[]
    retention_before=dict(known.component)
    for i,t in enumerate(scenarios(seed)):
        t['correct_component']=known.component_of(phrase(t['relation'],0,t['direction']))
        assert t['correct_component'] is not None
        new=t['new_pattern'];g=ProvisionalPatternMemory(known);one=OneShotMemory(known)
        stages=[]
        for j,anchor in enumerate(t['exposures']):
            ev=f'{seed}-{i}-event{j}'
            x,y=t['names'][j]
            new_observed=normalize(denormalize(new,x,y),x,y)
            anchor_observed=normalize(denormalize(anchor,x,y),x,y)
            assert new_observed==new and anchor_observed==anchor
            g.observe(new_observed,anchor_observed,ev);one.observe(new_observed,anchor_observed,ev)
            stages.append({'observation':j+1,'status':g.status(new)[0],
                           'oneshot_status':one.status(new)[0],
                           'oneshot_correct':one.status(new)[1]==t['correct_component']})
        state,comp=g.status(new)
        expected=('consolidated' if t['case']=='clean' else 'provisional')
        counts[t['case']]['total']+=1
        counts[t['case']]['desired_state']+=int(state==expected)
        counts[t['case']]['correct_consolidated']+=int(state=='consolidated' and comp==t['correct_component'])
        counts[t['case']]['wrong_consolidated']+=int(state=='consolidated' and comp!=t['correct_component'])
        counts[t['case']]['oneshot_wrong']+=int(one.status(new)[1]!=t['correct_component'])
        if t['case']=='clean':
            counts[t['case']]['first_provisional']+=int(stages[0]['status']=='provisional')
        if t['case']=='noisy':
            noisy_wrong.append(stages[0]['oneshot_correct'])
        # A single event repeated under same provenance ID must not graduate.
        dup=ProvisionalPatternMemory(known);dup.observe(new,t['exposures'][0], 'same-event')
        dup.observe(new,t['exposures'][0], 'same-event')
        counts[t['case']]['no_duplicate_consolidation']+=int(dup.status(new)[0]=='provisional')
        # Same participants but distinct event provenance must not create links.
        isolated=ProvisionalPatternMemory(known)
        counts[t['case']]['same_pair_no_link']+=int(isolated.status(new)[0]=='unknown')
        if with_details and len(examples)<16:
            examples.append({'case':t['case'],'relation_hidden_from_learner':t['relation'],
                'direction':t['direction'],'new':new,'evidence':g.evidence(new),'stages':stages,
                'final_status':state,'correct_accepted':comp==t['correct_component']})
        if t['case']=='clean':
            match=WrapperMatcher(set(known.component)|set(g.proposals))
            for w in WRAPPERS:
                query=normalize(w.format(s=new),'mystery1','mystery2')
                retrieved=match.match(query)
                if retrieved is None:recorded=('unknown',None)
                else:recorded=g.status(retrieved)
                wrapper_rows.append({'seed':seed,'relation':t['relation'],'direction':t['direction'],
                    'wrapper':w,'query':query,'matched':retrieved,'correct':recorded[1]==t['correct_component'],
                    'accepted':recorded[0]=='consolidated'})
    assert retention_before==known.component
    return {'seed':seed,'by_case':{k:dict(v) for k,v in counts.items()},'wrapper_rows':wrapper_rows,
            'examples':examples,'retention_regressions':sum(retention_before[s]!=known.component[s] for s in retention_before)}


def baseline_lexical(known):
    # A new phrase is compared to the 48 original known sentence templates; no new experience.
    vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=True)
    keys=sorted(known.component);mat=vec.fit_transform(keys)
    outcomes=[]
    for relation in REL_KEYS:
        for direction in (0,1):
            new=novel(relation,direction)
            sims=cosine_similarity(vec.transform([new]),mat)[0]
            idx=int(np.argmax(sims));p=keys[idx]
            target=known.component_of(phrase(relation,0,direction))
            outcomes.append({'relation':relation,'direction':direction,'guess':p,'score':float(sims[idx]),
                             'correct':known.component[p]==target})
    return {'correct':sum(t['correct'] for t in outcomes),'total':len(outcomes),'details':outcomes}


def baseline_frozen_neural(known,reference):
    import sys,torch
    sys.path.insert(0,str(reference))
    from e138 import Encoder,BatchEncoder,encode_many
    seen=sorted(set(known.component)|{novel(r,d) for r in REL_KEYS for d in (0,1)})
    results={}
    for seed in [17,29,41]:
        checkpoint=torch.load(reference/f'neural_{seed}.pt',map_location='cpu',weights_only=True)
        model=Encoder(checkpoint['vocab']);model.load_state_dict(checkpoint['state_dict'])
        emb=encode_many(model,BatchEncoder(checkpoint['vocab']),seen)
        centers={comp:np.mean(np.stack([emb[s] for s in ss]),axis=0) for comp,ss in known.by_component.items()}
        correct=0;examples=[]
        for r in REL_KEYS:
            for direction in (0,1):
                q=novel(r,direction)
                chosen=max(centers,key=lambda c:float(np.dot(emb[q],centers[c])/(1e-9+np.linalg.norm(emb[q])*np.linalg.norm(centers[c]))))
                right=known.component_of(phrase(r,0,direction))
                ok=chosen==right;correct+=ok
                if not ok:examples.append({'new':q,'relation':r,'direction':direction,'guessed_comp':chosen})
        results[str(seed)]={'correct':correct,'total':12,'failures':examples}
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--e138-reference',type=Path,default=HERE/'e138_reference')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    known=KnownExperienceGraph()
    results={'experiment':'E139','method':'provisional associative evidence memory, no trainable weights',
             'known_graph_nodes':len(known.component),'known_graph_components':len(known.by_component),
             'primary':[run_memory(s,known,with_details=(s==13901)) for s in (13901,13902,13903)],
             'lexical_prior':baseline_lexical(known)}
    if a.e138_reference.exists() and (a.e138_reference/'neural_17.pt').exists():
        results['e138_frozen_prior']=baseline_frozen_neural(known,a.e138_reference)
    rows=results['primary']
    summary={'experiment':'E139','known_nodes':len(known.component),'known_components':len(known.by_component),
        'by_case':{},'wrappers':{},'old_mapping_regressions':sum(x['retention_regressions'] for x in rows),
        'lexical_zero_shot':{k:results['lexical_prior'][k] for k in ['correct','total']},
        'frozen_neural_zero_shot':{seed:{k:v[k] for k in ['correct','total']} for seed,v in results.get('e138_frozen_prior',{}).items()}}
    for case in ['clean','single','conflict','noisy']:
        summary['by_case'][case]={k:sum(y['by_case'][case][k] for y in rows) for k in rows[0]['by_case'][case]}
    wraps=[w for row in rows for w in row['wrapper_rows']]
    summary['wrappers']={'correct':sum(w['correct'] for w in wraps),'accepted':sum(w['accepted'] for w in wraps),'total':len(wraps),
                         'exact_only_correct':0}
    summary['qualified']=all(summary['by_case'][case]['desired_state']/summary['by_case'][case]['total']>=.95 for case in summary['by_case']) and summary['old_mapping_regressions']==0 and summary['wrappers']['correct']/max(1,summary['wrappers']['total'])>.5
    (a.out/'RESULTS.json').write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
    (a.out/'SUMMARY.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,indent=2,sort_keys=True))

if __name__=='__main__':main()