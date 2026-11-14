"""E136 observation -> self-supervised cross-observation consolidation. Research only.

Sentence-to-(entity, relation, object) canonicalization uses the generator's known slots.
No category target is passed to neural optimizers. This is NOT a language parser.
"""
from __future__ import annotations
import argparse, collections, hashlib, itertools, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
CATEGORIES={
    'animal':['eats grass','drinks water','makes sounds','has hooves','sleeps in a barn','produces milk'],
    'vehicle':['uses fuel','travels on roads','has wheels','carries goods','needs servicing','parks indoors'],
    'plant':['needs soil','grows leaves','absorbs sunlight','has roots','produces flowers','absorbs water'],
    'appliance':['uses electricity','has switches','processes signals','produces heat','needs cleaning','stays indoors'],
}
SHARED=['is found on a farm','is seen outside','is near water','is next to a fence','is painted green','is observed in town','is seen in a photograph','appears in a report']
INCIDENTAL=[f'is noted by observer {x}' for x in 'abcdefghijkl']
TEMPLATES=[
    'The {entity} {feature}.',
    'Today the {entity} {feature}.',
    'An observer reported that the {entity} {feature}.',
    'It was noted that the {entity} {feature}.',
    'According to the diary, the {entity} {feature}.',
    'In the record, the {entity} {feature}.',
]
FEATURES=sorted({f for vals in CATEGORIES.values() for f in vals}|set(SHARED)|set(INCIDENTAL))
FEAT_ID={f:i for i,f in enumerate(FEATURES)}


def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def invented_name(rng, used):
    while True:
        token=''.join(rng.choice('bcdfghjklmnpqrstvwxyz') for _ in range(6))
        if token not in used:
            used.add(token)
            return token


def world(seed):
    rng=random.Random(seed)
    used=set()
    rows=[]; efeatures={}; labels={}; anchors={}; held=[]; hard=[]
    for cat, featlist in CATEGORIES.items():
        names=[invented_name(rng,used) for _ in range(8)]
        anchors[cat]=names[:2]
        for k,e in enumerate(names):
            ishard=k in (6,7)
            core=rng.sample(featlist,2 if ishard else 4)
            common=rng.sample(SHARED,4 if ishard else 2)
            extra=rng.sample(INCIDENTAL,1)
            ff=core+common+extra
            assert len(set(ff))==7
            rng.shuffle(ff)
            efeatures[e]=ff
            labels[e]=cat
            if k>=2: held.append(e)
            if ishard:hard.append(e)
            for f in ff:
                template_id=rng.randrange(len(TEMPLATES))
                rows.append({'sentence':TEMPLATES[template_id].format(entity=e,feature=f),
                             'entity':e,'feature':f,'feature_id':FEAT_ID[f],
                             'surface_template_id':template_id})
    return {'seed':seed,'facts':rows,'features_by_entity':efeatures,
            'true_hidden_categories':labels,'anchors':anchors,'held':held,'hard':hard,
            'observations_count':len(rows)}


class IdentityNet(nn.Module):
    def __init__(self,n_features,dim=24):
        super().__init__()
        self.embedding=nn.Embedding(n_features,dim)
        self.head=nn.Linear(dim,n_features)
    def forward(self,ids): return self.head(self.embedding(ids))


def train_identity(model,observed_ids,seed,steps=120,batch=96,lr=.01):
    g=torch.Generator().manual_seed(seed)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    idtensor=torch.tensor(observed_ids,dtype=torch.long)
    for _ in range(steps):
        ix=torch.randint(len(observed_ids),(batch,),generator=g)
        y=idtensor[ix]
        loss=F.cross_entropy(model(y),y)
        opt.zero_grad();loss.backward();opt.step()
    return model


def coobserved_pairs(w):
    positive=[]; joined=set()
    for vals in w['features_by_entity'].values():
        ids=sorted(FEAT_ID[f] for f in vals)
        for a,b in itertools.combinations(ids,2):
            positive.append((a,b));joined.add((a,b))
    # Negative candidates are pairs that NEVER co-occurred on any entity.
    appeared=sorted({FEAT_ID[f] for fs in w['features_by_entity'].values() for f in fs})
    negative=[(a,b) for a,b in itertools.combinations(appeared,2) if (a,b) not in joined]
    assert positive and negative
    return positive,negative


def train_pairs(model,positive,negative,seed,steps=180,batch=128,lr=.006,shuffle=False):
    g=torch.Generator().manual_seed(seed)
    rng=np.random.default_rng(seed+109)
    opt=torch.optim.Adam(model.embedding.parameters(),lr=lr)
    pp=torch.tensor(positive,dtype=torch.long);nnn=torch.tensor(negative,dtype=torch.long)
    # Construct mismatched 'positives' by breaking entity-level pairings, preserving
    # the marginal distributions of feature identities in the positive-pair table.
    # Does NOT create a genuine co-occurrence learning signal.
    if shuffle:
        second=pp[:,1].clone()
        ii=torch.randperm(len(second),generator=g)
        pp=torch.stack([pp[:,0],second[ii]],-1)
    half=batch//2
    for _ in range(steps):
        pidx=torch.randint(len(pp),(half,),generator=g)
        nidx=torch.randint(len(nnn),(batch-half,),generator=g)
        pair=torch.cat([pp[pidx],nnn[nidx]],0)
        labels=torch.cat([torch.ones(half),torch.zeros(batch-half)])
        a=F.normalize(model.embedding(pair[:,0]),dim=-1)
        b=F.normalize(model.embedding(pair[:,1]),dim=-1)
        score=(a*b).sum(-1)*8.0
        loss=F.binary_cross_entropy_with_logits(score,labels)
        opt.zero_grad();loss.backward();opt.step()
    return model


def mean_feature_vector(emb,features):
    t=torch.tensor([FEAT_ID[f] for f in features],dtype=torch.long)
    return F.normalize(emb[t].mean(dim=0),dim=0)


def predict(w,emb):
    with torch.no_grad():
        vectors={e:mean_feature_vector(emb,fs) for e,fs in w['features_by_entity'].items()}
        prototypes={cat:F.normalize(torch.stack([vectors[e] for e in anc]).mean(0),dim=0)
                    for cat,anc in w['anchors'].items()}
        outcome={}
        for e in w['held']:
            scores={cat:float(torch.dot(vectors[e],v).item()) for cat,v in prototypes.items()}
            rank=sorted(scores,key=lambda c:(-scores[c],c))
            outcome[e]={'predicted':rank[0],'true_category':w['true_hidden_categories'][e],
                        'ranked_categories':rank,'category_scores':scores,
                        'correct':rank[0]==w['true_hidden_categories'][e],
                        'hard':e in w['hard']}
        return outcome


def overlap_predict(w,weighted=False):
    freq=collections.Counter(f for fs in w['features_by_entity'].values() for f in fs)
    n=len(w['features_by_entity'])
    weights={f:(math.log((n+1)/(x+1))+1 if weighted else 1.0) for f,x in freq.items()}
    vectors={e:set(fs) for e,fs in w['features_by_entity'].items()}
    scores={}
    for e in w['held']:
        row={}
        for cat,names in w['anchors'].items():
            vals=[]
            for other in names:
                both=vectors[e]&vectors[other];union=vectors[e]|vectors[other]
                vals.append(sum(weights[f] for f in both)/max(1e-9,sum(weights[f] for f in union)))
            row[cat]=sum(vals)/len(vals)
        ranking=sorted(row,key=lambda c:(-row[c],c))
        scores[e]={'predicted':ranking[0],'true_category':w['true_hidden_categories'][e],
                   'category_scores':row,'ranked_categories':ranking,
                   'correct':ranking[0]==w['true_hidden_categories'][e],
                   'hard':e in w['hard']}
    return scores


def identity_accuracy(model,seen_features):
    with torch.no_grad():
        ids=torch.tensor(sorted(set(seen_features)),dtype=torch.long)
        return float((model(ids).argmax(-1)==ids).float().mean().item())


def run_one(world_number,seed,save_weights=False):
    w=world(100003+world_number*13007)
    seen_ids=[fact['feature_id'] for fact in w['facts']]
    torch.manual_seed(seed*9757+world_number*71)
    base=IdentityNet(len(FEATURES))
    train_identity(base,seen_ids,seed*401+world_number*13)
    initial_acc=identity_accuracy(base,seen_ids)
    base_emb=base.embedding.weight.detach().clone()
    outputs={'observation_only':predict(w,base_emb),
             'jaccard_retrieval':overlap_predict(w),
             'weighted_overlap':overlap_predict(w,weighted=True)}
    metrics={'observation_only_identity':initial_acc}
    extra=IdentityNet(len(FEATURES));extra.load_state_dict(base.state_dict())
    train_identity(extra,seen_ids,seed*401+world_number*13+999,steps=180,batch=128,lr=.006)
    outputs['extra_observation_training']=predict(w,extra.embedding.weight.detach())
    metrics['extra_observation_identity']=identity_accuracy(extra,seen_ids)
    pos,neg=coobserved_pairs(w)
    child={}
    for arm,shuf in [('cross_observation_consolidation',False),('shuffled_pair_control',True)]:
        net=IdentityNet(len(FEATURES));net.load_state_dict(base.state_dict())
        train_pairs(net,pos,neg,seed*401+world_number*13+333,shuffle=shuf)
        outputs[arm]=predict(w,net.embedding.weight.detach())
        metrics[arm+'_identity']=identity_accuracy(net,seen_ids)
        if save_weights:
            path=HERE/f'world{world_number:02d}_seed{seed}_{arm}.pt'
            torch.save({'state':net.state_dict(),'world':world_number,'seed':seed,'arm':arm},path)
            child[arm]={'path':path.name,'sha256':sha256(path)}
    if save_weights:
        path=HERE/f'world{world_number:02d}_seed{seed}_observation_only.pt'
        torch.save({'state':base.state_dict(),'world':world_number,'seed':seed,'arm':'observation_only'},path)
        child['observation_only']={'path':path.name,'sha256':sha256(path)}
    return {'world':world_number,'seed':seed,'world_data':w,'predictions':outputs,'identity':metrics,
            'child_checkpoints':child,'positive_pair_examples':len(pos),'negative_pair_examples':len(neg)}


def summarize(runs):
    arms=['observation_only','extra_observation_training','cross_observation_consolidation',
          'shuffled_pair_control','jaccard_retrieval','weighted_overlap']
    summary={}
    for arm in arms:
        allrows=[v for run in runs for v in run['predictions'][arm].values()]
        standard=[x for x in allrows if not x['hard']]
        hard=[x for x in allrows if x['hard']]
        byseed={str(seed):sum(x['correct'] for run in runs if run['seed']==seed
                            for x in run['predictions'][arm].values()) /
                sum(1 for run in runs if run['seed']==seed for _ in run['predictions'][arm])
                for seed in sorted({r['seed'] for r in runs})}
        summary[arm]={'correct':sum(x['correct'] for x in allrows),'total':len(allrows),
                      'accuracy':sum(x['correct'] for x in allrows)/len(allrows),
                      'standard_accuracy':sum(x['correct'] for x in standard)/len(standard),
                      'hard_accuracy':sum(x['correct'] for x in hard)/len(hard),
                      'by_seed_accuracy':byseed}
    summary['identity_retention']={k:sum(run['identity'][k] for run in runs)/len(runs) for k in runs[0]['identity']}
    b=summary['cross_observation_consolidation']['accuracy']
    obs=summary['observation_only']['accuracy']; extra=summary['extra_observation_training']['accuracy']
    shuffled=summary['shuffled_pair_control']['accuracy']; jac=summary['jaccard_retrieval']['accuracy']
    retention_diff=summary['identity_retention']['observation_only_identity']-summary['identity_retention']['cross_observation_consolidation_identity']
    two_seeds=sum(summary['cross_observation_consolidation']['by_seed_accuracy'][s]>
                  summary['extra_observation_training']['by_seed_accuracy'][s]
                  for s in summary['cross_observation_consolidation']['by_seed_accuracy'])>=2
    gates={'improves_over_observation_5pp':b-obs>=.05,'improves_over_extra_exposure_5pp':b-extra>=.05,
           'improves_over_shuffled_5pp':b-shuffled>=.05,'identity_retention_under_5pp_loss':retention_diff<.05,
           'within_5pp_of_jaccard':b-jac>=-.05,'two_seeds_improve_over_extra':two_seeds}
    summary['gates']={**gates,'qualified':all(gates.values())}
    summary['diffs']={'over_observation':b-obs,'over_extra':b-extra,'over_shuffled':b-shuffled,
                      'behind_jaccard':b-jac,'identity_drop':retention_diff}
    summary['protocol_sha256']=sha256(HERE/'PROTOCOL.md')
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worlds',type=int,default=12)
    parser.add_argument('--seeds',type=int,nargs='+',default=[31,37,43])
    parser.add_argument('--output',type=str,default=str(HERE))
    args=parser.parse_args()
    torch.set_num_threads(1)
    start=time.monotonic()
    runs=[]
    for j in range(args.worlds):
        for seed in args.seeds:
            # Save three representative world's actual model checkpoints per seed.
            r=run_one(j,seed,save_weights=(j==0))
            runs.append(r)
            print('finished world',j,'seed',seed,'obs',round(sum(q['correct'] for q in r['predictions']['observation_only'].values())/24,2),
                  'consol',round(sum(q['correct'] for q in r['predictions']['cross_observation_consolidation'].values())/24,2),flush=True)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    summary=summarize(runs)
    summary['runtime_sec']=time.monotonic()-start
    summary['world_count']=args.worlds
    summary['seeds']=args.seeds
    summary['observations_per_world']=runs[0]['world_data']['observations_count']
    summary['reported_as_research_only']=True
    (out/'RESULTS.json').write_text(json.dumps(runs,indent=2,sort_keys=True))
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2,sort_keys=True))
    print('SUMMARY:',json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()