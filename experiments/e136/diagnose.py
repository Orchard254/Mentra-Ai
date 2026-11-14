"""Post-primary, no-training diagnostics for E136 (not acceptance metrics)."""
from pathlib import Path
import json, itertools, collections
import numpy as np
import torch
from torch.nn import functional as F
import e136_experiment as e
HERE=Path(__file__).resolve().parent
runs=json.loads((HERE/'RESULTS.json').read_text())
summary=json.loads((HERE/'SUMMARY.json').read_text())

# Pair worlds rather than individual entity predictions: 12 independent world layouts,
# and 3 training seeds on each world. Exploratory confidence intervals, not preregistered.
world_scores=[]
for j in sorted({r['world'] for r in runs}):
    subset=[r for r in runs if r['world']==j]
    row={'world':j}
    for arm in ('observation_only','extra_observation_training','cross_observation_consolidation','shuffled_pair_control','jaccard_retrieval'):
        row[arm]=np.mean([np.mean([v['correct'] for v in x['predictions'][arm].values()]) for x in subset])
    world_scores.append(row)

def bootstrap(a,b):
    diffs=np.array([r[a]-r[b] for r in world_scores]);rng=np.random.default_rng(122022)
    samples=rng.integers(len(diffs),size=(20000,len(diffs)))
    bs=np.mean(diffs[samples],axis=1)
    return {'mean_pp':float(diffs.mean()*100),'world_bootstrap_95pp':[float(x*100) for x in np.quantile(bs,[.025,.975])],
            'worlds_with_positive_delta':int((diffs>0).sum()),'worlds_tested':len(diffs)}
comparisons={f'consolidated_vs_{other}':bootstrap('cross_observation_consolidation',other)
             for other in ('observation_only','extra_observation_training','shuffled_pair_control','jaccard_retrieval')}

# Representative successes and errors, full facts retained so user can inspect the evidence.
cases=[]
for run in runs:
    w=run['world_data']
    for ent in w['held']:
        obs=run['predictions']['observation_only'][ent]
        con=run['predictions']['cross_observation_consolidation'][ent]
        shu=run['predictions']['shuffled_pair_control'][ent]
        jac=run['predictions']['jaccard_retrieval'][ent]
        if (not obs['correct'] and con['correct']) or (con['correct']!=shu['correct']) or not con['correct']:
            cases.append({'world':run['world'],'seed':run['seed'],'entity':ent,'facts':w['features_by_entity'][ent],
                          'true_class':con['true_category'],'hard':con['hard'],
                          'observation_pred':obs['predicted'],'consolidated_pred':con['predicted'],
                          'shuffled_pred':shu['predicted'],'jaccard_pred':jac['predicted'],
                          'consolidated_scores':con['category_scores'],
                          'anchor_examples':{cat:[{'entity':x,'features':w['features_by_entity'][x]} for x in names]
                                             for cat,names in w['anchors'].items()}})
            if len(cases)>=30:break
    if len(cases)>=30:break

# Causal evidence ablation on the three saved world0 checkpoints (no optimizer).
ablations=[]
class_feats={cat:set(fs) for cat,fs in e.CATEGORIES.items()}
for seed in [31,37,43]:
    w=e.world(100003)
    ck=torch.load(HERE/f'world00_seed{seed}_cross_observation_consolidation.pt',weights_only=True,map_location='cpu')
    net=e.IdentityNet(len(e.FEATURES));net.load_state_dict(ck['state'])
    learned=net.embedding.weight.detach()
    original=e.predict(w,learned)
    for ent in w['held']:
        true=w['true_hidden_categories'][ent]
        feats=w['features_by_entity'][ent]
        core=[f for f in feats if f in class_feats[true]]
        shared=[f for f in feats if f in e.SHARED]
        # remove two core vs two shared facts with same deletion budget
        assert len(core)>=2 and len(shared)>=2
        cases_perm={
            'full':feats,
            'remove_two_core':[f for f in feats if f not in core[:2]],
            'remove_two_shared':[f for f in feats if f not in shared[:2]],
            'remove_incidental':[f for f in feats if f not in e.INCIDENTAL],
        }
        preds={}
        for tag,ff in cases_perm.items():
            w2={**w,'features_by_entity':{**w['features_by_entity'],ent:ff}}
            preds[tag]=e.predict(w2,learned)[ent]['predicted']
        ablations.append({'seed':seed,'entity':ent,'true_class':true,'hard':ent in w['hard'],
                          'predictions':preds,'full_correct':preds['full']==true,
                          'remove_two_core_correct':preds['remove_two_core']==true,
                          'remove_two_shared_correct':preds['remove_two_shared']==true,
                          'remove_incidental_correct':preds['remove_incidental']==true})
ablation_summary={tag:{'correct':sum(x[tag+'_correct'] for x in ablations),'total':len(ablations)}
                  for tag in ('full','remove_two_core','remove_two_shared','remove_incidental')}

# Averaged core relation cosine similarities in one world (seed31,37,43).
similarity=[]
for seed in [31,37,43]:
    models={}
    for tag in ('observation_only','cross_observation_consolidation','shuffled_pair_control'):
        state=torch.load(HERE/f'world00_seed{seed}_{tag}.pt',weights_only=True,map_location='cpu')['state']
        model=e.IdentityNet(len(e.FEATURES));model.load_state_dict(state)
        models[tag]=F.normalize(model.embedding.weight.detach(),dim=-1)
    feature_group={e.FEAT_ID[f]:c for c,fs in e.CATEGORIES.items() for f in fs}
    idx=list(feature_group)
    for tag,emb in models.items():
        within=[];across=[]
        for a,b in itertools.combinations(idx,2):
            sim=float((emb[a]*emb[b]).sum().item())
            (within if feature_group[a]==feature_group[b] else across).append(sim)
        similarity.append({'seed':seed,'method':tag,'within_class_mean_cosine':sum(within)/len(within),
                           'between_class_mean_cosine':sum(across)/len(across),
                           'separation':sum(within)/len(within)-sum(across)/len(across)})

diagnostic={'bootstrap_by_world':comparisons,'representative_cases':cases,
            'feature_deletion_on_saved_world0':ablation_summary,
            'feature_deletion_full_rows':ablations,
            'core_feature_embedding_similarity':similarity,
            'note':'Post-primary, no retraining. Category/feature canonicalization and anchor identity were engineered. '
                   'Causal deletion here is for an engineered feature vector, not raw sentence parsing.'}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(diagnostic,indent=2,sort_keys=True))
print('Paired world differences:',json.dumps(comparisons,indent=2))
print('Evidence ablation:',ablation_summary)
print('Feature similarity:',similarity)
print('Example changed predictions:',[(x['entity'],x['true_class'],x['observation_pred'],x['consolidated_pred']) for x in cases[:8]])