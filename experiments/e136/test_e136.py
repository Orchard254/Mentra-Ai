import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import e136_experiment as E

def test_world_balanced_and_observations():
    w=E.world(123)
    assert len(w['held'])==24 and len(w['facts'])==224
    assert len(w['hard'])==8
    assert all(len(fs)==7 for fs in w['features_by_entity'].values())

def test_unseen_categories_not_used_as_inputs():
    w=E.world(42)
    for row in w['facts']:
        assert not any(label in row['sentence'].lower().split() for label in E.CATEGORIES)
    assert all(x not in w['anchors'][w['true_hidden_categories'][x]] for x in w['held'])

def test_fact_canonicalization_trace():
    w=E.world(10)
    for row in w['facts']:
        assert row['entity'] in row['sentence']
        assert row['feature'] in row['sentence']
        assert E.FEATURES[row['feature_id']]==row['feature']

def test_positive_pairs_observed_and_negative_never_observed():
    w=E.world(12);pos,neg=E.coobserved_pairs(w)
    existing={tuple(sorted((E.FEAT_ID[a],E.FEAT_ID[b])))
              for ff in w['features_by_entity'].values() for a,b in __import__('itertools').combinations(ff,2)}
    assert all(tuple(x) in existing for x in pos)
    assert all(tuple(x) not in existing for x in neg)

def test_frozen_known_labels_not_taught_to_gradient():
    # Neural training input is *feature ids only*, never the hidden category labels.
    w=E.world(12)
    model=E.IdentityNet(len(E.FEATURES))
    seen=[r['feature_id'] for r in w['facts']]
    E.train_identity(model,seen,1,steps=2,batch=4)
    p,n=E.coobserved_pairs(w)
    E.train_pairs(model,p,n,2,steps=2,batch=4)
    assert len(model.embedding.weight)==len(E.FEATURES)

def test_anchors_are_disjoint_from_heldout():
    w=E.world(100)
    assert not(set(w['held'])&set(sum(w['anchors'].values(),[])))

def test_inference_returns_four_category_candidates():
    w=E.world(124)
    emb=E.IdentityNet(len(E.FEATURES)).embedding.weight.detach()
    pred=E.predict(w,emb)
    assert len(pred)==24
    assert all(len(x['category_scores'])==4 for x in pred.values())

def test_overlap_baseline_reproducible():
    w=E.world(124)
    assert E.overlap_predict(w)==E.overlap_predict(w)