from __future__ import annotations
import json,hashlib,sys
from pathlib import Path
import pytest
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from e118_data import sanity,make_rows,MASKS
from e118_contextual_cloze import (ANSWER_WORDS,INDEX,SEEDS,ContextReranker,load_full_lineage,
    dataset_hash,make_features,fit_vectorizer,pattern_prior,fingerprint,old_snapshot,
    assert_equal_snapshots,signature,train_one)
from e118_predict import answer


def test_data_splits_are_distinct_and_ambiguous():
    assert sanity()=={'train':150,'dev':50,'paraphrase':50,'novel':50}
    for pattern,words in MASKS.items():assert len(words)>1
    seen=set()
    for split in ('train','dev','paraphrase','novel'):
        for r in make_rows(split):
            sig=(r['pattern'],r['context'].lower())
            assert sig not in seen;seen.add(sig)
            assert r['answer'] in MASKS[r['pattern']]
            assert r['answer'] not in r['context'].lower().split()


def test_all_existing_model_weights_are_frozen_and_identical():
    for seed in SEEDS:
        parent,mods,bank,known=load_full_lineage(seed)
        before=signature(mods);snap=old_snapshot(parent,known)
        vec=fit_vectorizer(make_rows('train'))
        _=pattern_prior(mods['source'],mods['memory'],bank,list(MASKS))
        after=signature(mods)
        assert before==after
        assert_equal_snapshots(snap,old_snapshot(parent,known))
        assert sum(p.numel() for m in mods.values() for p in m.parameters())==153952
        assert all(not p.requires_grad for m in mods.values() for p in m.parameters())


def test_real_optimizer_changes_only_new_head():
    torch.set_num_threads(1)
    seed=1301
    parents,mods,bank,known=load_full_lineage(seed)
    before=signature(mods)
    rows={x:make_rows(x) for x in ('train','dev','paraphrase','novel')}
    vec=fit_vectorizer(rows['train']);pat=list(MASKS)
    table=pattern_prior(mods['source'],mods['memory'],bank,pat)
    priors={split:table[torch.tensor([pat.index(x['pattern']) for x in data])] for split,data in rows.items()}
    model,stats=train_one(seed,True,rows,vec,priors,50)
    assert stats['steps']==50
    assert model.prior_scale.requires_grad is False
    assert before==signature(mods)
    assert all(not p.requires_grad for m in mods.values() for p in m.parameters())


def test_saved_checkpoint_reloaded_with_correct_lineage():
    from e118_contextual_cloze import ContextReranker
    for s in SEEDS:
        for name in ('context_only','context_plus_memory'):
            cp=torch.load(ROOT/'results'/f'seed_{s}'/f'{name}.pt',weights_only=True)
            assert cp['seed']==s and cp['train_data_hash']==dataset_hash()
            model=ContextReranker(cp['state_dict']['semantic.0.weight'].shape[1],name=='context_plus_memory')
            model.load_state_dict(cp['state_dict'],strict=True)
            assert fingerprint(model)==cp['model_fingerprint']


def test_saved_benchmark_has_no_unjustified_generalization_claim():
    r=json.loads((ROOT/'results'/'summary.json').read_text())
    assert r['aggregate']['context_only']['paraphrase']=={'correct':120,'total':150}
    assert r['aggregate']['context_plus_memory']['paraphrase']=={'correct':122,'total':150}
    assert r['aggregate']['context_plus_memory']['novel']=={'correct':96,'total':150}
    assert r['aggregate']['memory_only']['novel']=={'correct':72,'total':150}
    assert r['aggregate']['tfidf_logistic']['novel']=={'correct':34,'total':50}
    assert all(r['runs'][str(s)]['old_outputs_unchanged'] for s in SEEDS)


def test_inference_is_context_sensitive_and_answer_is_not_a_model_input():
    a=answer('Explain the _eason for your decision.',seed=1302)
    b=answer('Winter is the coldest _eason of the year.',seed=1302)
    assert a['pattern']==b['pattern']=='_eason'
    assert a['model_prediction']=='reason' and b['model_prediction']=='season',(a,b)


def test_unknown_or_multiple_masks_rejected():
    with pytest.raises(ValueError):answer('There is no missing word here')
    with pytest.raises(ValueError):answer('The _eason and __ttle were visible')


def test_context_swap_degrades_average_performance():
    r=json.loads((ROOT/'results'/'summary.json').read_text())
    for name in ('context_only','context_plus_memory'):
        normal=sum(r['runs'][str(s)]['arms'][name]['scores']['paraphrase']['correct'] for s in SEEDS)
        swapped=sum(r['runs'][str(s)]['arms'][name]['scores']['context_swapped_paraphrase']['correct'] for s in SEEDS)
        assert normal>=120 and swapped<=70,(name,normal,swapped)


def test_pattern_only_prediction_cannot_use_sentence_context():
    p='_eason';rs=[r for r in make_rows('paraphrase') if r['pattern']==p]
    assert {r['answer'] for r in rs}==set(MASKS[p])
    # Same wildcard pattern has exact same prior E112 distribution across contexts.
    _,mods,bank,_=load_full_lineage(1301)
    z=pattern_prior(mods['source'],mods['memory'],bank,[p,p,p])
    assert torch.equal(z[0],z[1]) and torch.equal(z[1],z[2])


def test_train_only_vectorizer_vocabulary():
    rows=make_rows('train');vec=fit_vectorizer(rows)
    assert len(vec.vocabulary_)>20
    assert 'blank' in vec.vocabulary_
    assert 'origami' not in vec.vocabulary_ # reserved for heldout novel prompt