"""Focused executable model tests, independent of full-repository CI."""
from pathlib import Path
import sys, torch, pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from e107_word_pos import (csv_rows, split_label_rows, load_frozen_e106,
    verify_dataset, xy, train_head, predictions, run_one, fingerprint,
    LABELS, POSHead, encode_features)
from experiment import corpus, tokenize  # E106 source path injected by study

ROOT=Path(__file__).resolve().parent
E106_ROOT=(ROOT.parent/'e106' if (ROOT.parent/'e106'/'experiment.py').exists()
          else ROOT.parent/'mentra_e106')
SRC=E106_ROOT/'results'/'seed_1301'

def test_two_column_dataset_and_label_partition():
    k,_,_,t=corpus(1301)
    r=csv_rows(ROOT/'labeled_words.csv')
    oov=csv_rows(ROOT/'external_words.csv')
    verify_dataset(r,oov,k,t)
    train,dev,exam=split_label_rows(r,17)
    assert len(train)==18 and len(dev)==6 and len(exam)==12
    for split,n in zip([train,dev,exam],[9,3,6]):
        assert sum(l=='NOUN' for w,l in split)==n
        assert sum(l=='VERB' for w,l in split)==n
    assert {w for w,_ in train}.isdisjoint({w for w,_ in dev+exam})

def test_loaded_real_pretrained_source_and_old_recognizer_frozen():
    src,old,known,seed=load_frozen_e106(SRC)
    assert seed==1301 and len(known)==110
    assert all(not x.requires_grad for m in (src,old) for x in m.parameters())
    features=encode_features(src,old,['banana','discover','garden'])
    assert features.shape==(3,175)
    assert not features.requires_grad

def test_train_new_category_head_without_old_weight_updates(tmp_path):
    torch.set_num_threads(1)
    r=run_one(SRC,17,tmp_path,steps=650)
    assert r['source_weights_unchanged']
    assert r['recognition_weights_unchanged']
    assert r['old_word_predictions_unchanged']
    assert r['metrics']['train']['correct']==18
    assert r['metrics']['word_type_holdout']['total']==12
    assert r['metrics']['genuine_e106_oov']['total']==20
    assert r['new_trainable_parameters']>0
    assert (tmp_path/'source_1301_split_17'/'pos_head.pt').is_file()

def test_seeded_split_changes_but_source_stays_constant():
    rows=csv_rows(ROOT/'labeled_words.csv')
    a=split_label_rows(rows,17)
    b=split_label_rows(rows,29)
    assert a[0]!=b[0] and a[2]!=b[2]
    assert split_label_rows(rows,17)==a

def test_bad_parent_sha_fails_closed(tmp_path):
    payload=torch.load(SRC/'frozen_source.pt',weights_only=True)
    payload['frozen_source_sha256']='0'*64
    torch.save(payload,tmp_path/'frozen_source.pt')
    torch.save(torch.load(SRC/'frozen_head.pt',weights_only=True),tmp_path/'frozen_head.pt')
    with pytest.raises(AssertionError):load_frozen_e106(tmp_path)

def test_new_head_loaded_without_training():
    src,old,words,seed=load_frozen_e106(SRC)
    rows=csv_rows(ROOT/'labeled_words.csv'); train,dev,exam=split_label_rows(rows,17)
    x,y=xy(src,old,train)
    h=train_head(x,y,seed+17,steps=200)
    assert all(not p.requires_grad for p in h.parameters())
    assert predictions(h,src,old,exam)['total']==12