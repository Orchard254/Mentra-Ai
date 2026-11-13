"""E108 scoped checks; historical E105 or Academy credentials are never assumed."""
from pathlib import Path
import torch
import pytest
from e108_novel_to_familiar import (
    HERE, rows, splits, load_e106, teach_pos, adapt_without_pos_labels,
    features, fingerprint, predict, run_one, POSHead, UnlabeledAdapter,
)

SOURCE_ROOT=HERE.parent/'mentra_e106'/'results'
if not SOURCE_ROOT.exists(): SOURCE_ROOT=HERE.parent/'e106'/'results'

def test_dataset_split_and_provenance():
    novel=rows(HERE/'novel_labeled_words.csv')
    familiar=rows(HERE/'familiar_evaluation_only.csv')
    src,old,known,seed=load_e106(SOURCE_ROOT/'seed_1301')
    assert len(novel)==20 and len(familiar)==36
    assert set(w for w,_ in novel).isdisjoint(set(known))
    assert set(w for w,_ in familiar)<=set(known)
    a,b,c,d=splits(novel,familiar,17)
    assert len(a)==16 and len(b)==4 and len(c)==24 and len(d)==12
    assert all(sum(l==label for _,l in bucket)==count for label,count,bucket in [
        ('NOUN',8,a),('VERB',8,a),('NOUN',2,b),('VERB',2,b),
        ('NOUN',12,c),('VERB',12,c),('NOUN',6,d),('VERB',6,d)])
    assert not ({w for w,_ in a}&{w for w,_ in c})

def test_stage_b_refuses_pos_labels():
    src,old,known,seed=load_e106(SOURCE_ROOT/'seed_1301')
    tr,_,unlabeled,_=splits(rows(HERE/'novel_labeled_words.csv'),rows(HERE/'familiar_evaluation_only.csv'),17)
    teacher=teach_pos(src,old,tr,seed+17,steps=40)
    with pytest.raises(TypeError):
        adapt_without_pos_labels(src,old,teacher,unlabeled,seed+17,steps=1)
    with pytest.raises(TypeError):features(src,old,[('banana','NOUN')])

def test_real_stage_a_updates_only_new_pos_head():
    torch.set_num_threads(1)
    src,old,known,seed=load_e106(SOURCE_ROOT/'seed_1301')
    tr,_,_,_=splits(rows(HERE/'novel_labeled_words.csv'),rows(HERE/'familiar_evaluation_only.csv'),17)
    before=(fingerprint(src),fingerprint(old))
    torch.manual_seed(seed+17)
    virgin=POSHead()
    old_h=fingerprint(virgin)
    teacher=teach_pos(src,old,tr,seed+17,steps=100)
    assert fingerprint(teacher)!=old_h
    assert (fingerprint(src),fingerprint(old))==before
    assert all(not p.requires_grad for p in list(src.parameters())+list(old.parameters())+list(teacher.parameters()))

def test_unlabeled_adapter_changes_only_adapter():
    torch.set_num_threads(1)
    src,old,known,seed=load_e106(SOURCE_ROOT/'seed_1301')
    tr,_,unlabeled,_=splits(rows(HERE/'novel_labeled_words.csv'),rows(HERE/'familiar_evaluation_only.csv'),17)
    h=teach_pos(src,old,tr,seed+17,steps=80)
    before=[fingerprint(t) for t in (src,old,h)]
    torch.manual_seed(seed+17+347)
    fresh=UnlabeledAdapter(); virgin=fingerprint(fresh)
    adapter,info=adapt_without_pos_labels(src,old,h,[w for w,_ in unlabeled],seed+17,steps=20)
    assert info['gold_pos_labels_seen']==0
    assert fingerprint(adapter)!=virgin
    assert [fingerprint(t) for t in (src,old,h)]==before
    assert all(not p.requires_grad for p in adapter.parameters())

def test_actual_full_run_frozen_and_reload(tmp_path):
    torch.set_num_threads(1)
    rec=run_one(SOURCE_ROOT/'seed_1301',17,tmp_path,teach_steps=600,adapt_steps=200)
    assert rec['source_frozen'] and rec['stage_a_frozen_during_stage_b'] and rec['old_word_predictions_unchanged']
    assert rec['stage_b_info']['gold_pos_labels_seen']==0
    assert rec['pre_adaptation']['teach_recall']['correct']==16
    p=tmp_path/'source_1301_split_17'
    assert (p/'pos_head.pt').is_file() and (p/'unlabeled_adapter.pt').is_file()
    assert rec['pre_adaptation']['familiar_inductive']['total']==12
    assert rec['post_adaptation']['familiar_inductive']['total']==12

def test_altered_checkpoint_fails_closed(tmp_path):
    srcroot=SOURCE_ROOT/'seed_1301'
    for fn in ['frozen_head.pt','frozen_source.pt']:
        (tmp_path/fn).write_bytes((srcroot/fn).read_bytes())
    d=torch.load(tmp_path/'frozen_source.pt',weights_only=True)
    d['frozen_source_sha256']='0'*64
    torch.save(d,tmp_path/'frozen_source.pt')
    with pytest.raises(ValueError,match='fingerprint'):
        load_e106(tmp_path)