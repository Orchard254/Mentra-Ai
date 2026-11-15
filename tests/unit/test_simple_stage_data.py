import json

import pytest
import torch

from mentra.curriculum.academy import Curriculum
from mentra.data.packing import Packed
from mentra.data.stages import StageDataset, inspect_data
from mentra.tokenization.bpe import ByteBPE


def make_config(tmp_path,names=('pp1','grade1')):
    stages=[]
    for name in names:
        p=tmp_path/name;p.mkdir()
        (p/'a.jsonl').write_text(''.join(json.dumps({'text':f'{name} original document number {i}.'})+'\n' for i in range(20)))
        stages.append({'name':name,'data_paths':[name],'steps':2,'gate':{'max_heldout_loss':20}})
    raw={'experiment':True,'model':{'n_layers':1,'d_model':32,'n_heads':4,'intermediate':64,'context_size':32,'vocab_size':512},
         'training':{'sequence_length':16},'tokenizer':{'vocab_size':300},'stages':stages}
    path=tmp_path/'curriculum.json';path.write_text(json.dumps(raw));return Curriculum.load(path)


def test_plain_text_and_jsonl_dedup_and_deterministic_split(tmp_path):
    c=make_config(tmp_path);p=tmp_path/'pp1'
    (p/'duplicate.txt').write_text('pp1 original document number 0.')
    first=StageDataset.load(c);again=StageDataset.load(c)
    assert first.sha256==again.sha256
    assert first.stages['pp1'].duplicates==1
    assert len(first.stages['pp1'].train)==18 and len(first.stages['pp1'].heldout)==2
    a=first.fit_tokenizer(300,experiment=True);b=again.fit_tokenizer(300,experiment=True)
    assert a.sha256==b.sha256
    held={d['sha256'] for s in first.stages.values() for d in s.heldout}
    assert not held & {sha for _,sha in a.sources}
    metrics=inspect_data(c,first,a)
    assert metrics['stages'][0]['documents']==20 and metrics['stages'][0]['warnings']


def test_cross_stage_heldout_leak_blocks_fitting(tmp_path):
    c=make_config(tmp_path);data=StageDataset.load(c)
    held=data.stages['pp1'].heldout[0]
    data.stages['grade1'].train.append(held);data.stages['grade1'].leakage=1
    with pytest.raises(ValueError,match='leakage'):data.fit_tokenizer(300,experiment=True)


def test_small_vocab_fallback_and_byte_roundtrip(tmp_path):
    c=make_config(tmp_path,names=('tiny',))
    (tmp_path/'tiny/a.jsonl').write_text('{"text":"a"}\n{"text":"b"}\n')
    data=StageDataset.load(c);tok=data.fit_tokenizer(5000,experiment=True)
    assert tok.vocab_size==260 and not tok.merges
    assert tok.decode(tok.encode('arbitrary 🙂'))=='arbitrary 🙂'
    path=tmp_path/'tokenizer.json';tok.save(path);assert ByteBPE.load(path).sha256==tok.sha256
    with pytest.raises(ValueError):data.fit_tokenizer(5000)


def test_eos_packing_pad_labels_and_batch_quota(tmp_path):
    c=make_config(tmp_path);data=StageDataset.load(c);tok=data.fit_tokenizer(270,experiment=True)
    docs=data.stages['pp1'].train
    packed=Packed(docs,tok,16);finite=packed.evaluation()
    assert sum(packed.stream.count(x) for x in [2])==len(docs)
    assert int((finite.targets!=0).sum())==packed.token_count
    mask=finite.inputs[:,1:]!=0
    assert torch.equal(finite.inputs[:,1:][mask],finite.targets[:,:-1][mask])
    assert finite.targets[finite.targets!=0][-1]==2
    x,y=packed.sample(3,torch.Generator().manual_seed(42),labels=17)
    assert x.shape==y.shape==(3,16) and int((y!=0).sum())==17
    assert not (x[:,0]==0).any()


def test_single_document_warns_but_cannot_manufacture_heldout(tmp_path):
    c=make_config(tmp_path,names=('tiny',));(tmp_path/'tiny/a.jsonl').write_text('{"text":"one document"}\n')
    data=StageDataset.load(c);assert not data.stages['tiny'].heldout
    assert inspect_data(c,data)['stages'][0]['warnings']
    with pytest.raises(ValueError,match='two distinct'):data.fit_tokenizer(300,experiment=True)


def test_provided_tokenizer_cannot_hide_heldout_fitting(tmp_path):
    c=make_config(tmp_path);data=StageDataset.load(c);held=data.stages['pp1'].heldout[0]
    record={**held,'split':'train','approved':True,'license':'test','provenance':'test fixture'}
    tokenizer=ByteBPE.fit([record],vocab_size=260)
    with pytest.raises(ValueError,match='leaked'):data.validate_tokenizer(tokenizer)
    assert inspect_data(c,data,tokenizer)['stages'][0]['leakage_count']==1
