import torch
from experiment import Encoder, LexicalStage, RecognitionHead, corpus, fit_stage1, fit_stage2, fingerprint, exam

def test_splits_are_disjoint():
    known,train,dev,test=corpus(1301)
    assert len(known)==110
    assert len(train)==35
    assert len(test)>=25
    assert len(set(known+train+dev+test))==len(known+train+dev+test)

def test_source_frozen_with_actual_training():
    torch.set_num_threads(1)
    known,unk,dev,test=corpus(1301)
    stage,score=fit_stage1(known,1301,300)
    assert score==1.0
    before=fingerprint(stage)
    head,returned=fit_stage2(stage,known,unk,1301,350)
    assert returned==before==fingerprint(stage)
    assert all(p.requires_grad is False for p in stage.parameters())
    assert all(p.requires_grad is False for p in head.parameters())
    result,_=exam(stage,head,known,test,1301)
    assert result['clean']['accuracy']==1.0
    assert result['missing']['accuracy']>=0.9
    assert result['swap']['accuracy']>=0.9

def test_unknown_class_separate():
    head=RecognitionHead(110)
    assert head(torch.randn(2,64)).shape==(2,111)

def test_inference_load_frozen_checkpoints(tmp_path):
    from experiment import run
    from predict import load, predict
    torch.set_num_threads(1)
    rec=run(1301,tmp_path,300,350)
    lex,head,vocab=load(tmp_path,1301)
    assert fingerprint(lex)==rec['source_sha256']
    assert all(not p.requires_grad for p in [*lex.parameters(),*head.parameters()])
    example=predict(tmp_path,1301,[vocab[0]])[0]
    assert example['recognized']==vocab[0]