"""Real answer-span shifts, prompt masking, padding and rehearsal rounding."""
import pytest
import torch

from mentra.tokenization.bpe import ByteBPE
from mentra.training.answers import padded, quotas, supervised


def test_answer_only_shift_and_padding():
    t=ByteBPE((),(('test','0'*64),))
    x,y=supervised('SAME? 7 | 4\nAnswer:','DIFFERENT',t,128)
    assert y[y!=0].tolist()==t.encode('DIFFERENT')+[2]
    prefix=1+len(t.encode('SAME? 7 | 4\nAnswer:'))
    assert not y[:prefix-1].any()
    assert x[prefix:].tolist()==t.encode('DIFFERENT')
    short=supervised('SAME? A | A\nAnswer:','SAME',t,128)
    batch=padded([(x,y),short],2)[0]
    assert batch[0].shape==batch[1].shape
    assert int((batch[1]!=0).sum())==len(t.encode('DIFFERENT'))+len(t.encode('SAME'))+2
    with pytest.raises(ValueError):supervised('A'*100,'SAME',t,16)


def test_rehearsal_fraction_does_not_drift():
    counts=[quotas(i*64,64) for i in range(400)]
    assert set(counts)=={9,10}
    assert sum(counts)==3840
    assert sum(counts)/(400*64)==.15
    assert torch.isfinite(torch.tensor(counts,dtype=torch.float32)).all()


def test_native_answer_updates_preserve_parent_and_reject_heldout(trained_language,tmp_path):
    from mentra.artifacts.checkpoints import file_sha256
    from mentra.artifacts.language import load
    from mentra.training.answers import train_answers
    from mentra.training.language import LanguageOptions

    docs,tok,report=trained_language
    origin=load(report['checkpoint']);parent={'path':report['checkpoint'],'sha256':file_sha256(report['checkpoint'])}
    options=LanguageOptions(experiment=True,model=origin['config'],sequence_length=128,total_steps=2,batch_size=2)
    examples=[{'id':'train-a','prompt':'SAME? A | A\nAnswer:','answer':'SAME','partition':'train','sha256':'0'*64}]
    rehearsal=[d for d in docs if d['split']=='train']
    _,result=train_answers(origin,tok,examples,rehearsal,tmp_path/'answer',options,parent)
    state=load(result['checkpoint'])
    assert result['initial_weights_sha256']==origin['weights_sha256']!=result['weights_sha256']
    assert result['labels']==128 and result['replay_labels']==19
    assert state['tokenizer_sha256']==origin['tokenizer_sha256']
    assert file_sha256(report['checkpoint'])==parent['sha256']
    with pytest.raises(ValueError,match='TRAIN'):
        train_answers(origin,tok,[{**examples[0],'partition':'heldout'}],rehearsal,tmp_path/'forbidden',options,parent)
