from dataclasses import replace

import pytest
import torch

from mentra.artifacts.language import load
from mentra.infrastructure.runtime import Runtime
from mentra.modeling.language import LanguageConfig
from mentra.training.language import LanguageOptions, train


def experiment_options(**changes):
    return LanguageOptions(experiment=True, model={'n_layers':1,'d_model':32,'n_heads':4,'intermediate':64,
                           'context_size':32,'vocab_size':270}, sequence_length=16,
                           learning_rate=.001, betas=(.8,.9), weight_decay=.01, seed=7,
                           gradient_accumulation=2,batch_size=2,total_steps=4,eval_every=2,**changes)


def test_experiment_unlocked_but_defaults_remain_locked():
    assert LanguageOptions().learning_rate==3e-4 and LanguageOptions().max_runtime_seconds==600
    with pytest.raises(ValueError): LanguageOptions(learning_rate=.001)
    with pytest.raises(ValueError): LanguageConfig(d_model=32)
    options=experiment_options()
    assert options.max_runtime_seconds is None and options.configuration().d_model==32
    for change in [{'d_model':31},{'n_heads':3},{'vocab_size':12}]:
        with pytest.raises(ValueError): replace(options,model={**options.model,**change})
    with pytest.raises(ValueError): replace(options,betas=(1.,.5))


def test_experiment_resume_preserves_every_setting_and_weights(language_fixture,tmp_path):
    docs,tok=language_fixture;options=experiment_options()
    whole=train(docs,tok,tmp_path/'whole',options)
    part=train(docs,tok,tmp_path/'part',options,stop_after=2)
    again=train(docs,tok,tmp_path/'part',options,resume_from=part['checkpoint'])
    a,b=load(whole['checkpoint']),load(again['checkpoint'])
    assert a['weights_sha256']==b['weights_sha256']!=a['initial_weights_sha256']
    assert a['protocol']['gradient_accumulation']==2 and a['protocol']['seed']==7
    assert a['config']['vocab_size']==270 and a['execution']['device']=='cpu'
    assert a['optimizer_steps']==4
    assert torch.equal(a['sampler_rng'],b['sampler_rng'])
    with pytest.raises(ValueError,match='mismatch'):
        train(docs,tok,tmp_path/'bad',replace(options,seed=8),resume_from=part['checkpoint'])


def test_cpu_rejects_gpu_autocast():
    with pytest.raises(ValueError,match='CUDA'): Runtime('cpu','bf16')


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA hardware unavailable')
@pytest.mark.parametrize('precision',['fp32','bf16','fp16'])
def test_gpu_experiment_updates(language_fixture,tmp_path,precision):
    if precision=='bf16' and not torch.cuda.is_bf16_supported():pytest.skip('GPU lacks bf16')
    docs,tok=language_fixture
    out=train(docs,tok,tmp_path/precision,replace(experiment_options(),device='cuda',precision=precision))
    state=load(out['checkpoint'])
    assert state['execution']['device'].startswith('cuda')
    assert state['weights_sha256']!=state['initial_weights_sha256']
    for key in ('model_device','input_device','optimizer_device'):
        assert state['loss_history'][-1][key].startswith('cuda')
    assert state['hardware']['peak_cuda_bytes']>0
