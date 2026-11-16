"""Behavior checks for ordered native updates, exact recovery and failed-stage isolation."""
import json
from dataclasses import replace

import pytest
import torch

from mentra.artifacts.language import load
from mentra.curriculum.academy import Curriculum
from mentra.data.packing import Packed
from mentra.data.stages import StageDataset
from mentra.training.staged import batches, gate_reasons, replay_quota, run_curriculum


def make_curriculum(tmp_path):
    stages=[]
    for name in ('letters','words','sentences'):
        folder=tmp_path/name;folder.mkdir()
        (folder/'text.jsonl').write_text('\n'.join(json.dumps({'text':f'{name}: document {i} is different.'}) for i in range(20)))
        stages.append({'name':name,'data_paths':[name],'steps':4,'optimizer_reset':False,
                       'replay_fraction':.15 if stages else 0,'replay_from':[s['name'] for s in stages],
                       'gate':{'max_heldout_loss':20,'max_retention_regression':10}})
    raw={'experiment':True,'model':{'n_layers':1,'d_model':32,'n_heads':4,'intermediate':64,'context_size':32,'vocab_size':300},
         'training':{'sequence_length':16,'batch_size':2,'gradient_accumulation':2,'learning_rate':.001},
         'tokenizer':{'vocab_size':280},'checkpoint_every':2,'stages':stages,'sample_prompts':['The'],'generation_tokens':4}
    path=tmp_path/'curriculum.json';path.write_text(json.dumps(raw));return path


def test_runner_order_replay_resume_and_optimizer_continuity(tmp_path):
    torch.set_num_threads(1);config=make_curriculum(tmp_path)
    full=run_curriculum(config,tmp_path/'full')
    paused=run_curriculum(config,tmp_path/'resumed',stop_after_steps=6)
    assert paused['index']==1 and paused['stage_step']==2
    resumed=run_curriculum(config,tmp_path/'resumed',resume=True)
    a=load(tmp_path/'full'/'stage-sentences.pt');b=load(tmp_path/'resumed'/'stage-sentences.pt')
    assert a['weights_sha256']==b['weights_sha256']
    assert a['optimizer_steps']==12 and b['optimizer_steps']==12
    assert a['sampler_rng'].equal(b['sampler_rng'])
    assert full['curves']==resumed['curves']
    assert [r['stage'] for r in full['results']]==['letters','words','sentences']
    assert full['results'][1]['replay_labels']==replay_quota(256,.15)==38
    assert full['last_good']['path'].endswith('stage-sentences.pt')
    with pytest.raises(ValueError,match='already exists'):run_curriculum(config,tmp_path/'full')


def test_failed_stage_keeps_last_good_and_requires_new_run(tmp_path):
    config=make_curriculum(tmp_path);raw=json.loads(config.read_text());raw['stages'][1]['gate']={'max_heldout_loss':0}
    config.write_text(json.dumps(raw));out=tmp_path/'failed';p=run_curriculum(config,out)
    assert p['status']=='failed' and p['index']==1
    assert (out/'rejected-words.pt').is_file() and not (out/'stage-words.pt').exists()
    assert p['last_good']['path'].endswith('stage-letters.pt')
    assert run_curriculum(config,out,resume=True)['status']=='failed'


def test_stage_checkpoint_restart_and_changed_data_refusal(tmp_path):
    config=make_curriculum(tmp_path);out=tmp_path/'source'
    run_curriculum(config,out,stop_after_stage='letters')
    stopped=run_curriculum(config,out,resume=True,stop_after_stage='letters')
    assert stopped['index']==1 and len(stopped['curves'])==4
    assert not (out/'stage-words.pt').exists()
    run_curriculum(config,out,resume=True)
    run_curriculum(config,tmp_path/'child',from_checkpoint=out/'stage-letters.pt')
    # Explicit optimizer_reset=False also preserves native optimizer and sampler state across run folders.
    parent=load(out/'stage-letters.pt');child=load(tmp_path/'child'/'stage-words.pt')
    assert child['initial_weights_sha256']==parent['weights_sha256']
    assert child['parent']['sha256']
    assert load(out/'stage-sentences.pt')['weights_sha256']==load(tmp_path/'child'/'stage-sentences.pt')['weights_sha256']
    p=tmp_path/'words'/'extra.txt';p.write_text('Changed data must invalidate recovery.')
    with pytest.raises(ValueError,match='resume configuration|heldout source leaked'):run_curriculum(config,out,resume=True)


def test_replay_budget_partial_epochs_and_retention_limits(tmp_path):
    config=make_curriculum(tmp_path);c=Curriculum.load(config);data=StageDataset.load(c);tok=data.fit_tokenizer(280,experiment=True)
    current=Packed(data.stages['words'].train,tok,16);old=Packed(data.stages['letters'].train,tok,16)
    options=c.options(c.stages[1],4);rng=torch.Generator().manual_seed(42)
    for start,count in [(0,64),(64,64),(128,7)]:
        rows,replay=batches(current,old,options,rng,start,count,.15)
        assert sum(int((y!=0).sum()) for _,y in rows)==count
        assert replay==replay_quota(start+count,.15)-replay_quota(start,.15)
    stage=replace(c.stages[1],gate={'target_perplexity':2,'max_retention_regression':{'letters':.1}})
    before={'letters':{'loss':1},'words':{'loss':1}}
    assert len(gate_reasons(stage,before,{'letters':{'loss':1.2},'words':{'loss':1,'perplexity':3}}))==2


def test_reports_raw_outputs_probes_and_resume_metrics(tmp_path):
    config=make_curriculum(tmp_path);probes=tmp_path/'probes';probes.mkdir()
    (probes/'letters.jsonl').write_text(json.dumps({'prompt':'Copy a:','expected':'an impossible expected response longer than four tokens'}))
    out=tmp_path/'reports';run_curriculum(config,out,stop_after_steps=2)
    run_curriculum(config,out,resume=True)
    summary=json.loads((out/'summary.json').read_text());samples=json.loads((out/'samples.json').read_text())
    assert summary['status']=='complete' and summary['labels']==768
    assert samples['stages']['letters']['probes']['letters']['correct']==0
    assert 'token_ids' in samples['stages']['letters']['probes']['letters']['responses'][0]
    metrics=[json.loads(line) for line in (out/'metrics.jsonl').read_text().splitlines()]
    assert len([r for r in metrics if r['kind']=='train'])==12
    assert len(json.loads((out/'retention.json').read_text())['rows'])==3
    assert '## Retention' in (out/'report.md').read_text()
    (probes/'letters.jsonl').write_text(json.dumps({'prompt':'Changed','expected':'a'}))
    with pytest.raises(ValueError,match='resume configuration'):run_curriculum(config,out,resume=True)


def test_baselines_match_budgets_and_scratch_initialization(tmp_path,capsys):
    from mentra.evaluation.staged import compare_runs
    config=make_curriculum(tmp_path);runs={}
    for mode in ('staged','shuffled','scratch-per-stage'):
        runs[mode]=run_curriculum(config,tmp_path/mode,mode=mode)
    for p in runs.values():assert sum(r['labels'] for r in p['curves'])==768
    hashes={load(tmp_path/mode/'initial.pt')['weights_sha256'] for mode in runs}
    assert len(hashes)==1
    a=load(tmp_path/'scratch-per-stage'/'stage-letters.pt');b=load(tmp_path/'scratch-per-stage'/'stage-words.pt')
    assert a['initial_weights_sha256']==b['initial_weights_sha256']
    assert b['parent'] is None and b['optimizer_steps']==4
    assert sum(r['replay_labels'] for r in runs['shuffled']['curves'])==0
    compare_runs([tmp_path/mode for mode in runs]);output=capsys.readouterr().out
    assert 'labels | 768 | 768 | 768' in output and 'prompt |' in output
    assert 'WARNING: incomplete' not in output


def test_shuffled_exact_resume(tmp_path):
    config=make_curriculum(tmp_path)
    run_curriculum(config,tmp_path/'full',mode='shuffled')
    run_curriculum(config,tmp_path/'part',mode='shuffled',stop_after_steps=5)
    run_curriculum(config,tmp_path/'part',mode='shuffled',resume=True)
    assert load(tmp_path/'full'/'stage-sentences.pt')['weights_sha256']==load(tmp_path/'part'/'stage-sentences.pt')['weights_sha256']


@pytest.mark.parametrize('boundary',['initial','passed'])
def test_recovery_across_publication_crash_boundaries(tmp_path,monkeypatch,boundary):
    import mentra.training.staged as engine
    config=make_curriculum(tmp_path);full=run_curriculum(config,tmp_path/'full');crashed=False
    publish=engine.publish;snapshot=engine.snapshot
    def interrupted_publish(*args,**kwargs):
        nonlocal crashed
        answer=publish(*args,**kwargs)
        if boundary=='initial' and not crashed:
            crashed=True;raise RuntimeError('simulated disconnect after initial publication')
        return answer
    def interrupted_snapshot(*args,**kwargs):
        nonlocal crashed
        answer=snapshot(*args,**kwargs)
        if boundary=='passed' and args[2]['status']=='passed' and not crashed:
            crashed=True;raise RuntimeError('simulated disconnect before stage alias publication')
        return answer
    monkeypatch.setattr(engine,'publish',interrupted_publish);monkeypatch.setattr(engine,'snapshot',interrupted_snapshot)
    with pytest.raises(RuntimeError,match='simulated disconnect'):run_curriculum(config,tmp_path/'crash')
    resumed=run_curriculum(config,tmp_path/'crash',resume=True)
    assert resumed['status']=='complete' and resumed['curves']==full['curves']
    assert load(tmp_path/'full'/'stage-sentences.pt')['weights_sha256']==load(tmp_path/'crash'/'stage-sentences.pt')['weights_sha256']


def test_partial_epoch_budget_and_optimizer_reset(tmp_path):
    from math import ceil
    config=make_curriculum(tmp_path);raw=json.loads(config.read_text())
    for s in raw['stages']:
        s.pop('steps');s['epochs']=.17;s['optimizer_reset']=True
    config.write_text(json.dumps(raw));c=Curriculum.load(config);data=StageDataset.load(c)
    out=tmp_path/'epochs';p=run_curriculum(config,out);tok=__import__('mentra.tokenization.bpe',fromlist=['ByteBPE']).ByteBPE.load(out/'tokenizer.json')
    for result in p['results']:
        assert result['labels']==ceil(data.stages[result['stage']].tokens(tok)*.17)
        assert result['replay_labels']==replay_quota(result['labels'],.15 if result['stage']!='letters' else 0)
    assert load(out/'stage-sentences.pt')['optimizer_steps']==p['stage_step']


@pytest.mark.parametrize('limit', [2., 4.])
def test_runtime_limit_survives_checkpoints_and_stage_boundaries(tmp_path, monkeypatch, limit):
    from types import SimpleNamespace

    import mentra.training.staged as engine

    torch.set_num_threads(1)
    config=make_curriculum(tmp_path);raw=json.loads(config.read_text())
    raw['training']['max_runtime_seconds']=limit;raw['checkpoint_every']=1
    config.write_text(json.dumps(raw))
    clock=[0.]
    monkeypatch.setattr(engine, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    full=run_curriculum(config,tmp_path/'full')
    original_update=engine.Session.update

    def timed_update(self, examples):
        result=original_update(self,examples)
        clock[0]+=1.
        return result

    monkeypatch.setattr(engine.Session,'update',timed_update)
    out=tmp_path/'limited';paused=run_curriculum(config,out)
    assert len(paused['curves'])==int(limit)
    assert paused['index']==(1 if limit==4 else 0)
    assert paused['stage_step']==int(limit)
    for _ in range(12):
        resumed=run_curriculum(config,out,resume=True)
        if resumed['status']=='complete':break
    assert resumed['status']=='complete'
    assert resumed['curves']==full['curves']
    assert load(out/'stage-sentences.pt')['weights_sha256']==load(tmp_path/'full'/'stage-sentences.pt')['weights_sha256']
