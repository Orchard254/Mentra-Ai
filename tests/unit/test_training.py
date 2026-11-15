"""Unit gate: training configuration input validation."""
from pathlib import Path
import pytest
from mentra.training.trainer import TrainOptions, train


def test_reject_invalid_optimizer_budget_before_loading_data(tmp_path: Path):
    with pytest.raises(ValueError, match="steps"):
        train(TrainOptions(train_file=tmp_path / "none.txt", val_file=tmp_path / "bad.txt", output_dir=tmp_path / "run", max_steps=0))

import torch

from mentra.artifacts.checkpoints import load_checkpoint
from mentra.data.corpus import Exercise
from mentra.training.trainer import AcademyTrainOptions, academy_batch, train_academy_k0


def test_academy_batch_masks_question_and_hint():
    ex = Exercise("K0-1", "K0", "case_conversion", "train", "worked",
                  "Write lowercase B.", "b", "Convert capital to small.")
    x, y = academy_batch((ex,), 256, torch.device("cpu"))
    answer_positions = (y[0] != -100).nonzero().flatten().tolist()
    assert len(answer_positions) == 2  # 'b' and response terminator only
    assert [int(y[0, i]) for i in answer_positions] == [ord("b"), ord("\n")]
    assert x.shape == y.shape


def test_k0_training_creates_unaccepted_native_candidate(tmp_path: Path):
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "legacy" / "academy" / "k0"
    train = root / "teaching_examples.jsonl"
    val = root / "validation_examples.jsonl"
    output = tmp_path / "candidate"
    report = train_academy_k0(AcademyTrainOptions(research_only=True, train_exercises=train, val_exercises=val,
                                                  output_dir=output, max_steps=2, eval_every=1,
                                                  batch_size=2, d_model=16, n_layers=1,
                                                  n_heads=2, context_size=256))
    assert report["status"] == "candidate_not_graduated"
    assert report["new_optimizer_steps"] == 2
    checkpoint = load_checkpoint(output / "candidate.pt")
    assert checkpoint["academy"]["accepted"] is False
    assert checkpoint["academy"]["research_only"] is True
    assert checkpoint["academy"]["lesson_id"] == "K0"
    assert checkpoint["data"]["train_examples"] == 255
    assert (output / "academy-report.json").exists()
    with pytest.raises(ValueError, match="empty"):
        train_academy_k0(AcademyTrainOptions(research_only=True, train_exercises=train, val_exercises=val,
                                             output_dir=output, max_steps=1,
                                             d_model=16, n_layers=1, n_heads=2,
                                             context_size=256))


def test_foundation_answer_mask_includes_stop_and_excludes_padding():
    from mentra.data.foundations import Row
    from mentra.training.lessons import response_batch
    records = [Row('COPY ABC=', 'ABC'), Row('START=', 'A')]
    x, y = response_batch(records, 32)
    assert y[0][y[0] != -100].tolist() == list(b'ABC\n')
    assert y[1][y[1] != -100].tolist() == list(b'A\n')
    assert (y[1, -2:] == -100).all()
    with pytest.raises(ValueError, match='context'):
        response_batch(records, 2)


def test_native_foundation_continuation_preserves_parent_then_updates(tmp_path):
    from types import SimpleNamespace
    from mentra.data.foundations import make_lessons
    from mentra.training.lessons import fit_lesson, weight_digest
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import atomic_torch_save, training_state, model_from_checkpoint, file_sha256
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = MentraLM(ModelConfig(context_size=32, d_model=16, n_heads=2, n_layers=1))
    first, second = make_lessons()[:2]
    # No exam attribute: fitting must depend exclusively on public splits.
    public = SimpleNamespace(name=first.name, train=first.train, validation=first.validation)
    opt, result, _ = fit_lesson(model, public, [], max_steps=2, seed=1, progress_path=tmp_path/'a.json')
    assert result['changed_parameter_tensors'] > 0
    path = tmp_path/'parent.pt'
    state = training_state(model=model, optimizer=opt, step=2, data={}, training={}, best_val_loss=1.)
    parent_hash = atomic_torch_save(state, path)
    child = model_from_checkpoint(load_checkpoint(path), torch.device('cpu'))
    assert weight_digest(child) == result['final_weights_sha256']
    _, after, _ = fit_lesson(child, second, [first], max_steps=2, seed=2, progress_path=tmp_path/'b.json')
    assert after['initial_weights_sha256'] == result['final_weights_sha256']
    assert after['final_weights_sha256'] != result['final_weights_sha256']
    assert after['replay_example_presentations'] == 16
    assert file_sha256(path) == parent_hash


def test_foundation_failure_stops_and_preserves_output(tmp_path):
    from mentra.training.lessons import run_foundations
    output = tmp_path/'run'
    result = run_foundations(output, max_steps=1)
    assert len(result) == 1
    assert result[0]['development_pass'] is False
    assert not (output/'copy_symbol-candidate.pt').exists()
    assert load_checkpoint(output/'engine-candidate.pt')['foundation']['officially_accepted'] is False
    with pytest.raises(ValueError, match='empty'):
        run_foundations(output, max_steps=1)


def test_comparison_repair_rejects_wrong_parent_before_training(tmp_path):
    from mentra.training.lessons import repair_comparison
    from mentra.artifacts.checkpoints import atomic_torch_save,training_state
    from mentra.modeling.transformer import MentraLM,ModelConfig
    model=MentraLM(ModelConfig(d_model=16,n_layers=1,n_heads=2))
    opt=torch.optim.AdamW(model.parameters())
    path=tmp_path/'bad.pt'
    atomic_torch_save(training_state(model=model,optimizer=opt,step=0,data={},training={},best_val_loss=0.),path)
    with pytest.raises(ValueError,match='copy_sequence'):
        repair_comparison(path,tmp_path/'output',1)
    assert not (tmp_path/'output').exists()


def test_balanced_binary_sampler_and_public_loader_do_not_require_confirmation(tmp_path):
    import random,json
    from mentra.training.lessons import sample_records
    from mentra.training.scaffolds import load_public_lesson
    from mentra.data.foundations import Row,digest
    rows=(Row('SAME A A=','1'),Row('SAME A B=','0'),Row('SAME A C=','0'))
    sampled=sample_records(rows,random.Random(4),24,True)
    assert sum(r.answer=='1' for r in sampled)==12
    assert len(sampled)==24
    with pytest.raises(ValueError,match='even'):
        sample_records(rows,random.Random(4),3,True)
    file=tmp_path/'symbol-reproduction.jsonl'
    file.write_text(''.join(json.dumps(dict(prompt=r.prompt,answer=r.answer))+'\n' for r in rows))
    lesson=load_public_lesson(tmp_path,'symbol',{'symbol/reproduction':digest(rows)})
    assert lesson.train==lesson.validation==rows
    assert not lesson.exam
    with pytest.raises(ValueError,match='hash'):
        load_public_lesson(tmp_path,'symbol',{'symbol/reproduction':'wrong'})


def test_targeted_replay_has_exact_skill_and_binary_label_quotas():
    import random
    from collections import Counter
    from types import SimpleNamespace
    from mentra.data.foundations import Row
    from mentra.training.lessons import lesson_batch
    def lesson(name):
        return SimpleNamespace(name=name,train=(Row(name+' yes=','1'),Row(name+' no=','0')))
    current=lesson('new');old=[lesson('symbol'),lesson('position1')]
    rows,count=lesson_batch(current,old,random.Random(3),True,16,{'symbol':8,'position1':8})
    assert len(rows)==32 and count==16
    assert Counter(r.prompt.split()[0] for r in rows)=={'new':16,'symbol':8,'position1':8}
    for name,size in [('new',8),('symbol',4),('position1',4)]:
        assert sum(r.answer=='1' and r.prompt.startswith(name+' ') for r in rows)==size
    with pytest.raises(ValueError,match='sum'):
        lesson_batch(current,old,random.Random(3),True,16,{'symbol':6,'position1':8})
    with pytest.raises(ValueError,match='name'):
        lesson_batch(current,old,random.Random(3),True,16,{'symbol':16})
    with pytest.raises(ValueError,match='even'):
        lesson_batch(current,old,random.Random(3),True,15)


def test_normal_k0_cannot_bypass_prerequisites_via_python_api(tmp_path):
    opts=AcademyTrainOptions(train_exercises=tmp_path/'missing',val_exercises=tmp_path/'missing2',output_dir=tmp_path/'run')
    with pytest.raises(ValueError,match='prerequisites'):
        train_academy_k0(opts)
    assert not opts.output_dir.exists()


def test_native_fit_selects_robust_subgroup_checkpoint(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from mentra.training import lessons
    from mentra.modeling.transformer import MentraLM,ModelConfig
    from mentra.data.foundations import Row
    torch.set_num_threads(1)
    model=MentraLM(ModelConfig(context_size=32,d_model=16,n_layers=1,n_heads=2))
    rows=(Row('SAME ABC ABC=','1'),Row('SAME ABC DBC=','0'))
    lesson=SimpleNamespace(name='same',train=rows,validation=rows)
    def score(aggregate,first):
        return {'accuracy':aggregate,'per_answer':{c:{'correct':98,'total':100} for c in ('0','1')},
                'comparison_lengths':[3],'negative_positions':{
                  '3:'+n:{'correct':int(100*(first if n=='first' else .98)),'total':100}
                  for n in ('first','middle','last','all')}}
    # initial, step1 aggregate-favored but subgroup-poor, final robust.
    scores=iter([score(0.,0.),score(.99,.50),score(.98,.98)])
    monkeypatch.setattr(lessons,'score_operations',lambda *args:next(scores))
    _,result,_=lessons.fit_lesson(model,lesson,[],max_steps=2,seed=2,progress_path=tmp_path/'progress.json')
    assert result['selected_step']==2
    assert result['changed_parameter_tensors']>0
    assert result['history'][0]['selection_key'][0]==.5
    assert result['history'][1]['selection_key'][0]==.98


def test_grouped_batch_keeps_conflicting_labels_of_one_pair_together():
    import random
    from types import SimpleNamespace
    from mentra.data.foundations import Row
    from mentra.training.lessons import grouped_sample,lesson_batch
    def lesson(name):
        return SimpleNamespace(name=name,train=(Row(name+' yes=','1'),Row(name+' no=','0')))
    groups=((Row('SAME ABC ABD=','0'),Row('POS1 ABC ABD=','1')),
            (Row('SAME XYZ XYW=','0'),Row('POS2 XYZ XYW=','1')))
    picked=grouped_sample(groups,random.Random(7),8)
    assert len(picked)==8
    for index in range(0,8,2):
        pair=picked[index:index+2]
        assert {row.answer for row in pair}=={'0','1'}
        assert pair[0].prompt.split()[1]==pair[1].prompt.split()[1]
    with pytest.raises(ValueError,match='whole number'):
        grouped_sample(groups,random.Random(7),3)
    with pytest.raises(ValueError,match='equal size'):
        grouped_sample((groups[0],groups[0]+(Row('SAME QQQ QQT=','0'),)),random.Random(7),4)
    with pytest.raises(ValueError,match='one 0 and one 1'):
        grouped_sample(((Row('SAME ABC ABD=','0'),Row('SAME ABC ABD=','0')),),random.Random(7),2,True)
    current=lesson('routing')
    old=[lesson('symbol')]
    rows,count=lesson_batch(current,old,random.Random(3),True,16,{'symbol':16},groups)
    assert len(rows)==32 and count==16
    drawn=[row for row in rows if row.prompt in {r.prompt for group in groups for r in group}]
    assert len(drawn)==16
    from collections import Counter
    counts=Counter(row.prompt for row in drawn)
    for group in groups:
        left,right=group
        assert counts[left.prompt]==counts[right.prompt]>0


def test_native_fit_with_grouped_routing_updates_native_weights(tmp_path):
    from types import SimpleNamespace
    from mentra.training import lessons
    from mentra.modeling.transformer import MentraLM,ModelConfig
    from mentra.data.foundations import Row
    torch.set_num_threads(1)
    model=MentraLM(ModelConfig(context_size=32,d_model=16,n_layers=1,n_heads=2))
    rows=(Row('SAME ABC ABD=','0'),Row('POS1 ABC ABD=','1'))
    lesson=SimpleNamespace(name='routing',train=rows,validation=rows)
    groups=((rows[0],rows[1]),)
    _,result,_=lessons.fit_lesson(model,lesson,[],max_steps=2,seed=5,
                                   progress_path=tmp_path/'progress.json',new_groups=groups)
    assert result['changed_parameter_tensors']>0
    assert result['new_example_presentations']==64


def test_check_interval_controls_how_often_a_checkpoint_is_scored(tmp_path):
    from types import SimpleNamespace
    from mentra.training import lessons
    from mentra.modeling.transformer import MentraLM,ModelConfig
    from mentra.data.foundations import Row
    torch.set_num_threads(1)
    model=MentraLM(ModelConfig(context_size=32,d_model=16,n_layers=1,n_heads=2))
    rows=(Row('SAME ABC ABD=','0'),Row('POS1 ABC ABD=','1'))
    lesson=SimpleNamespace(name='routing',train=rows,validation=rows)
    _,result,_=lessons.fit_lesson(model,lesson,[],max_steps=6,seed=5,
                                   progress_path=tmp_path/'progress.json',
                                   new_groups=((rows[0],rows[1]),),check_interval=2)
    assert [item['step'] for item in result['history']]==[1,2,4,6]


def test_readiness_training_updates_native_weights_and_scores_public_data_only():
    from mentra.data.readiness import make_readiness_lesson
    from mentra.training.readiness import ReadinessOptions,train_readiness
    torch.set_num_threads(1)
    lesson=make_readiness_lesson()
    run=train_readiness(lesson,ReadinessOptions(seed=7,max_steps=3,batch_size=4,
                                                 check_interval=1,d_model=16,n_layers=1,n_heads=2))
    assert run.training['loop_iterations']==3
    assert run.training['optimizer_steps_applied']==3
    assert run.training['changed_parameter_tensors']>0
    assert run.training['initial_weights_sha256']!=run.training['final_weights_sha256']
    assert run.training['first_answer_loss']>0 and run.training['final_answer_loss']>0
    assert run.training['answer_tokens_trained']>0
    assert run.training['history'], 'public validation must be scored during training'
    taught={row.prompt for row in lesson.train}
    exam={row.prompt for row in lesson.exam}
    assert all(row.prompt in taught for row in run.taught)
    assert not exam&{row.prompt for row in run.taught}, 'the examination must never be taught'


def test_readiness_control_modes_report_their_own_kind_of_failure():
    from mentra.data.readiness import make_readiness_lesson,readiness_oracle
    from mentra.training.readiness import ReadinessOptions,train_readiness
    torch.set_num_threads(1)
    lesson=make_readiness_lesson()
    options=dict(seed=7,max_steps=3,batch_size=4,check_interval=1,
                 d_model=16,n_layers=1,n_heads=2)
    frozen=train_readiness(lesson,ReadinessOptions(mode='no_update',**options))
    assert frozen.training['changed_parameter_tensors']==0
    assert frozen.training['optimizer_steps_applied']==0
    assert frozen.training['loop_iterations']==3
    assert frozen.training['initial_weights_sha256']==frozen.training['final_weights_sha256']
    untrained=train_readiness(lesson,ReadinessOptions(mode='untrained',**options))
    assert untrained.training['optimizer_steps_applied']==0
    assert untrained.training['loop_iterations']==0
    assert untrained.training['first_answer_loss'] is None
    noisy=train_readiness(lesson,ReadinessOptions(mode='shuffled_labels',**options))
    assert any(row.answer!=readiness_oracle(row.prompt) for row in noisy.taught)
    with pytest.raises(ValueError,match='unknown readiness mode'):
        train_readiness(lesson,ReadinessOptions(mode='invented',**options))
