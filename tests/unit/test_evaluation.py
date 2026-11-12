"""Unit gate: evaluation is read-only and returns measured coverage."""
import torch
import pytest
from mentra.modeling.transformer import MentraLM, ModelConfig
from mentra.evaluation.metrics import evaluate


def test_independent_metrics_do_not_update_student_weights():
    model = MentraLM(ModelConfig(context_size=8, n_layers=1, n_heads=2, d_model=16))
    before = model.token_embedding.weight.detach().clone()
    observed = evaluate(model, torch.randint(0, 256, (32,)), windows=3)
    assert observed["evaluated_tokens"] >= 8
    assert observed["windows"] > 0
    assert torch.equal(before, model.token_embedding.weight.detach())
from types import SimpleNamespace

from mentra.data.corpus import Exercise
from mentra.evaluation import metrics


class LetterAnswerModel(torch.nn.Module):
    """Fake neural interface for testing deterministic byte-by-byte decoding."""
    def __init__(self, question: str, answer: str):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.cfg = SimpleNamespace(context_size=256)
        self.prefix_length = len(f"Exercise: {question}\nAnswer: ".encode("utf-8"))
        self.answer = (answer + "\n").encode("utf-8")

    def forward(self, tokens):
        step = tokens.shape[1] - self.prefix_length
        value = self.answer[min(step, len(self.answer) - 1)]
        logits = torch.full((1, tokens.shape[1], 256), -100.0, device=tokens.device)
        logits[:, -1, value] = 100.0
        return logits, None


def test_academy_native_answers_use_greedy_decoding_and_newline():
    question = "Which letter comes after p?"
    model = LetterAnswerModel(question, "q")
    model.train(True)
    assert metrics.answer_exercise(model, question) == "q"
    assert model.training


def test_academy_exam_scoring_is_exact_and_development_only(monkeypatch):
    def exercise(idx, answer):
        return Exercise(idx, "K0", "case_conversion", "validation",
                        "validation", idx, answer, None)

    exercises = (exercise("one", "b"), exercise("two", "A"))
    outputs = {"one": "b", "two": "a"}
    monkeypatch.setattr(metrics, "answer_exercise",
                        lambda model, question, max_answer_bytes: outputs[question])
    model = LetterAnswerModel("one", "b")
    score = metrics.evaluate_exercises(model, exercises)
    assert score["correct"] == 1
    assert score["total"] == 2
    assert score["accuracy"] == .5
    assert score["failed_ids"] == ["two"]
    assert "not_sealed" in score["status"]
    with pytest.raises(ValueError, match="only diagnostic or validation"):
        metrics.evaluate_exercises(model, (Exercise("id", "K0", "case_conversion",
                                                   "train", "worked", "one", "b", None),))


def test_academy_truncated_answer_is_not_silently_accepted():
    question = "Which letter comes after p?"
    model = LetterAnswerModel(question, "q")
    assert metrics.answer_exercise(model, question, max_answer_bytes=1) == ""


def test_foundation_decoding_requires_exact_answer_and_stop():
    from mentra.data.foundations import Row
    from mentra.evaluation.operations import score_operations, qualifies
    class ResponseModel(torch.nn.Module):
        cfg = SimpleNamespace(context_size=32)
        def __init__(self, answer):
            super().__init__()
            self.answer = answer
        def forward(self, tokens):
            index = min(tokens.shape[1] - len('START='), len(self.answer) - 1)
            logits = torch.full((*tokens.shape, 256), -100.)
            logits[:, -1, self.answer[index]] = 100.
            return logits, None
    records = (Row('START=', 'A'),)
    assert score_operations(ResponseModel(b'A\n'), records)['accuracy'] == 1
    assert score_operations(ResponseModel(b'A'), records)['accuracy'] == 0
    assert score_operations(ResponseModel(b'a\n'), records)['accuracy'] == 0
    score = {'accuracy': .96, 'per_answer': {'0': {'correct': 100, 'total': 100},
                                          '1': {'correct': 92, 'total': 100}}}
    assert not qualifies('same', score)


def test_scaffold_binary_gate_rejects_hidden_minority_class_failure():
    from mentra.evaluation.operations import qualifies
    score={'accuracy':.96,'per_answer':{'1':{'correct':9,'total':10},'0':{'correct':87,'total':90}}}
    for stage in ('symbol','position1','position2','position3','combine','same'):
        assert not qualifies(stage,score)


def test_named_required_metrics_expose_every_gate_component():
    from mentra.evaluation.operations import required_accuracies,required_metric_values
    score={'accuracy':.96,'per_answer':{'1':{'correct':9,'total':10},'0':{'correct':87,'total':90}},
           'comparison_lengths':[3],'negative_positions':{
               '3:'+name:{'correct':95,'total':100}
               for name in ('first','middle','last','all')}}
    named=required_metric_values('same',score)
    assert named['accuracy']==.96
    assert named['class:1']==.9
    assert named['cohort:3:first']==.95
    assert set(named)=={'accuracy','class:0','class:1','cohort:3:first','cohort:3:middle',
                         'cohort:3:last','cohort:3:all'}
    assert list(required_accuracies('same',score))==list(named.values())
    routing=required_metric_values('routing',{'accuracy':.96,
                                               'per_answer':{'1':{'correct':9,'total':10},
                                                             '0':{'correct':87,'total':90}}})
    assert set(routing)=={'accuracy','class:0','class:1'}

def test_selection_considers_minority_classes_groups_and_retained_skills():
    from mentra.evaluation.operations import selection_key,qualifies
    def score(accuracy,minority,first):
        return dict(accuracy=accuracy,per_answer={'0':{'correct':int(minority*100),'total':100},
                    '1':{'correct':100,'total':100}},comparison_lengths=[3],negative_positions={
                    '3:'+name:{'correct':int((first if name=='first' else .98)*100),'total':100}
                    for name in ('first','middle','last','all')})
    misleading=score(.99,.99,.50);robust=score(.96,.96,.96)
    assert selection_key('same',robust,{},2.)>selection_key('same',misleading,{},.01)
    assert not qualifies('same',misleading) and qualifies('same',robust)
    assert selection_key('same',robust,{'symbol':score(.99,.50,1.)},.01)[0]==.5
    assert selection_key('same',robust,{},.1)>selection_key('same',robust,{},.2)
    missing=score(.99,.99,.99);missing['negative_positions'].pop('3:first')
    assert not qualifies('same',missing)
    assert selection_key('same',missing,{},.01)[0]==0


def test_native_response_scoring_reports_first_position_failure():
    from mentra.evaluation.operations import score_operations,qualifies
    from mentra.data.foundations import Row
    # Constant zero fails identical class even with every negative group correct.
    class Zero(torch.nn.Module):
        cfg=SimpleNamespace(context_size=32)
        def forward(self,tokens):
            logits=torch.full((*tokens.shape,256),-100.)
            value=10 if int(tokens[0,-1])==ord('0') else ord('0')
            logits[:,-1,value]=100.
            return logits,None
    rows=tuple(Row('SAME '+body+'=',answer) for body,answer in
               [('ABC ABC','1'),('ABC DBC','0'),('ABC ADC','0'),('ABC ABD','0'),('ABC DEF','0')])
    result=score_operations(Zero(),rows)
    assert result['negative_positions']['3:first']=={'correct':1,'total':1}
    assert result['comparison_lengths']==[3]
    assert not qualifies('same',result)


def test_position_selection_requires_off_target_and_distractor_contexts():
    from mentra.evaluation.operations import qualifies,selection_key
    score={'accuracy':.99,'per_answer':{c:{'correct':99,'total':100} for c in ('0','1')},
           'position_contexts':{name:{'correct':99,'total':100} for name in (
               'identical_positive','off_target_positive','target_only_negative','target_with_other_negative')}}
    assert qualifies('position1',score)
    score['position_contexts']['off_target_positive']['correct']=50
    assert not qualifies('position1',score)
    assert selection_key('position1',score,{},.1)[0]==.5
    score['position_contexts'].pop('off_target_positive')
    assert selection_key('position1',score,{},.1)[0]==0
    from mentra.evaluation.operations import require_coverage
    with pytest.raises(ValueError,match='coverage'):
        require_coverage('position1',score)


def test_readiness_verdict_separates_failed_memorised_and_learned_runs():
    from mentra.evaluation.readiness import readiness_verdict
    good={'accuracy':1.0,'total':10,'terminated':10,'termination_rate':1.0}
    wrong={'accuracy':0.0,'total':10,'terminated':10,'termination_rate':1.0}
    training={'optimizer_steps_applied':100,'loop_iterations':100,'changed_parameter_tensors':28,
              'first_answer_loss':5.5,'final_answer_loss':0.01}
    learned=readiness_verdict(training=training,teaching=good,teaching_oracle=good,
                               exam=good,baseline_accuracy=.1)
    assert learned['state']=='learned_mapping'
    assert learned['reasons']==[]
    memorised=readiness_verdict(training=training,teaching=good,teaching_oracle=good,
                                 exam=wrong,baseline_accuracy=.1)
    assert memorised['state']=='memorized_only'
    assert 'held_out_exam_failed' in memorised['reasons']
    failed=readiness_verdict(training={'optimizer_steps_applied':0,'loop_iterations':0,
                                        'changed_parameter_tensors':0,
                                        'first_answer_loss':None,'final_answer_loss':None},
                              teaching=wrong,teaching_oracle=wrong,exam=wrong,baseline_accuracy=.1)
    assert failed['state']=='failed_training'
    assert 'no_parameter_change' in failed['reasons']


def test_readiness_verdict_fails_closed_when_termination_or_control_is_missing():
    from mentra.evaluation.readiness import readiness_verdict
    training={'optimizer_steps_applied':100,'loop_iterations':100,'changed_parameter_tensors':28,
              'first_answer_loss':5.5,'final_answer_loss':0.01}
    unterminated={'accuracy':1.0,'total':10}
    partial=readiness_verdict(training=training,teaching=unterminated,
                               teaching_oracle=unterminated,exam=unterminated,
                               baseline_accuracy=.1)
    assert partial['state']=='failed_training'
    assert 'answers_not_terminated' in partial['reasons']
    scored={'accuracy':1.0,'total':10,'terminated':10,'termination_rate':1.0}
    constant=readiness_verdict(training=training,teaching=scored,teaching_oracle=scored,
                                exam=scored,baseline_accuracy=1.0)
    assert constant['state']=='memorized_only'
    assert 'constant_label_control_not_beaten' in constant['reasons']


def test_constant_label_control_is_the_best_single_answer():
    from mentra.data.foundations import Row
    from mentra.evaluation.readiness import constant_label_accuracy
    rows=(Row('NEXT A=','B'),Row('NEXT C=','B'),Row('NEXT D=','E'))
    assert constant_label_accuracy(rows)==pytest.approx(2/3)
    with pytest.raises(ValueError,match='no readiness records'):
        constant_label_accuracy(())


def test_readiness_verdict_cannot_claim_learning_without_steps_or_correct_answers():
    from mentra.evaluation.readiness import readiness_verdict
    good={'accuracy':1.0,'total':10,'terminated':10,'termination_rate':1.0}
    wrong={'accuracy':0.0,'total':10,'terminated':10,'termination_rate':1.0}
    # No optimizer step applied at all, everything else perfect: never "learned".
    no_steps=readiness_verdict(training={'optimizer_steps_applied':0,'loop_iterations':100,
                                          'changed_parameter_tensors':28,
                                          'first_answer_loss':5.5,'final_answer_loss':0.01},
                                teaching=good,teaching_oracle=good,exam=good,baseline_accuracy=.1)
    assert no_steps['state']=='failed_training'
    assert 'no_optimizer_step_applied' in no_steps['reasons']
    # A run that iterated but never applied an update also cannot be "learned".
    no_update=readiness_verdict(training={'optimizer_steps_applied':0,'loop_iterations':400,
                                           'changed_parameter_tensors':0,
                                           'first_answer_loss':5.5,'final_answer_loss':5.6},
                                 teaching=good,teaching_oracle=good,exam=good,baseline_accuracy=.1)
    assert no_update['state']=='failed_training'
    # Taught answers that disagree with the oracle: memorised, never "learned".
    wrong_answers=readiness_verdict(training={'optimizer_steps_applied':100,'loop_iterations':100,
                                               'changed_parameter_tensors':28,
                                               'first_answer_loss':5.5,'final_answer_loss':0.01},
                                     teaching=good,teaching_oracle=wrong,exam=good,
                                     baseline_accuracy=.1)
    assert wrong_answers['state']=='memorized_only'
    assert 'taught_answers_disagree_with_oracle' in wrong_answers['reasons']


def test_failure_diagnosis_names_the_cause_and_refuses_a_missing_measurement():
    from mentra.evaluation.diagnosis import classify_failure
    good={'accuracy':1.0,'qualifies':True,'failing_metrics':{}}
    def verdict(**kwargs):
        base={'training_worked':True,'taught':good,'held_out':good,
              'accepted_skills':['same'],'retention_drops':(
                  {'skill':'same','before':.99,'after':.99,'established':True},)}
        base.update(kwargs)
        return classify_failure(**base)
    assert verdict()['state']=='passed'
    assert verdict(training_worked=False)['state']=='failed_training'
    # A run with no training evidence is a gap in the record, not a cause.
    unknown=verdict(training_worked=None)
    assert unknown['state']=='training_not_measured'
    assert 'training_not_measured' in unknown['reasons']
    # Aggregate accuracy can look perfect while a required hard category fails.
    hard={'accuracy':.99,'qualifies':False,'failing_metrics':{'cohort:3:first':.9375}}
    memorised=verdict(held_out=hard)
    assert memorised['state']=='memorized_without_generalization'
    assert 'unseen_items_not_generalized' in memorised['reasons']
    # A skill the parent never mastered cannot be reported as forgotten.
    unestablished=verdict(accepted_skills=['position2'],
                           retention_drops=({'skill':'position2','before':.81,'after':.65,
                                             'established':False},))
    assert unestablished['state']=='passed'
    assert unestablished['never_established_skills'][0]['skill']=='position2'
    # A mastered skill that regressed is forgetting.
    forgotten=verdict(retention_drops=({'skill':'same','before':.99,'after':.83,
                                         'established':True},))
    assert forgotten['state']=='forgetting'
    assert forgotten['regressed_skills'][0]['skill']=='same'
    # Fail closed: a missing split is never a pass.
    assert verdict(held_out={})['state']!='passed'
    assert 'missing_measurement' in verdict(held_out={})['reasons']
    assert verdict(taught={})['state']=='teaching_not_reproduced'
    # Without retention evidence the attempt cannot be called reusable.
    unmeasured=verdict(retention_measured=False)
    assert unmeasured['state']=='retention_not_measured'
    assert 'retention_not_measured' in unmeasured['reasons']


def test_failure_diagnosis_never_passes_without_a_declared_skill_inventory():
    """Issue #77: an omitted inventory is not an inventory of zero."""
    from mentra.evaluation.diagnosis import classify_failure
    good={'accuracy':1.0,'qualifies':True,'failing_metrics':{}}
    base={'training_worked':True,'taught':good,'held_out':good}
    # No inventory at all: the attempt cannot be judged reusable.
    omitted=classify_failure(**base)
    assert omitted['state']=='retention_not_measured'
    assert omitted['state']!='passed'
    assert 'accepted_skill_inventory_missing' in omitted['reasons']
    assert omitted['checks']['accepted_skill_inventory_provided'] is False
    # An explicit count of zero is a first-skill attempt and is accepted.
    first_skill=classify_failure(**base,accepted_skill_count=0,retention_drops=())
    assert first_skill['state']=='passed'
    assert first_skill['accepted_skill_inventory']['count']==0
    # A count that does not match the evidence is refused.
    mismatched=classify_failure(**base,accepted_skill_count=2,
                                 retention_drops=({'skill':'same','before':.99,'after':.99,
                                                   'established':True},))
    assert mismatched['state']=='retention_not_measured'
    assert mismatched['state']!='passed'
    assert 'retention_coverage_mismatch' in mismatched['reasons']
    # A duplicated inventory entry is refused.
    duplicated=classify_failure(**base,accepted_skills=['same','same'])
    assert duplicated['state']=='retention_not_measured'
    assert 'accepted_skill_inventory_has_duplicates' in duplicated['reasons']


def test_failure_diagnosis_refuses_incomplete_or_contradictory_retention_rows():
    """Issue #77: missing, duplicated and unmarked rows never produce a pass."""
    from mentra.evaluation.diagnosis import classify_failure
    good={'accuracy':1.0,'qualifies':True,'failing_metrics':{}}
    base={'training_worked':True,'taught':good,'held_out':good,
          'accepted_skills':['same','combine']}
    rows=({'skill':'same','before':.99,'after':.99,'established':True},
          {'skill':'combine','before':1.0,'after':1.0,'established':True})
    assert classify_failure(**base,retention_drops=rows)['state']=='passed'
    # A missing row: the inventory is not covered.
    missing=classify_failure(**base,retention_drops=rows[:1])
    assert missing['state']=='retention_not_measured'
    assert missing['state']!='passed'
    assert 'missing_retention_record' in missing['reasons']
    # A duplicated row: one skill is measured twice and another not at all.
    duplicated=classify_failure(**base,retention_drops=(rows[0],rows[0],rows[1]))
    assert duplicated['state']=='retention_not_measured'
    assert duplicated['state']!='passed'
    assert 'duplicate_retention_record' in duplicated['reasons']
    # A row for a skill outside the inventory: the inventory is not what it claims.
    unexpected=classify_failure(**base,retention_drops=rows+(
        {'skill':'position2','before':.8,'after':.8,'established':True},))
    assert unexpected['state']=='retention_not_measured'
    assert 'unexpected_retention_record' in unexpected['reasons']
    # A row that does not state mastery cannot be used at all.
    unmarked=classify_failure(**base,retention_drops=(
        {'skill':'same','before':.99,'after':.99},
        {'skill':'combine','before':1.0,'after':1.0,'established':True}))
    assert unmarked['state']=='retention_not_measured'
    assert 'invalid_retention_record' in unmarked['reasons']
    # A historical, never-accepted skill cannot be smuggled into the records.
    smuggled=classify_failure(**base,retention_drops=(
        {'skill':'same','before':.99,'after':.99,'established':True},
        {'skill':'combine','before':1.0,'after':1.0,'established':True},
        {'skill':'position2','before':.8,'after':.7,'established':True}),
        historical_skills=['position2'])
    assert smuggled['state']=='retention_not_measured'
    assert 'unexpected_retention_record' in smuggled['reasons']


def test_failure_diagnosis_separates_never_mastered_history_from_the_inventory():
    """Issue #77: a never-mastered skill is reported, never counted as forgotten."""
    from mentra.evaluation.diagnosis import classify_failure
    good={'accuracy':1.0,'qualifies':True,'failing_metrics':{}}
    verdict=classify_failure(training_worked=True,taught=good,held_out=good,
                              accepted_skills=['same'],
                              retention_drops=({'skill':'same','before':.99,'after':.99,
                                                'established':True},),
                              historical_skills=[{'skill':'position2',
                                                  'established_at_lineage_root':False}])
    assert verdict['state']=='passed'
    assert verdict['regressed_skills']==[]
    assert verdict['historical_skills'][0]['skill']=='position2'
    assert verdict['accepted_skill_inventory']['skills']==['same']


def test_readiness_verdict_refuses_an_unterminated_or_unverified_run():
    """Issue #77: a false pass must be impossible through termination or the oracle."""
    from mentra.evaluation.readiness import readiness_verdict
    good={'accuracy':1.0,'total':10,'terminated':10,'termination_rate':1.0}
    training={'optimizer_steps_applied':100,'loop_iterations':100,'changed_parameter_tensors':28,
              'first_answer_loss':5.5,'final_answer_loss':0.01}
    # Correct answers that never terminate are not a pass.
    unterminated={'accuracy':1.0,'total':10,'terminated':9,'termination_rate':.9}
    cut=readiness_verdict(training=training,teaching=unterminated,
                           teaching_oracle=unterminated,exam=unterminated,
                           baseline_accuracy=.1)
    assert cut['state']!='learned_mapping'
    assert 'teaching_examples_not_reproduced' in cut['reasons']
    assert 'answers_not_terminated' in cut['reasons']
    # A taught answer that disagrees with the oracle is not a pass.
    wrong={'accuracy':0.0,'total':10,'terminated':10,'termination_rate':1.0}
    mismatch=readiness_verdict(training=training,teaching=good,teaching_oracle=wrong,
                               exam=good,baseline_accuracy=.1)
    assert mismatch['state']!='learned_mapping'
    assert 'taught_answers_disagree_with_oracle' in mismatch['reasons']
    # An answer key that could not be independently recomputed is not a pass.
    unverified=readiness_verdict(training=training,teaching=good,teaching_oracle=good,
                                 exam=good,baseline_accuracy=.1,
                                 teaching_oracle_verified=False)
    assert unverified['state']!='learned_mapping'
    assert 'teaching_answer_key_not_independently_verified' in unverified['reasons']
    assert unverified['fully_verified'] is False
    # The same evidence with a verified key is a pass.
    verified=readiness_verdict(training=training,teaching=good,teaching_oracle=good,
                               exam=good,baseline_accuracy=.1)
    assert verified['state']=='learned_mapping'
    assert verified['fully_verified'] is True


def test_readiness_verdict_reports_a_missing_loss_history_as_unverified():
    from mentra.evaluation.readiness import readiness_verdict
    good={'accuracy':1.0,'total':10,'terminated':10,'termination_rate':1.0}
    training={'optimizer_steps_applied':100,'loop_iterations':100,'changed_parameter_tensors':28,
              'first_answer_loss':None,'final_answer_loss':None}
    unverifiable=readiness_verdict(training=training,teaching=good,teaching_oracle=good,
                                   exam=good,baseline_accuracy=.1,loss_evidence_available=False)
    assert unverifiable['state']=='learned_mapping'
    assert unverifiable['checks']['answer_loss_decreased'] is None
    assert 'answer_loss_not_verifiable' in unverifiable['reasons']
    assert unverifiable['fully_verified'] is False
    verified=readiness_verdict(training={'optimizer_steps_applied':100,'loop_iterations':100,
                                          'changed_parameter_tensors':28,
                                          'first_answer_loss':5.5,'final_answer_loss':0.01},
                                teaching=good,teaching_oracle=good,exam=good,baseline_accuracy=.1)
    assert verified['state']=='learned_mapping'
    assert verified['fully_verified'] is True
