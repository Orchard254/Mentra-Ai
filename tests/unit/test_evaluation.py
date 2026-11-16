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


def test_category_gate_holds_every_category_to_items_threshold_and_control():
    from mentra.evaluation.metrics import wilson_interval
    from mentra.evaluation.operations import category_gate
    low, high = wilson_interval(120, 128)
    assert 0.0 < low < 120 / 128 < high < 1.0
    high_low, high_high = wilson_interval(128, 128)
    assert high_low > 0.95 and high_high == 1.0
    empty = wilson_interval(0, 0)
    assert empty == (0.0, 1.0)
    # One thin category (or one below 0.95) fails the whole gate.
    result = category_gate({'code:Q': {'correct': 128, 'total': 128},
                             'code:R': {'correct': 120, 'total': 128}},
                            threshold=0.95, min_items=128, control={'code:Q': .25, 'code:R': .25})
    assert result['passed'] is False
    assert result['failed_categories'] == ['code:R']
    assert result['categories']['code:R']['ci95'][0] < 0.95
    # A control that is not beaten fails the category.
    failed_control = category_gate({'code:Q': {'correct': 120, 'total': 160}},
                                   threshold=0.70, min_items=128, control={'code:Q': .76})
    assert failed_control['passed'] is False
    assert failed_control['categories']['code:Q']['beats_control'] is False
    # A too-thin category fails even at 100% accuracy.
    thin = category_gate({'code:Q': {'correct': 127, 'total': 127}},
                         threshold=0.95, min_items=128)
    assert thin['passed'] is False
    assert thin['categories']['code:Q']['meets_min_items'] is False
    # A pass requires every category to hold all conditions.
    good = category_gate({'code:Q': {'correct': 156, 'total': 160},
                          'code:R': {'correct': 158, 'total': 160}},
                         threshold=0.95, min_items=128,
                         control={'code:Q': .25, 'code:R': .25})
    assert good['passed'] is True
    assert good['failed_categories'] == []


def test_wilson_interval_accepts_only_valid_counts_and_confidence():
    from mentra.evaluation.metrics import wilson_interval
    with pytest.raises(ValueError):
        wilson_interval(129, 128)
    with pytest.raises(ValueError):
        wilson_interval(-1, 128)
    with pytest.raises(ValueError):
        wilson_interval(128, 128, confidence=0.123)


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

def test_length6_copy_answer_terminates_with_lesson_aware_budget():
    from types import SimpleNamespace
    from mentra.data.foundations import Row
    from mentra.evaluation.operations import score_operations

    class Copy6Model(torch.nn.Module):
        """Emits each record's COPY operand back, then a newline."""
        cfg = SimpleNamespace(context_size=32)

        def forward(self, tokens):
            logits = torch.full((*tokens.shape, 256), -100.)
            for i in range(tokens.shape[0]):
                row = tokens[i].tolist()
                end = row.index(ord('=')) + 1
                seq = bytes(row[:end]).decode()[len('COPY '):-1]
                emitted = tokens.shape[1] - end
                nxt = seq[emitted] if emitted < len(seq) else '\n'
                logits[i, -1, ord(nxt)] = 100.
            return logits, None

    records = (Row('COPY ABCDEF=', 'ABCDEF'), Row('COPY ZYXWVU=', 'ZYXWVU'))
    score = score_operations(Copy6Model(), records)  # auto: 6 + 1 = 7 bytes
    assert score['termination_rate'] == 1.0
    assert score['accuracy'] == 1.0
    # An explicit, sufficient budget behaves the same.
    score = score_operations(Copy6Model(), records, max_bytes=7)
    assert score['termination_rate'] == 1.0 and score['accuracy'] == 1.0


def test_explicit_too_short_budget_fails_closed_rather_than_making_the_copier_look_unable():
    from types import SimpleNamespace
    from mentra.data.foundations import Row
    from mentra.evaluation.operations import score_operations

    class Copy6Model(torch.nn.Module):
        cfg = SimpleNamespace(context_size=32)

        def forward(self, tokens):
            logits = torch.full((*tokens.shape, 256), -100.)
            for i in range(tokens.shape[0]):
                row = tokens[i].tolist()
                end = row.index(ord('=')) + 1
                seq = bytes(row[:end]).decode()[len('COPY '):-1]
                emitted = tokens.shape[1] - end
                nxt = seq[emitted] if emitted < len(seq) else '\n'
                logits[i, -1, ord(nxt)] = 100.
            return logits, None

    record = (Row('COPY ABCDEF=', 'ABCDEF'),)
    # 6-byte answer + newline needs 7; 6 is too short, 5 was the old silent default.
    for too_short in (5, 6):
        with pytest.raises(ValueError, match='max_bytes'):
            score_operations(Copy6Model(), record, max_bytes=too_short)


def test_auto_budget_scales_with_the_records_longest_answer():
    from types import SimpleNamespace
    from mentra.data.foundations import Row
    from mentra.evaluation.operations import score_operations

    class SameAnswerModel(torch.nn.Module):
        cfg = SimpleNamespace(context_size=32)

        def forward(self, tokens):
            logits = torch.full((*tokens.shape, 256), -100.)
            for i in range(tokens.shape[0]):
                row = tokens[i].tolist()
                end = row.index(ord('=')) + 1
                seq = bytes(row[:end]).decode()[len('COPY '):-1]
                emitted = tokens.shape[1] - end
                nxt = seq[emitted] if emitted < len(seq) else '\n'
                logits[i, -1, ord(nxt)] = 100.
            return logits, None

    # A mixed batch forces the longest answer + newline as the shared budget;
    # both rows must terminate (a 1-byte row would terminate with budget 2, but
    # the batch asks for one bounded lesson budget).
    records = (Row('COPY A=', 'A'), Row('COPY ABCDEF=', 'ABCDEF'))
    score = score_operations(SameAnswerModel(), records)
    assert score['termination_rate'] == 1.0 and score['accuracy'] == 1.0


def test_adaptive_probe_catalog_is_hash_pinned_sealed_and_unseen(tmp_path):
    import hashlib
    import json
    from mentra.evaluation.academy import load_adaptive_probes

    rows = [{
        "id": "transfer-1", "prompt": "Novel sequence: A B C. Next?",
        "answer": "D", "choices": ["D", "X"], "split": "examination",
        "probe_type": "transfer", "concept_id": "sequence", "category": "successor",
        "family": "heldout-sequence-family", "template_family": "heldout-successor-template",
    }]
    path = tmp_path / "probes.jsonl"
    raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    path.write_bytes(raw)
    tokenizer = SimpleNamespace(vocabulary=[b"", b"", b"", b""])
    train = [{"split": "train", "text": "Teaching examples about symbols.", "family": "train-family", "template_family": "train-template"}]
    loaded = load_adaptive_probes(
        path, hashlib.sha256(raw).hexdigest(), train, tokenizer,
        probe_type="transfer", concept_ids=("sequence",),
    )
    assert loaded == rows
    with pytest.raises(ValueError, match="checksum"):
        load_adaptive_probes(
            path, "0" * 64, train, tokenizer,
            probe_type="transfer", concept_ids=("sequence",),
        )
    with pytest.raises(ValueError, match="outside the preregistered"):
        load_adaptive_probes(
            path, hashlib.sha256(raw).hexdigest(), train, tokenizer,
            probe_type="retention", concept_ids=("sequence",),
        )


def test_first_answer_extracts_full_multi_token_answer_component():
    from mentra.evaluation.academy import first_answer

    assert first_answer('Worked answer: 1 9 9') == '1 9 9'
    assert first_answer('Answer: 2 4') == '2 4'
    assert first_answer('1 9 9\nQuestion: next') == '1 9 9'
    assert first_answer('a') == 'a'


def test_evaluate_probes_separates_component_exact_and_likelihood_margin(monkeypatch):
    from mentra.evaluation.academy import evaluate_probes

    expected = '1 9 9'
    probe = {
        'id': 'p1', 'prompt': 'Question: Repeat after me: 1 9 9\nWorked answer:',
        'answer': expected, 'choices': [expected, '2 9 9', '1 8 9', '1 9 8'],
        'split': 'examination', 'probe_type': 'transfer', 'concept_id': 'numbers-sequence',
        'category': 'exact_echo', 'family': 'sealed', 'template_family': 'sealed-template',
    }
    monkeypatch.setattr(
        'mentra.evaluation.academy.sample',
        lambda model, tokenizer, prompt, **kwargs: {'continuation': 'Worked answer: 1 9 9'},
    )
    monkeypatch.setattr(
        'mentra.evaluation.academy.completion_log_probability',
        lambda model, tokenizer, prompt, answer: 0.0 if answer == expected else -3.0,
    )
    class FakeModel:
        training = False

        def eval(self):
            self.training = False

        def train(self, mode):
            self.training = bool(mode)

    report = evaluate_probes(FakeModel(), object(), [probe], 'a' * 64, max_new_tokens=8)
    item = report['items'][0]
    assert item['correct'] is True
    assert item['full_response_exact'] is False  # raw continuation had format boilerplate
    assert item['choice_correct'] is True
    assert item['correct_answer_logp_margin'] == 3.0
    assert report['first_answer_accuracy'] == 1.0
    assert report['full_response_exact_accuracy'] == 0.0
    assert report['mean_correct_answer_logp_margin'] == 3.0


def test_transfer_gate_checks_every_category_and_minimum_coverage():
    from mentra.evaluation.academy import score_transfer_report

    report = {
        "probe_type": "transfer",
        "probe_sha256": "a" * 64,
        "items": [
            {"id": "a", "concept_id": "sequence", "category": "successor", "correct": True, "full_response_exact": True},
            {"id": "b", "concept_id": "sequence", "category": "successor", "correct": True, "full_response_exact": True},
            {"id": "c", "concept_id": "sequence", "category": "predecessor", "correct": False, "full_response_exact": False},
            {"id": "d", "concept_id": "sequence", "category": "predecessor", "correct": True, "full_response_exact": True},
        ],
    }
    result = score_transfer_report(report, minimum_accuracy=0.75, minimum_items_per_category=2)
    assert result["passed"] is False
    assert result["categories"]["sequence:successor"]["passed"] is True
    assert result["categories"]["sequence:predecessor"]["passed"] is False
    thin = score_transfer_report(
        {"probe_type": "transfer", "probe_sha256": "a" * 64, "items": [{"id": "a", "concept_id": "sequence", "category": "one", "correct": True, "full_response_exact": True}]},
        minimum_accuracy=1.0, minimum_items_per_category=2,
    )
    assert thin["passed"] is False


def test_retention_counts_only_skills_the_parent_previously_demonstrated():
    from mentra.evaluation.academy import compare_retention_reports

    parent = {
        "probe_type": "retention", "probe_sha256": "b" * 64,
        "items": [
            {"id": "a", "concept_id": "copying", "category": "copy", "correct": True, "full_response_exact": True},
            {"id": "b", "concept_id": "copying", "category": "copy", "correct": True, "full_response_exact": True},
            {"id": "c", "concept_id": "copying", "category": "copy", "correct": False, "full_response_exact": False},
        ],
    }
    candidate = {
        "probe_type": "retention", "probe_sha256": "b" * 64,
        "items": [
            {"id": "a", "concept_id": "copying", "category": "copy", "correct": True, "full_response_exact": True},
            {"id": "b", "concept_id": "copying", "category": "copy", "correct": False, "full_response_exact": False},
            {"id": "c", "concept_id": "copying", "category": "copy", "correct": False, "full_response_exact": False},
        ],
    }
    result = compare_retention_reports(
        parent, candidate, minimum_accuracy=0.95, minimum_items_per_category=2,
    )
    assert result["baseline_mastered_items"] == 2
    assert result["retained_items"] == 1
    assert result["regressed_ids"] == ["b"]
    assert result["passed"] is False

    unlearned = compare_retention_reports(
        {"probe_type": "retention", "probe_sha256": "b" * 64, "items": [{"id": "x", "concept_id": "copying", "category": "copy", "correct": False, "full_response_exact": False}]},
        {"probe_type": "retention", "probe_sha256": "b" * 64, "items": [{"id": "x", "concept_id": "copying", "category": "copy", "correct": False, "full_response_exact": False}]},
        minimum_accuracy=0.95, minimum_items_per_category=1,
    )
    assert unlearned["status"] == "not_previously_mastered"
    assert unlearned["passed"] is None


def test_retention_requires_exact_same_probe_ids_in_parent_and_candidate():
    from mentra.evaluation.academy import compare_retention_reports

    with pytest.raises(ValueError, match="exact same"):
        compare_retention_reports(
            {"probe_type": "retention", "probe_sha256": "b" * 64, "items": [{"id": "a", "concept_id": "copying", "correct": True, "category": "x"}]},
            {"probe_type": "retention", "probe_sha256": "b" * 64, "items": [{"id": "b", "concept_id": "copying", "correct": True, "category": "x"}]},
            minimum_accuracy=0.95, minimum_items_per_category=1,
        )
