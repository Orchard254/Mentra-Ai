import hashlib
from dataclasses import replace

import pytest

from mentra.artifacts.language import load
from mentra.curriculum.planner import accepted, register_root
from mentra.training.continuation import continue_lesson
from mentra.training.language import LanguageOptions, train


def test_new_lesson_same_weights_quota_recovery_and_rollback(trained_language, tmp_path):
    docs, tokenizer, root = trained_language
    ledger = tmp_path / 'ledger'
    parent = register_root(root['checkpoint'], ledger)
    options = LanguageOptions(profile='smoke', stages=('sentences',), lesson_id='V2/sentences-001',
                              total_steps=4, eval_every=2, sequence_length=16)
    child_report = continue_lesson(docs, tokenizer, tmp_path / 'child', options, ledger)
    child = load(child_report['checkpoint'])
    assert child['initial_weights_sha256'] == parent['weights_sha256']
    assert child['weights_sha256'] != parent['weights_sha256']
    assert child['parent']['sha256'] == parent['checkpoint_sha256']
    assert child['tokens'] == root['tokens'] + 64
    assert child['replay_presented'] == 64 * 15 // 100
    assert child['new_presented'] + child['replay_presented'] == 64
    assert child_report['retention_before'].keys() == child_report['retention_after'].keys()
    recovery_options = LanguageOptions(**load(tmp_path / 'child/step-00000002.pt')['protocol'])
    recovered = train(docs, tokenizer, tmp_path / 'recovered', recovery_options,
                      resume_from=tmp_path / 'child/step-00000002.pt')
    assert recovered['weights_sha256'] == child['weights_sha256']
    if child_report['rollback']:
        assert accepted(ledger)['digest'] == parent['digest']
        assert child_report['decision']['reasons']
    assert child_report['sample_before']['source'] == 'unedited native V2 model output'


def test_wrong_parent_and_changed_old_sources_fail(trained_language, tmp_path):
    docs, tokenizer, root = trained_language
    ledger = tmp_path / 'ledger'
    register_root(root['checkpoint'], ledger)
    opts = LanguageOptions(profile='smoke', sequence_length=16, total_steps=2, eval_every=2,
                           lesson_id='V2/sentences-001', stages=('sentences',))
    with pytest.raises(ValueError, match='different lesson ID'):
        continue_lesson(docs, tokenizer, tmp_path / 'bad', replace(opts, lesson_id='V2/letters-001'), ledger)
    docs = [dict(d) for d in docs]
    old = next(d for d in docs if d['stage'] == 'letters' and d['split'] == 'train')
    old['text'] += ' Changed.'
    old['sha256'] = hashlib.sha256(old['text'].encode()).hexdigest()
    with pytest.raises(ValueError, match='source hash'):
        continue_lesson(docs, tokenizer, tmp_path / 'changed', opts, ledger)


def test_failed_new_lesson_does_not_move_accepted_pointer(trained_language, tmp_path, monkeypatch):
    from mentra.training import continuation
    docs, tokenizer, root = trained_language
    ledger = tmp_path / 'ledger'
    parent = register_root(root['checkpoint'], ledger)
    actual = continuation.retention_metrics
    calls = []
    def measured_regression(*args):
        result = actual(*args)
        if calls:
            for value in result.values(): value['loss'] += 100
        calls.append(True)
        return result
    monkeypatch.setattr(continuation, 'retention_metrics', measured_regression)
    report = continue_lesson(docs, tokenizer, tmp_path / 'failed', LanguageOptions(profile='smoke',
        sequence_length=16, total_steps=2, eval_every=2, stages=('sentences',), lesson_id='V2/sentences-001'), ledger)
    assert report['rollback'] and accepted(ledger)['digest'] == parent['digest']
    assert load(report['checkpoint'])['weights_sha256'] != parent['weights_sha256']


def test_recovered_candidate_can_be_reviewed(trained_language, tmp_path):
    from mentra.training.continuation import review_candidate
    docs, tokenizer, root = trained_language
    ledger = tmp_path / 'ledger'
    register_root(root['checkpoint'], ledger)
    options = LanguageOptions(profile='smoke', stages=('sentences',), lesson_id='V2/sentences-001',
                              total_steps=2, eval_every=2, sequence_length=16)
    report = continue_lesson(docs, tokenizer, tmp_path / 'candidate', options, ledger)
    # Review against an independent copy of the exact original parent ledger.
    second = tmp_path / 'second-ledger'
    register_root(root['checkpoint'], second)
    reviewed = review_candidate(docs, tokenizer, report['checkpoint'], second)
    assert reviewed['checkpoint_sha256'] == report['decision']['checkpoint_sha256']
    assert reviewed['status'] == report['decision']['status']


def test_same_grade_new_sources_and_prerequisite_guard(trained_language, tmp_path):
    docs, tokenizer, root = trained_language
    ledger = tmp_path / 'ledger'
    register_root(root['checkpoint'], ledger)
    opts = LanguageOptions(profile='smoke', sequence_length=16, total_steps=2, eval_every=2,
                           lesson_id='V2/paragraphs-001', stages=('paragraphs',))
    with pytest.raises(ValueError, match='prerequisites'):
        continue_lesson(docs, tokenizer, tmp_path / 'skip', opts, ledger)
    new = dict(next(d for d in docs if d['stage'] == 'letters' and d['split'] == 'train'))
    new.update(id='letters-second-source', text='We write a new little note. A green leaf rests near the page.')
    new['sha256'] = hashlib.sha256(new['text'].encode()).hexdigest()
    result = continue_lesson(docs + [new], tokenizer, tmp_path / 'same-grade',
                            replace(opts, lesson_id='V2/letters-002', stages=('letters',)), ledger)
    state = load(result['checkpoint'])
    assert state['protocol']['training_ids'] == ('letters-second-source',)
    assert state['initial_weights_sha256'] == root['weights_sha256']



def test_reasoning_continuation_telemetry_withholds_internal_phase_samples(monkeypatch):
    from mentra.training import continuation

    def forbidden_raw_decode(*_args, **_kwargs):
        raise AssertionError("raw reasoning continuation must not be decoded into telemetry")

    monkeypatch.setattr(continuation, "_sample_raw", forbidden_raw_decode)
    state = {
        "curriculum_exposure": ("letters", "reasoning"),
        "protocol": {"stages": ("reasoning",)},
    }
    report = continuation._continuation_sample(object(), object(), "Question:", state)
    assert report["status"] == "withheld"
    assert "not exposed" in report["reason"]
