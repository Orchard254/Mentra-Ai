"""Native-state Academy integration, fixed heldout grading and fail-closed promotion."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from mentra.artifacts.language import load, restore_model
from mentra.curriculum.academy import AcademyPlan, qualify
from mentra.curriculum.planner import accepted, register_root
from mentra.data.academy import AcademyCorpus
from mentra.evaluation.academy import assert_unseen, evaluate_probes, load_probes, practice_report
from mentra.training.academy_language import run_academy
from mentra.training.continuation import review_candidate

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / 'datasets/curricula/english/pp1_g3_mixed_english_source_v0.5.0/documents.jsonl'
FOCUS = ('academy-pilot-S1-06', 'academy-batch01-B01-TR-007')
CONTROL = ('academy-pilot-S1-02', 'academy-pilot-S1-03')


@pytest.fixture
def experiment_contract(trained_language, tmp_path):
    prior, tokenizer, trained = trained_language
    parent = register_root(trained['checkpoint'], tmp_path / 'ledger')
    rows = [{'id': 'one', 'split': 'examination', 'prompt': 'Choose a or an: ___ canoe.\nAnswer:',
             'answer': 'a', 'choices': ['a', 'an']},
            {'id': 'two', 'split': 'examination', 'prompt': 'Choose a or an: ___ igloo.\nAnswer:',
             'answer': 'an', 'choices': ['a', 'an']}]
    probe_file = tmp_path / 'probes.jsonl'
    raw = ''.join(json.dumps(r) + '\n' for r in rows).encode()
    probe_file.write_bytes(raw)
    plan = AcademyPlan('V2/Academy/SMOKE-001', 'sentences', FOCUS, CONTROL, hashlib.sha256(raw).hexdigest(),
                       parent['checkpoint_sha256'], tokenizer.sha256, steps=2, length=16, max_new_tokens=2)
    return prior, tokenizer, parent, plan, probe_file, tmp_path / 'ledger'


def test_corpus_practice_and_rights_never_use_development():
    corpus = AcademyCorpus.load(CORPUS)
    assert len(corpus.records) == 216
    rows = corpus.practice(FOCUS, 'sentences')
    assert len(rows) == 6 and all(row['split'] == 'train' for row in rows)
    assert rows[0]['answer'] == 'an'
    with pytest.raises(ValueError, match='heldout'):
        corpus.lessons(('academy-pilot-V1-01',), 'sentences')
    bad = [dict(row) for row in corpus.records]
    bad[0]['approved'] = False
    with pytest.raises(ValueError): AcademyCorpus(bad)


def test_examination_integrity_and_no_training_leak(experiment_contract):
    prior, tokenizer, _, plan, path, _ = experiment_contract
    rows = load_probes(path, plan.probes_sha256)
    assert_unseen(rows, prior + AcademyCorpus.load(CORPUS).records, tokenizer)
    with pytest.raises(ValueError, match='checksum'):
        load_probes(path, 'changed')
    overlap = [{**rows[0], 'prompt': prior[0]['text']}]
    with pytest.raises(ValueError, match='appears'):
        assert_unseen(overlap, prior, tokenizer)


def test_real_neural_arms_lineage_rehearsal_and_task_gate(experiment_contract, tmp_path):
    prior, tokenizer, parent, plan, probes, ledger = experiment_contract
    corpus = AcademyCorpus.load(CORPUS)
    before_bytes = Path(parent['checkpoint']).read_bytes()
    result = run_academy(corpus, prior, tokenizer, plan, probes, ledger, tmp_path / 'experiment')
    state = load(result['candidate_training']['checkpoint'])
    control = load(result['control_training']['checkpoint'])
    assert state['initial_weights_sha256'] == control['initial_weights_sha256'] == parent['weights_sha256']
    assert state['weights_sha256'] != state['initial_weights_sha256']
    assert control['weights_sha256'] != control['initial_weights_sha256']
    assert state['parent']['sha256'] == parent['checkpoint_sha256']
    assert state['replay_presented'] == 32 * 15 // 100
    assert state['new_presented'] + state['replay_presented'] == 32
    assert len(result['before']['items']) == len(result['after']['items']) == 2
    assert 'token_ids' in result['after']['items'][0]['output']
    assert Path(parent['checkpoint']).read_bytes() == before_bytes
    if result['rollback']:
        assert accepted(ledger)['digest'] == parent['digest']
        assert result['decision']['reasons']
        generic = review_candidate(prior + corpus.records, tokenizer, result['candidate_training']['checkpoint'], ledger)
        assert generic['status'] == 'rejected'
        assert 'missing_academy_task_qualification' in generic['reasons']


def test_qualification_rejects_loss_only_and_nonfinite(experiment_contract):
    _, _, _, plan, _, _ = experiment_contract
    item = {'id': 'x', 'prompt': 'p', 'answer': 'a', 'choices': ['a', 'an'], 'correct': True, 'choice_correct': True}
    second = {**item, 'id': 'y', 'prompt': 'q', 'correct': False, 'choice_correct': False}
    baseline = {'items': [item, second], 'probe_sha256': plan.probes_sha256, 'first_answer_accuracy': .5, 'choice_accuracy': .5}
    after = {**baseline, 'first_answer_accuracy': .5, 'choice_accuracy': .5}
    assert not qualify(plan, baseline, after, baseline)['passed']
    positive = {**baseline, 'items': [item, {**second, 'correct': True, 'choice_correct': True}], 'first_answer_accuracy': 1., 'choice_accuracy': 1.}
    assert qualify(plan, baseline, positive, baseline)['passed']
    with pytest.raises(ValueError, match='nonfinite'):
        qualify(plan, baseline, {**positive, 'first_answer_accuracy': float('nan')}, baseline)
    with pytest.raises(ValueError, match='examination'):
        qualify(plan, baseline, {**positive, 'probe_sha256': 'bad'}, baseline)


def test_corrective_training_is_verified_train_feedback_without_reset(experiment_contract, tmp_path):
    prior, tokenizer, parent, plan, probes, ledger = experiment_contract
    corpus = AcademyCorpus.load(CORPUS)
    model = restore_model(load(parent['checkpoint']))
    feedback = practice_report(model, tokenizer, corpus, FOCUS, 'sentences')
    safe = tuple(row['id'] for row in feedback['items'] if row['correct'] is False)
    assert safe
    correction = replace(plan, mode='correction', lesson_id='V2/Academy/CORRECTION-SMOKE', safe_corrective_practice=safe)
    result = run_academy(corpus, prior, tokenizer, correction, probes, ledger, tmp_path / 'correction', corrective_feedback=feedback)
    state = load(result['candidate_training']['checkpoint'])
    assert state['initial_weights_sha256'] == parent['weights_sha256'] != state['weights_sha256']
    bad = {**feedback, 'items': [{**feedback['items'][0], 'split': 'development'}]}
    with pytest.raises(ValueError, match='heldout'):
        corpus.correction_sources(bad, safe, FOCUS, 'sentences')


def test_model_grading_is_deterministic_and_unedited(experiment_contract):
    _, tokenizer, parent, plan, probes, _ = experiment_contract
    model = restore_model(load(parent['checkpoint']))
    rows = load_probes(probes, plan.probes_sha256)
    a = evaluate_probes(model, tokenizer, rows, plan.probes_sha256, max_new_tokens=2)
    b = evaluate_probes(model, tokenizer, rows, plan.probes_sha256, max_new_tokens=2)
    assert a == b
    assert a['items'][0]['output']['source'] == 'unedited native V2 model output'
