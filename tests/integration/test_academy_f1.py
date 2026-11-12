"""The committed F1 qualification evidence must stay self-consistent.

These tests read only the evidence committed to the repository. They guard
four things: (1) the report cannot silently claim a qualification the evidence
does not support, (2) the evidence cannot silently drift from the
preregistered protocol, (3) the saved checkpoint provenance (best_val_loss)
must agree with the recorded measurements, and (4) the pre-review runs must
be preserved verbatim as historical negative results. They do not prove the
run itself; that proof is the script `research/f1-qualification/run.py` plus
the checkpoint digests recorded in the evidence.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'research' / 'f1-qualification' / 'evidence'


def load(name):
    path = EVIDENCE / name
    assert path.is_file(), f'missing committed evidence: {path}'
    return json.loads(path.read_text(encoding='utf-8'))


def test_protocol_matches_the_preregistered_design():
    protocol = load('protocol.json')
    assert protocol['task'] == 'f1-qualification'
    assert protocol['student_seeds'] == [20261112, 20261113, 20261114]
    assert len(protocol['student_seeds']) == 3
    assert protocol['data_seed'] == 20261112
    assert protocol['arms'] == ['trained', 'untrained', 'no_update', 'shuffled_labels']
    assert protocol['max_steps'] == 1200
    assert len(protocol['runner_sha256']) == 64
    assert len(protocol['contract_sha256']) == 64
    audit = protocol['data_audit']
    assert audit['train'] == 112 and audit['validation'] == 256 and audit['exam'] == 1120
    for name, count in audit['category_items'].items():
        assert count >= 128, (name, count)


def test_results_are_complete_and_self_consistent():
    results = load('results.json')
    records = results['results']
    arms = [record['arm'] for record in records]
    assert arms.count('trained') == 3
    assert {record['arm'] for record in records} == {'trained', 'untrained', 'no_update',
                                                    'shuffled_labels'}
    trained = [record for record in records if record['arm'] == 'trained']
    assert all(record['is_candidate'] for record in trained)
    passing = [record for record in trained if record['passed']]
    # The owner-review qualification rule: at least 2 trained seeds pass and
    # NO control arm passes. The committed decision block must agree.
    decision = results['qualification_decision']
    assert decision['required_trained'] == 2
    assert decision['trained_passed'] == len(passing)
    assert decision['controls_passed'] == 0
    assert results['qualified'] == decision['qualified'] == (len(passing) >= 2)
    controls = [record for record in records if record['arm'] != 'trained']
    assert results['controls_passed'] == []
    assert all(not record['passed'] for record in controls)
    assert results['qualification_rule'].startswith('at least 2 of 3 trained seeds')
    assert results['cost']['paid_services'] == 0
    assert results['cost']['gpu_seconds'] == 0
    assert results['cost']['optimizer_steps'] == sum(
        record['training']['optimizer_steps_applied'] for record in records)


def test_saved_best_val_loss_agrees_with_the_recorded_measurements():
    # Owner review finding 2: the checkpoint must record the actual selected
    # validation loss (or None when unavailable), and the evidence must agree.
    results = load('results.json')
    for record in results['results']:
        training = record['training']
        expected = training.get('selected_validation_loss')
        assert record['best_val_loss'] == expected, record['arm']
        if training['selected_step'] == 0:
            # No checkpoint was ever selected (untrained arm): the field is
            # honestly unavailable, not zero.
            assert expected is None, record['arm']
        else:
            history = {row['step']: row for row in training['history']}
            selected = training['selected_step']
            assert history[selected]['public_validation_loss'] == expected, record['arm']


def test_every_trained_seed_passes_the_preregistered_conditions():
    results = load('results.json')
    for record in results['results']:
        if record['arm'] != 'trained':
            continue
        gate = record['category_gate']
        assert gate['require_control'] is True
        assert gate['passed'], record['student_seed']
        assert gate['failed_categories'] == []
        assert record['readiness_verdict']['state'] == 'learned_mapping'
        assert record['readiness_verdict']['fully_verified'] is True
        assert record['diagnosis']['state'] == 'passed'
        assert record['diagnosis']['accepted_skill_inventory']['count'] == 0
        assert record['exam_answers_terminated'] is True
        assert record['exam_score']['termination_rate'] == 1.0
        for name, info in gate['categories'].items():
            assert info['meets_min_items'], name
            assert info['meets_threshold'], name
            assert info['beats_control'], name
            assert info['control_missing'] is False, name
        assert len(record.get('candidate_sha256', '')) == 64


def test_controls_fail_for_the_declared_reasons():
    results = load('results.json')
    controls = {record['arm']: record for record in results['results']
                if record['arm'] != 'trained'}
    untrained, no_update, shuffled = (controls['untrained'], controls['no_update'],
                                      controls['shuffled_labels'])
    assert untrained['training']['optimizer_steps_applied'] == 0
    assert untrained['best_val_loss'] is None
    assert no_update['training']['optimizer_steps_applied'] == 0
    assert untrained['diagnosis']['state'] == 'failed_training'
    assert no_update['diagnosis']['state'] == 'failed_training'
    assert shuffled['training']['optimizer_steps_applied'] == 1200
    assert shuffled['passed'] is False


def test_attempt1_and_amended_run2_are_preserved_as_historical_evidence():
    # Run 1: the per-category control amendment (gate unsatisfiable in
    # pure-class slices). Run 2: the amended control, pre-review-fix runner.
    # Both are kept verbatim; neither is the current evidence.
    attempt = load('attempt1/results.json')
    assert attempt['qualified'] is False
    assert attempt['passing_seeds'] == []
    failed = [record for record in attempt['results'] if record['arm'] == 'trained']
    for record in failed:
        assert record['category_gate']['failed_categories'] == ['code:Q', 'code:R', 'code:S', 'code:T']
    amended = load('amended-run2-results.json')
    assert amended['qualified'] is True
    assert amended['controls_passed'] == []
    amended_protocol = load('amended-run2-protocol.json')
    assert amended_protocol['runner_sha256'] != load('protocol.json')['runner_sha256']
    # Same training seeds and data seed across all preserved runs.
    assert amended['protocol']['data_seed'] == attempt['protocol']['data_seed']


def test_weights_are_bit_identical_to_the_amended_run2_weights():
    # The owner-review fixes changed checkpoint bytes (real best_val_loss and
    # provenance) and the gate predicate; they did not change the training.
    # The final weight fingerprints must therefore match run 2 exactly.
    amended = load('amended-run2-results.json')
    current = load('results.json')
    for record_a, record_b in zip(amended['results'], current['results']):
        assert record_a['arm'] == record_b['arm']
        assert record_a['student_seed'] == record_b['student_seed']
        assert record_a['training']['final_weights_sha256'] == \
            record_b['training']['final_weights_sha256']
        assert record_a['training']['initial_weights_sha256'] == \
            record_b['training']['initial_weights_sha256']
        assert record_a['exam_score']['accuracy'] == record_b['exam_score']['accuracy']
