"""The committed F1 qualification evidence must stay self-consistent.

These tests read only the evidence committed to the repository. They guard two
things: (1) the report cannot silently claim a qualification the evidence does
not support, and (2) the evidence cannot silently drift from the preregistered
protocol without being noticed. They do not prove the run itself; that proof is
the script `research/f1-qualification/run.py` plus the archived checkpoint
digests recorded in the evidence.
"""
import json
from pathlib import Path

import pytest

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
    assert len(passing) >= 2, 'qualification requires at least two passing trained seeds'
    assert results['qualified'] == (len(passing) >= 2)
    controls = [record for record in records if record['arm'] != 'trained']
    assert results['controls_passed'] == []
    assert all(not record['passed'] for record in controls)
    assert results['qualification_rule'].startswith('at least 2 of 3 trained seeds')
    assert results['cost']['paid_services'] == 0
    assert results['cost']['gpu_seconds'] == 0
    assert results['cost']['optimizer_steps'] == sum(
        record['training']['optimizer_steps_applied'] for record in records)


def test_every_trained_seed_passes_the_preregistered_conditions():
    results = load('results.json')
    for record in results['results']:
        if record['arm'] != 'trained':
            continue
        gate = record['category_gate']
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
        assert len(record.get('candidate_sha256', '')) == 64


def test_controls_fail_for_the_declared_reasons():
    results = load('results.json')
    controls = {record['arm']: record for record in results['results']
                if record['arm'] != 'trained'}
    untrained, no_update, shuffled = (controls['untrained'], controls['no_update'],
                                      controls['shuffled_labels'])
    assert untrained['training']['optimizer_steps_applied'] == 0
    assert no_update['training']['optimizer_steps_applied'] == 0
    assert untrained['diagnosis']['state'] == 'failed_training'
    assert no_update['diagnosis']['state'] == 'failed_training'
    assert shuffled['training']['optimizer_steps_applied'] == 1200
    assert shuffled['passed'] is False


def test_attempt1_preserved_as_negative_evidence():
    attempt = load('attempt1/results.json')
    qualified = attempt['qualified']
    assert qualified is False
    assert attempt['passing_seeds'] == []
    failed = [record for record in attempt['results'] if record['arm'] == 'trained']
    for record in failed:
        assert record['category_gate']['failed_categories'] == ['code:Q', 'code:R', 'code:S', 'code:T']
