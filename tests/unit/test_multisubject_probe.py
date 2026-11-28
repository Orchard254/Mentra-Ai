"""Artifact-light checks for the preregistered multi-subject probe."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import multisubject_probe as probe
from representation_probe import load_rows


def test_cases_join_two_facts_with_opposing_superfamilies():
    cases = probe.build_cases(load_rows())
    assert cases
    for case in cases:
        assert case['label'] != case['competitor_label']
        assert case['prompt'].split(' Is ')[0].count('.') >= 2
        assert case['prompt'].endswith('\n')
        assert f"Is {case['subject']} in the {case['label']} group?" in case['prompt']


def test_subject_disjoint_split_and_no_repeated_fact_pairs():
    cases = probe.build_cases(load_rows())
    train = [case for case in cases if case['split'] == 'train']
    test = [case for case in cases if case['split'] == 'test']
    assert train and test
    assert not ({case['subject'] for case in train} & {case['subject'] for case in test})
    train_pairs = {(case['fact_id'], case['competitor_id']) for case in train}
    test_pairs = {(case['fact_id'], case['competitor_id']) for case in test}
    assert not (train_pairs & test_pairs)


def test_identity_probe_does_not_index_superfamily_labels(monkeypatch):
    import numpy as np

    rows = [{'prompt': f'{subject} is a bird. zog is a tree. Is {subject} in the animal group?\n',
             'subject': subject, 'label': 'animal', 'competitor_label': 'plant'}
            for subject in ('blem', 'crut', 'fip', 'gask')]
    monkeypatch.setattr(probe, 'capture', lambda *args, **kwargs: np.zeros((len(args[2]), 4)))
    monkeypatch.setattr(probe, 'ridge_probe', lambda *args, **kwargs: np.zeros((len(args[2]), 2)))
    result = probe.probe(object(), object(), rows[:2], rows[2:], 0, identity=True)
    assert result['competing_accuracy'] is None
    assert 'accuracy' in result and 'recall' in result


def test_identity_split_is_stratified_by_subject():
    cases = probe.build_cases(load_rows(), balance=False)
    first, second = probe.stratified_half(cases, 7)
    first_subjects = {case['subject'] for case in first}
    second_subjects = {case['subject'] for case in second}
    eligible = {subject for subject in {case['subject'] for case in cases}
                if sum(case['subject'] == subject for case in cases) >= 2}
    assert eligible <= first_subjects and eligible <= second_subjects
    assert not ({case['prompt'] for case in first} & {case['prompt'] for case in second})


def test_adjudication_requires_specificity_and_valid_controls():
    baseline = 0.34
    good = {'identity_accuracy': 0.95, 'shuffle_accuracy': 0.30, 'competing_accuracy': 0.30}
    layers = {'0': {**good, 'queried_accuracy': 0.65}}
    assert probe.adjudicate(layers, baseline)['verdict'] == 'SUBJECT_INDEXED_BINDING_DETECTED'
    layers['0']['competing_accuracy'] = 0.0  # perfect specificity must count as specific
    assert probe.adjudicate(layers, baseline)['verdict'] == 'SUBJECT_INDEXED_BINDING_DETECTED'
    layers['0']['competing_accuracy'] = 0.50
    assert probe.adjudicate(layers, baseline)['verdict'] == 'INCONCLUSIVE'
    layers['0']['queried_accuracy'] = 0.36
    assert probe.adjudicate(layers, baseline)['verdict'] == 'NO_SUBJECT_INDEXED_CODE'
    layers['0']['identity_accuracy'] = 0.50
    assert probe.adjudicate(layers, baseline)['verdict'] == 'INSTRUMENT_INVALID'


def test_preregistration_records_the_missing_binding_question():
    text = (ROOT / 'research/MULTISUBJECT_PROBE_PLAN.md').read_text()
    assert 'TWO different subject' in text
    assert 'competing-label control' in text.lower()
