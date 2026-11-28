"""Artifact-light checks for the read-only representation diagnostic."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import representation_probe as probe
from binding_pathway_scan import overlap_span


def test_trained_rows_are_receipt_verified_and_have_valid_labels():
    rows = probe.load_rows()
    assert rows
    assert {row['label'] for row in rows} == {'animal', 'plant', 'artifact'}
    assert len({row['id'] for row in rows}) == len(rows)
    assert len({row['passage'] for row in rows}) == len(rows)  # yes/no pairs deduplicated
    assert all(row['prompt'].endswith('\n') and
               (' Is ' in row['prompt'] or ' Does ' in row['prompt']) for row in rows)
    assert all(row['passage'].startswith(row['subject']) for row in rows)


def test_second_subject_occurrence_is_after_the_passage():
    from mentra.tokenization.bpe import ByteBPE

    tok = ByteBPE.load(ROOT / 'tests/fixtures/mentra-frozen-tokenizer.json')
    row = probe.load_rows()[0]
    prompt = row['prompt']
    first = overlap_span(tok, prompt, row['subject'], 0)
    second = overlap_span(tok, prompt, row['subject'], True)
    assert first is not None and second is not None and second[0] > first[0]
    assert prompt.count(row['subject']) >= 2


def test_balancing_equalises_classes():
    rows = probe.load_rows()
    balanced = probe.balance_rows(rows)
    counts = {}
    for row in balanced:
        counts[row['label']] = counts.get(row['label'], 0) + 1
    assert len(set(counts.values())) == 1
    assert len(balanced) == min(counts.values()) * len(counts)


def test_subject_split_is_disjoint_and_deterministic():
    rows = probe.load_rows()
    train, test = probe.split_subjects(rows)
    assert train and test and not (train & test)
    assert probe.split_subjects(rows) == (train, test)


def test_ridge_probe_and_accuracy_recover_a_linear_mapping():
    train_x = np.eye(3)
    train_y = np.eye(3)
    test_x = np.eye(3)
    predictions = probe.ridge_probe(train_x, train_y, test_x)
    assert probe.accuracy(predictions, np.asarray([0, 1, 2])) == 1.0


def test_per_class_recall_is_recall_not_precision():
    predictions = np.asarray([0, 0, 1])
    labels = np.asarray([0, 1, 1])
    recall = probe.per_class_recall(predictions, labels, 2)
    assert recall == [1.0, 0.5]  # class 0: 1/1 true predicted 0; class 1: 1/2 true predicted 1


def test_adjudication_enforces_controls_and_bands():
    good = {'identity_accuracy': 0.95, 'shuffle_accuracy': 0.30}
    baseline = 0.25
    layers = {'0': {**good, 'relation_accuracy': 0.65}}
    assert probe.adjudicate(layers, baseline)['verdict'] == 'RELATION_CODE_DETECTED'
    layers['0']['relation_accuracy'] = 0.32
    assert probe.adjudicate(layers, baseline)['verdict'] == 'NO_GENERALIZING_RELATION_CODE'
    layers['0']['relation_accuracy'] = 0.40  # margin exactly 0.10: inconclusive by prereg
    assert probe.adjudicate(layers, baseline)['verdict'] == 'INCONCLUSIVE'
    layers['0']['relation_accuracy'] = 0.37  # margin 0.07: inconclusive
    assert probe.adjudicate(layers, baseline)['verdict'] == 'INCONCLUSIVE'
    layers['0']['identity_accuracy'] = 0.50
    assert probe.adjudicate(layers, baseline)['verdict'] == 'INSTRUMENT_INVALID'
    layers['0']['identity_accuracy'] = 0.95
    layers['0']['shuffle_accuracy'] = 0.55
    assert probe.adjudicate(layers, baseline)['verdict'] == 'INSTRUMENT_INVALID'


def test_majority_baseline_uses_test_label_distribution():
    rows = [{'label': 'animal'}] * 5 + [{'label': 'plant'}] * 2 + [{'label': 'artifact'}] * 3
    assert probe.majority_baseline(rows) == 0.5
