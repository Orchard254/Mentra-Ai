"""Focused gates for the opt-in masked auxiliary binding objective."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.data.documents import sample_row_indices

import auxiliary_binding_trainer as ab
import evaluate_auxiliary_candidates as ev
import run_auxiliary_3seed as r3
import run_auxiliary_control_3seed as rc
import novel_label_lesson as n


def _rows():
    return n.build_binding_rows(n.FreshVocab(n.EXAM_SEED), n.COMPLETE_TRAIN_FORMS,
                                'train', count=4, seed=27182)


def _state():
    ledger_path = ROOT / 'output/academy/ledger/accepted.json'
    if not ledger_path.is_file():
        pytest.skip('protected accepted ledger/checkpoint not provisioned; '
                    'restore from the authorized private artifact store')
    ledger = json.loads(ledger_path.read_text())
    checkpoint = Path(ledger['checkpoint'])
    if not checkpoint.is_file():
        pytest.skip('protected accepted checkpoint not provisioned; '
                    'restore from the authorized private artifact store')
    return load(checkpoint, expected_sha256=ledger['checkpoint_sha256'])


@pytest.fixture
def ledger_fixture(tmp_path, monkeypatch):
    """Deterministic, non-sensitive decision chain for the nine pre-registered skills.

    Generated in test setup so lineage checks do not depend on the gitignored
    output/ ledger. It is a fixture, not an accepted student or a training artifact.
    """
    lessons = (
        'V2/meaning/roles',
        'V2/comprehension/facts',
        'V2/comprehension/verify',
        'V2/comprehension/uncertainty-repair',
        'V2/comprehension/abstention-contrast',
        'V2/comprehension/category-relation',
        'V2/comprehension/two-hop-chaining',
        'V2/comprehension/three-hop-integration',
    )
    ledger = tmp_path / 'ledger'
    ledger.mkdir()
    previous_digest = None
    parent_checkpoint = None
    records = []
    for index, lesson in enumerate(lessons):
        digest = hashlib.sha256(f'{index}:{lesson}'.encode()).hexdigest()
        checkpoint_sha = hashlib.sha256(f'checkpoint:{lesson}'.encode()).hexdigest()
        record = {
            'schema': 'mentra-v2-development-acceptance',
            'status': 'accepted_development',
            'lesson_id': lesson,
            'digest': digest,
            'checkpoint': 'tests/fixtures/' + lesson.replace('/', '_') + '.pt',
            'checkpoint_sha256': checkpoint_sha,
            'weights_sha256': 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990',
            'parent_checkpoint_sha256': parent_checkpoint,
            'previous_decision_digest': previous_digest,
            'policy': {'max_loss_increase': 0.4, 'min_new_improvement': 0.0},
            'profile': 'foundation',
            'reasons': [],
            'scope': 'development continuation only; not V1/F2/K0 or sentence mastery',
            'review': 'synthetic test fixture, not an accepted student',
        }
        (ledger / ('decision-' + digest + '.json')).write_text(json.dumps(record))
        records.append(record)
        previous_digest, parent_checkpoint = digest, checkpoint_sha
    (ledger / 'accepted.json').write_text(json.dumps(records[-1]))
    monkeypatch.setattr(ev, 'LEDGER', ledger)
    return ledger


def _tokenizer():
    return tokenizer_from_state(_state())


def test_aux_target_uses_subject_own_chain():
    tok = _tokenizer()
    for row in _rows():
        target = ab.aux_target(row, tok)
        assert target is not None
        subject, asked = ab.QRE.search(row['text'].splitlines()[0]).groups()
        families = ab.SFRE.findall(row['text'].splitlines()[0])
        subjects = __import__('re').findall(r'(\w+) is a young \w+\.', row['text'])
        assert target.subject == subject
        assert target.superfamily == families[subjects.index(subject)]
        assert tok.decode(list(target.subject_ids)) == subject
        assert tok.decode(list(target.superfamily_ids)) == target.superfamily
        assert target.question == f'Is {subject} in the {asked} group?'


def test_swapped_label_target_is_detected():
    tok = _tokenizer()
    for row in _rows():
        correct = ab.aux_target(row, tok)
        swapped = ab.aux_target(row, tok, random_labels=True)
        assert correct and swapped
        assert correct.subject_ids == swapped.subject_ids
        assert correct.superfamily_ids != swapped.superfamily_ids
        assert correct.question == swapped.question


def test_auxiliary_target_follows_changed_passage_relationship():
    tok = _tokenizer()
    row = _rows()[0]
    original = ab.aux_target(row, tok)
    body = row['text'].splitlines()[0]
    families = ab.SFRE.findall(body)
    assert len(families) == 2
    first, second = families
    swapped = re.sub(r'\b' + re.escape(first) + r'\b', '__TMP__', body)
    swapped = re.sub(r'\b' + re.escape(second) + r'\b', first, swapped)
    swapped = re.sub(r'\b__TMP__\b', second, swapped)
    changed_row = {**row, 'text': swapped + '\n' + row['text'].splitlines()[1],
                   'sha256': hashlib.sha256((swapped + '\n' + row['text'].splitlines()[1]).encode()).hexdigest()}
    changed = ab.aux_target(changed_row, tok)
    assert changed is not None
    assert changed.subject_ids == original.subject_ids
    assert changed.superfamily_ids != original.superfamily_ids
    assert tok.decode(list(changed.superfamily_ids)) == second


def test_vocabulary_isolation_from_all_training_seeds():
    ab.verify_vocabulary_isolation()
    exam_strings = set()
    for exam_seed in ab.EXAM_VOCAB_SEEDS:
        exam_strings |= n.FreshVocab(exam_seed).all_strings
    for seed in ab.TRAIN_SEEDS:
        train_strings = ab.build_train_vocab(seed).all_strings
        assert not train_strings & exam_strings


def test_training_recipe_counts_and_split_isolation():
    records = ab.build_training_records(_state(), ab.TRAIN_SEEDS[0])
    binding = [r for r in records if r['family'].startswith('binding:train:')]
    abstain = [r for r in records if r['family'] == 'aux-abstain:train:v1']
    assert len(binding) == 720
    assert len(abstain) == 3000
    assert len({r['id'] for r in records}) == len(records)
    assert {r['split'] for r in records} <= {'train', 'development', 'sealed'}
    assert all(r['split'] == 'train' for r in binding + abstain)


def test_training_records_are_independent_of_call_order():
    state = _state()
    target = ab.TRAIN_SEEDS[1]
    first = ab.records_sha256(ab.build_training_records(state, target))
    ab.build_training_records(state, ab.TRAIN_SEEDS[0])
    second = ab.records_sha256(ab.build_training_records(state, target))
    assert first == second


def test_auxiliary_examples_mask_only_superfamily_answer():
    tok = _tokenizer()
    rows = _rows()
    data, targets = ab.build_auxiliary_windows(rows, tok)
    assert len(data.document_ids) == len(rows)
    for source, row_id in enumerate(data.document_ids):
        row = next(r for r in rows if r['id'] == row_id.removesuffix('-aux-chain'))
        text = row['text'].splitlines()[0]
        passage = text.rsplit('Is ', 1)[0]
        assert passage in tok.decode([int(v) for v in data.inputs[source] if int(v) != 0])
        assert 'Chain:' in tok.decode([int(v) for v in data.inputs[source] if int(v) != 0])
        assert 'Is ' not in tok.decode([int(v) for v in data.inputs[source] if int(v) != 0])
        labels = [int(v) for v in data.targets[source] if int(v) != 0]
        assert labels[:-1] == list(targets[source])
        assert labels[-1] == 2


def test_auxiliary_loss_dimensions_and_gradient():
    tok = _tokenizer()
    rows = _rows()
    data, targets = ab.build_auxiliary_windows(rows, tok)
    source_rows = sample_row_indices(data, 4, torch.Generator().manual_seed(0))
    model = restore_model(_state())
    loss = ab.auxiliary_loss(model, data, source_rows, targets)
    assert loss.ndim == 0 and float(loss.detach()) >= 0
    loss.backward()
    assert model.head.weight.grad is not None

def test_paired_adjudication_counts_correct_arm_wins():
    results = [
        {'seed': 27182, 'held_exact_accuracy': 0.90, 'pass': True},
        {'seed': 314159, 'held_exact_accuracy': 0.80, 'pass': False},
        {'seed': 271831, 'held_exact_accuracy': 0.70, 'pass': False},
    ]
    controls = [
        {'seed': 271831, 'held_exact_accuracy': 0.75, 'pass': False},
        {'seed': 27182, 'held_exact_accuracy': 0.60, 'pass': False},
        {'seed': 314159, 'held_exact_accuracy': 0.70, 'pass': False},
    ]
    verdict = ev.compare_arms(results, controls)
    assert verdict['correct_beats_control_seeds'] == 2
    assert verdict['correct_supports_mechanism'] is True

    reversed_verdict = ev.compare_arms(controls, results)
    assert reversed_verdict['correct_supports_mechanism'] is False


def test_accepted_skill_inventory_matches_retention_exams(ledger_fixture):
    assert set(ev.expected_prior_exams()) == set(ev.build_prior_exams())


def test_both_arms_share_training_configuration():
    assert r3.SEEDS == rc.SEEDS == ab.TRAIN_SEEDS
    assert r3.STEPS == rc.STEPS
    assert r3.LAM == rc.LAM
    for module in (r3, rc):
        source = Path(module.__file__).read_text()
        assert "'output/academy/ledger/accepted.json'" in source
    assert 'random_labels=True' in Path(rc.__file__).read_text()

def test_arm_provenance_requires_matching_fingerprints(tmp_path):
    correct = tmp_path / 'correct'
    control = tmp_path / 'control'
    correct.mkdir()
    control.mkdir()
    base = {
        'seeds': list(ab.TRAIN_SEEDS),
        'steps': 900,
        'lam': 0.5,
        'parent_checkpoint': 'output/academy/ledger/accepted.json',
        'parent_ledger_sha256': 'abc',
        'records_by_seed': {'27182': {'sha256': 'r1', 'count': 10}},
        'trainer_sha256': 'trainer',
        'tokenizer_sha256': 'tokenizer',
        'optimizer': {'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0},
    }
    (correct / 'training-fingerprint.json').write_text(json.dumps({**base, 'random_labels': False}))
    (control / 'training-fingerprint.json').write_text(json.dumps({**base, 'random_labels': True}))
    verdict = ev.verify_arm_provenance(correct, control)
    assert verdict['label_mapping_differs'] is True
    assert verdict['trainer_sha256'] == 'trainer'
    assert verdict['tokenizer_sha256'] == 'tokenizer'
    assert verdict['optimizer'] == base['optimizer']

    mismatches = (
        ('lam', 0.9),
        ('trainer_sha256', 'another-trainer'),
        ('tokenizer_sha256', 'another-tokenizer'),
        ('optimizer', {'learning_rate': 2e-4, 'batch_size': 8, 'clip_norm': 1.0}),
    )
    for field, value in mismatches:
        (control / 'training-fingerprint.json').write_text(json.dumps(
            {**base, 'random_labels': True, field: value}))
        try:
            ev.verify_arm_provenance(correct, control)
        except AssertionError as exc:
            assert field in str(exc)
        else:
            raise AssertionError(f'arm provenance did not reject mismatched {field}')


def test_accepted_skills_derived_from_ledger_lineage(ledger_fixture):
    records, _gap = ev.accepted_lineage()
    head = records[-1]
    head_path = ev.LEDGER / ('decision-' + head['digest'] + '.json')
    assert json.loads(head_path.read_text()) == head
    lessons = {record['lesson_id'] for record in records}
    assert ev.derive_accepted_skills() == tuple(sorted(ev.SKILL_LESSONS))
    assert all(lesson in lessons for lesson in ev.SKILL_LESSONS.values())
    inventory = json.loads((ROOT / 'research/ACCEPTED_SKILL_INVENTORY.json').read_text())
    assert {name: entry['lesson_id'] for name, entry in inventory['skills'].items()} == ev.SKILL_LESSONS


def test_accepted_head_must_match_its_decision_record(ledger_fixture, tmp_path, monkeypatch):
    head = json.loads((ledger_fixture / 'accepted.json').read_text())
    tampered = tmp_path / 'tampered'
    tampered.mkdir()
    (tampered / ('decision-' + head['digest'] + '.json')).write_text(json.dumps(head))
    (tampered / 'accepted.json').write_text(json.dumps(
        {**head, 'weights_sha256': 'tampered-not-the-accepted-weights'}))
    monkeypatch.setattr(ev, 'LEDGER', tampered)
    try:
        ev.accepted_lineage()
    except AssertionError as exc:
        assert 'accepted.json' in str(exc)
    else:
        raise AssertionError('tampered accepted head was accepted')


def test_inventory_cannot_omit_an_accepted_skill(ledger_fixture, monkeypatch):
    inventory = json.loads((ROOT / 'research/ACCEPTED_SKILL_INVENTORY.json').read_text())
    inventory['skills'].pop('facts')
    monkeypatch.setattr(ev, 'INVENTORY', inventory)
    try:
        ev.expected_prior_exams()
    except AssertionError as exc:
        assert 'inventory' in str(exc).lower()
    else:
        raise AssertionError('omitted accepted skill was accepted')


def test_skill_without_accepted_lesson_is_rejected(ledger_fixture, monkeypatch):
    mapping = dict(ev.SKILL_LESSONS)
    mapping['facts'] = 'V2/comprehension/never-accepted'
    monkeypatch.setattr(ev, 'SKILL_LESSONS', mapping)
    assert 'facts' not in ev.derive_accepted_skills()
    try:
        ev.expected_prior_exams()
    except AssertionError:
        pass
    else:
        raise AssertionError('skill without an accepted lesson was accepted')


def test_checkpoint_provenance_binding_rejects_mismatch():
    from mentra.artifacts.language import weights_digest
    model = restore_model(_state())
    digest = weights_digest(model)
    fingerprint = {
        'parent_ledger_sha256': 'parent',
        'trainer_sha256': 'trainer',
        'tokenizer_sha256': 'tokenizer',
        'steps': 900,
        'lam': 0.5,
        'optimizer': {'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0},
        'records_by_seed': {'27182': {'sha256': 'records'}},
    }
    checkpoint = {'provenance': {
        'seed': 27182, 'arm': 'correct', 'parent_ledger_sha256': 'parent',
        'training_records_sha256': 'records', 'trainer_sha256': 'trainer',
        'tokenizer_sha256': 'tokenizer', 'steps': 900, 'lam': 0.5,
        'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0,
        'weights_sha256': digest,
    }}
    ev.verify_checkpoint_provenance(checkpoint, model, fingerprint, 27182, 'correct')
    checkpoint['provenance']['training_records_sha256'] = 'stale'
    try:
        ev.verify_checkpoint_provenance(checkpoint, model, fingerprint, 27182, 'correct')
    except AssertionError:
        pass
    else:
        raise AssertionError('stale checkpoint provenance was accepted')


def test_evaluator_retention_gate_field_name():
    source = Path(ev.__file__).read_text()
    assert "'all_prior_retention_passes':" in source
    assert 'all_prior_retention_measured' not in source
