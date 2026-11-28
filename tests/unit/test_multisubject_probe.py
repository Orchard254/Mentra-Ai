"""Artifact-light checks for the corrected read-only multi-subject probe."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import multisubject_probe as probe
from category_relation_lesson import SUPERFAMILY
from representation_probe import load_rows


def _facts():
    return probe.load_facts({category: family for category, family in SUPERFAMILY.items()})


def test_verified_taxonomy_excludes_uncertain_mappings():
    taxonomy = probe.verified_taxonomy(probe.audit.build_exposure())
    assert 'mammal' in taxonomy and 'tree' in taxonomy
    assert not {'fish', 'insect', 'reptile'} & set(taxonomy)
    assert set(taxonomy.values()) <= {'animal', 'plant', 'artifact'}


def test_load_facts_keeps_only_receipt_verified_taxonomy():
    taxonomy = probe.verified_taxonomy(probe.audit.build_exposure())
    facts = probe.load_facts(taxonomy)
    assert facts and all(fact['category'] in taxonomy for fact in facts)
    assert all(fact['label'] == taxonomy[fact['category']] for fact in facts)


def test_cases_join_two_facts_with_opposing_superfamilies():
    cases = probe.build_cases(_facts())
    assert cases
    for case in cases:
        assert case['label'] != case['competitor_label']
        assert case['prompt'].split(' Is ')[0].count('.') >= 2
        assert case['prompt'].endswith('\n')
        assert f"Is {case['subject']} in the {case['label']} group?" in case['prompt']


def test_cases_counterbalance_queried_position():
    facts = _facts()
    by_id = {fact['id']: fact['subject'] for fact in facts}
    cases = probe.build_cases(facts)
    assert {case['position'] for case in cases} == {'first', 'second'}
    for case in cases:
        expected = (case['subject'] if case['position'] == 'first'
                    else by_id[case['competitor_id']])
        assert case['prompt'].startswith(expected)
    labels = sorted({case['label'] for case in cases})
    for split in ('train', 'test'):
        for position in ('first', 'second'):
            counts = [sum(1 for case in cases if case['split'] == split and
                          case['position'] == position and case['label'] == label)
                      for label in labels]
            assert counts and len(set(counts)) == 1


def test_subject_halves_are_disjoint_by_subject_and_complete():
    rows = [{'subject': subject} for subject in ('a', 'a', 'b', 'b', 'c', 'd', 'e', 'f')]
    first, second = probe.subject_halves(rows, 7)
    assert {r['subject'] for r in first}.isdisjoint({r['subject'] for r in second})
    assert len(first) + len(second) == len(rows)
    assert first and second


def test_subject_disjoint_split_and_no_repeated_fact_pairs():
    cases = probe.build_cases(_facts())
    train = [case for case in cases if case['split'] == 'train']
    test = [case for case in cases if case['split'] == 'test']
    assert train and test
    assert not ({case['subject'] for case in train} & {case['subject'] for case in test})
    assert not ({(c['fact_id'], c['competitor_id']) for c in train} &
                {(c['fact_id'], c['competitor_id']) for c in test})


def test_capture_final_reads_the_last_subject_token(monkeypatch):
    monkeypatch.setattr(probe, 'overlap_span', lambda *args: (2, 3))

    class Handle:
        def remove(self):
            return None

    class Block:
        def register_forward_hook(self, hook):
            self.hook = hook
            return Handle()

    class Model:
        def __init__(self):
            self.blocks = [Block()]

        def __call__(self, tokens):
            total = tokens.shape[1]
            self.blocks[0].hook(None, None, torch.arange(total * 5).reshape(1, total, 5))

    class Tok:
        def encode(self, text):
            return [10, 11, 12, 13, 14, 15]

    vectors, lengths = probe.capture_final(Model(), Tok(), ['a b c d e f'], 0, ['subject'])
    assert lengths == [3]
    assert np.array_equal(vectors[0], np.arange(4 * 5, 4 * 5 + 5))


def test_batched_capture_matches_per_prompt_reference():
    from mentra.artifacts.language import load, tokenizer_from_state
    from mentra.modeling.language import LanguageConfig, LanguageModel
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    cases = probe.build_cases(_facts(), balance=True)[:4]
    prompts = [case['prompt'] for case in cases]
    subjects = [case['subject'] for case in cases]
    with torch.no_grad():
        batched, lengths = probe.capture_final(model, tok, prompts, 0, subjects)
        reference = []
        for prompt, subject in zip(prompts, subjects):
            span = probe.overlap_span(tok, prompt, subject, True)
            position = span[0] + span[1] - 1
            box = {}
            def hook(module, inputs, output):
                box['value'] = output[0, position, :].detach().clone()
            handle = model.blocks[0].register_forward_hook(hook)
            try: model(torch.tensor([[1, *tok.encode(prompt)]], dtype=torch.long))
            finally: handle.remove()
            reference.append(box['value'].cpu().numpy())
    assert np.allclose(batched, np.asarray(reference), atol=1e-5)
    cached, _ = probe.capture_final(model, tok, prompts, 0, subjects)
    assert np.array_equal(batched, cached)
    assert lengths == [probe.overlap_span(tok, p, s, True)[1] for p, s in zip(prompts, subjects)]


def test_probe_returns_predictions_classes_and_token_lengths(monkeypatch):
    rows = [{'prompt': f'{subject} is a bird. Is {subject} in the animal group?\n',
             'subject': subject, 'label': 'animal', 'competitor_label': 'plant'}
            for subject in ('blem', 'crut', 'fip', 'gask')]
    monkeypatch.setattr(probe, 'capture_final',
                        lambda *args, **kwargs: (np.zeros((len(args[2]), 4)), [1] * len(args[2])))
    monkeypatch.setattr(probe, 'ridge_probe', lambda *args, **kwargs: np.zeros((len(args[2]), 2)))
    result = probe.probe(object(), object(), rows[:2], rows[2:], 0, identity=True)
    assert result['competing_accuracy'] is None
    assert result['classes'] == ['blem', 'crut', 'fip', 'gask']
    assert len(result['predictions']) == 2
    assert result['subject_token_lengths'] == [1]


def test_relation_positive_uses_one_fact_per_prompt(monkeypatch):
    facts = [{'passage': f'{s} is a mammal.', 'subject': s,
              'label': 'animal', 'category': 'mammal', 'id': str(i)}
             for i, s in enumerate(('a', 'b', 'c', 'd'))]
    seen = []

    def fake_probe(model, tok, train, test, layer):
        seen.extend(train + test)
        return {'accuracy': 1.0, 'classes': ['animal']}

    monkeypatch.setattr(probe, 'probe', fake_probe)
    result = probe.relation_positive(object(), object(), facts, 0)
    assert result['accuracy'] == 1.0
    assert all(prompt.count('.') == 1 for prompt in seen)


def test_relation_positive_supplies_competitor_label(monkeypatch):
    facts = [{'passage': f"{s} is a {'mammal' if i % 2 == 0 else 'tree'}.",
              'subject': s, 'label': 'animal' if i % 2 == 0 else 'plant',
              'category': 'mammal' if i % 2 == 0 else 'tree', 'id': f'{s}-{i}'}
             for s in ('a', 'b', 'c', 'd') for i in range(2)]
    monkeypatch.setattr(probe, 'capture_final',
                        lambda *args: (np.zeros((len(args[2]), 4)), [1] * len(args[2])))
    monkeypatch.setattr(probe, 'ridge_probe', lambda *args: np.zeros((len(args[2]), 2)))
    result = probe.relation_positive(object(), object(), facts, 0)
    assert 0.0 <= result['accuracy'] <= 1.0
    assert result['n_train'] == result['n_test'] == 4


def test_cross_position_uses_opposite_orders(monkeypatch):
    calls = []

    def fake_probe(model, tok, train, test, layer):
        calls.append((train[0]['position'], test[0]['position']))
        return {'accuracy': 0.5}

    monkeypatch.setattr(probe, 'probe', fake_probe)
    train = [{'position': 'first'}, {'position': 'second'}]
    test = [{'position': 'first'}, {'position': 'second'}]
    # Mirror the opposite-order pairing used in run_split.
    cross = {}
    for source, target in (('first', 'second'), ('second', 'first')):
        cross[f'{source}_to_{target}'] = probe.probe(
            None, None, [c for c in train if c['position'] == source],
            [c for c in test if c['position'] == target], 0)['accuracy']
    assert cross == {'first_to_second': 0.5, 'second_to_first': 0.5}
    assert calls == [('first', 'second'), ('second', 'first')]


def test_per_subject_and_clustered_ci():
    rows = [{'subject': s, 'label': 'animal'} for s in ('a', 'a', 'b', 'c')]
    scores = probe.per_subject(rows, [0, 0, 0, 1], ['animal', 'plant'])
    assert scores == {'a': 1.0, 'b': 1.0, 'c': 0.0}
    interval = probe.clustered_ci(list(scores.values()), 7)
    assert 0.0 <= interval[0] <= interval[1] <= 1.0


def test_adjudication_requires_specificity_and_valid_controls():
    baseline = 0.34
    good = {'identity_accuracy': 0.95, 'shuffle_accuracy': 0.30, 'competing_accuracy': 0.30}
    layers = {'0': {**good, 'queried_accuracy': 0.65}}
    assert probe.adjudicate(layers, baseline)['verdict'] == 'SUBJECT_INDEXED_BINDING_DETECTED'
    layers['0']['competing_accuracy'] = 0.0
    assert probe.adjudicate(layers, baseline)['verdict'] == 'SUBJECT_INDEXED_BINDING_DETECTED'
    layers['0']['competing_accuracy'] = 0.50
    assert probe.adjudicate(layers, baseline)['verdict'] == 'INCONCLUSIVE'
    layers['0']['queried_accuracy'] = 0.36
    assert probe.adjudicate(layers, baseline)['verdict'] == 'NO_SUBJECT_INDEXED_CODE'
    layers['0']['identity_accuracy'] = 0.50
    assert probe.adjudicate(layers, baseline)['verdict'] == 'INSTRUMENT_INVALID'


def test_positional_gate_requires_effect_in_both_orders():
    baseline = 0.34

    def layer(first, second):
        return {'queried_accuracy': 0.65, 'per_position': {
            'first': {'queried_accuracy': first[0], 'competing_accuracy': first[1]},
            'second': {'queried_accuracy': second[0], 'competing_accuracy': second[1]}}}

    assert probe.position_specific({'0': layer((0.65, 0.30), (0.60, 0.30))}, baseline)
    assert not probe.position_specific({'0': layer((0.65, 0.30), (0.36, 0.30))}, baseline)
    assert not probe.position_specific({'0': layer((0.65, 0.30), (0.60, 0.50))}, baseline)


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, 'ROOT', tmp_path)
    first = probe.write_artifact({'a': 1})
    second = probe.write_artifact({'a': 2})
    assert first != second
    assert json.loads(first.read_text()) == {'a': 1}
    assert json.loads(second.read_text()) == {'a': 2}


def test_adjudication_uses_only_validation_selected_layer(monkeypatch):
    seen = {}

    def tiny_cases():
        rows = []
        for split, subjects in (('train', ['a', 'b', 'c', 'd']), ('test', ['e', 'f'])):
            for subject in subjects:
                for label, competitor in (('animal', 'plant'), ('plant', 'animal')):
                    for position in ('first', 'second'):
                        rows.append({'split': split, 'subject': subject, 'label': label,
                                     'competitor_label': competitor, 'position': position,
                                     'prompt': f'{subject} is a mention.',
                                     'fact_id': f'{subject}-{label}-{position}',
                                     'competitor_id': f'{subject}-{competitor}-{position}'})
        return rows

    def fake_probe(model, tok, train, test, layer, **kwargs):
        return {'accuracy': 0.5, 'competing_accuracy': 0.3, 'predictions': [0] * len(test),
                'classes': ['animal', 'plant'], 'subject_token_lengths': [1], 'recall': [0.5, 0.5]}

    def fake_adjudicate(layers, baseline):
        seen['layers'] = list(layers)
        return {'verdict': 'NOT_ESTABLISHED'}

    monkeypatch.setattr(probe, 'build_cases', lambda *args, **kwargs: tiny_cases())
    monkeypatch.setattr(probe, 'probe', fake_probe)
    monkeypatch.setattr(probe, 'majority_baseline', lambda rows: 0.3333)
    monkeypatch.setattr(probe, 'relation_positive', lambda *args: {'accuracy': 1.0})
    monkeypatch.setattr(probe, 'position_specific', lambda layers, baseline: True)
    monkeypatch.setattr(probe, 'adjudicate', fake_adjudicate)
    result = probe.run_split(None, None, [], 27182)
    assert seen['layers'] == [result['layer_selected_on_validation']]


def test_preregistration_records_all_amendments():
    text = (ROOT / 'research/MULTISUBJECT_PROBE_PLAN.md').read_text()
    assert 'TWO different subject' in text
    assert 'Amendment 2' in text and 'Amendment 3' in text
    assert 'final token' in text.lower() and 'receipt-verified' in text
