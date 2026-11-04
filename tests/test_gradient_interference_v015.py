"""V0.15 bounded gradient audit integrity. Never scores a final-test sample."""
import copy
import json
from pathlib import Path

import pytest
import torch

from mentra.gradient_interference_v015 import (
    BATCH_SIZE, NEW_ROLES, OLD_ROLES, SOURCES_TO_TEST, REPEATS,
    frozen_protocol, verify_protocol, v09_train_only, old_pools,
    paired_train_batches, new_batch, flat_gradient, gradient_pair,
    virtual_step_loss_change, summarize,
)
from mentra.model import MentraLM, ModelConfig
from mentra.qa_data import QAExample
from mentra.teach import qa_batch
from mentra.tokenizer import ByteTokenizer


def test_protocol_roundtrip_and_changed_inputs_rejected():
    p = frozen_protocol()
    assert p == json.loads(json.dumps(p))
    verify_protocol(p)
    assert not p['final_test_scored'] and not p['validation_scored']
    assert p['new_checkpoint_saved'] is False
    tampered = copy.deepcopy(p)
    tampered['repeats'] += 1
    with pytest.raises(ValueError):
        verify_protocol(tampered)


def test_trains_only_old_roles_have_correct_labels():
    for seed in SOURCES_TO_TEST:
        pools = old_pools(seed)
        assert tuple(pools) == OLD_ROLES
        assert all(len(pool) >= 2 * BATCH_SIZE for pool in pools.values())
        assert all('Who?' in e.prompt for e in pools['qa_who'])
        assert all('Action?' in e.prompt for e in pools['qa_action'])
        assert all(e.skill == 'first_who' for e in pools['order_first_who'])


def test_v09_historical_train_set_is_exact_reconstruction():
    # Fixture comparison only; diagnostic run itself never generates heldout examples.
    from mentra.order_curriculum import build_dataset
    actual = v09_train_only(910)
    old, _ = build_dataset(910)
    for role in NEW_ROLES:
        assert actual[role] == old['train'][role]


def test_paired_train_batches_have_distinct_example_positions():
    pool = [QAExample(str(i), str(i), 's', str(i)) for i in range(40)]
    a, b = paired_train_batches(pool, 27, 16)
    a2, b2 = paired_train_batches(pool, 27, 16)
    assert (a, b) == (a2, b2)
    assert not {e.prompt for e in a} & {e.prompt for e in b}
    with pytest.raises(ValueError):
        paired_train_batches(pool[:31], 0, 16)


def test_new_minibatches_are_reproducible_train_only_and_swappable():
    x = new_batch(1412, 0, 'last_who')
    assert x == new_batch(1412, 0, 'last_who')
    assert x != new_batch(1412, 1, 'last_who')
    assert len(x) == BATCH_SIZE and all(e.skill == 'last_who' for e in x)
    assert all(len((e.prompt+e.answer+'\n').encode('utf-8')) <= 65 for e in x)
    with pytest.raises(ValueError):
        new_batch(1412, REPEATS, 'last_who')
    with pytest.raises(ValueError):
        new_batch(1412, 0, 'unknown_role')


def test_gradient_geometry_sign_and_numerical_safety():
    a = torch.tensor([1., -1.], dtype=torch.float64)
    assert gradient_pair(a, a)['cosine'] == pytest.approx(1.)
    assert gradient_pair(a, -a)['cosine'] == pytest.approx(-1.)
    assert gradient_pair(a, -a)['predicted_sgd_old_loss_delta'] > 0
    assert gradient_pair(a, -a)['first_order_conflict']
    assert gradient_pair(a, torch.zeros_like(a))['cosine'] is None
    with pytest.raises(ValueError):
        gradient_pair(a, torch.ones(3))
    with pytest.raises(FloatingPointError):
        gradient_pair(a, torch.tensor([float('nan'), 0.]))


def test_virtual_sgd_probe_restores_weights_and_never_saves(tmp_path):
    torch.manual_seed(11)
    model = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=16))
    token = ByteTokenizer()
    a = QAExample('Ada did work.\nWho? ', 'Ada', 'who', 'Ada did work.')
    b = QAExample('Bob did play.\nWho? ', 'Bob', 'who', 'Bob did play.')
    original = [p.detach().clone() for p in model.parameters()]
    _, grad = flat_gradient(model, [a,b], token)
    change = virtual_step_loss_change(model, grad, [b], token)
    assert isinstance(change, float)
    assert all(torch.equal(p,old) for p,old in zip(model.parameters(),original))
    with pytest.raises(ValueError):
        virtual_step_loss_change(model, grad[:2], [a], token)
    with pytest.raises(ValueError):
        virtual_step_loss_change(model, grad, [a], token, lr=-1)
    assert list(tmp_path.iterdir()) == []


def test_summary_reports_signed_local_interference_without_independence_claim():
    rows = [{'previous_role':role,'metric': {'cosine': -0.4, 'dot':-1.0,
             'predicted_sgd_old_loss_delta':0.005},
             'actual_sgd_old_loss_delta': 0.001 if role == 'grammar_action' else None}
            for role in OLD_ROLES]
    summary = summarize(rows)
    assert summary['grammar_action']['negative_dot_fraction'] == 1
    assert summary['grammar_action']['mean_actual_delta'] == 0.001
    assert summary['order_first_who']['actual_probe_count'] == 0
