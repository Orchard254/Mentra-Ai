import json
from dataclasses import replace

import pytest
import torch

from mentra.artifacts.language import load, restore_model, weights_digest
from mentra.artifacts.snapshots import restore_snapshot, snapshot_checkpoint, verified_snapshot
from mentra.data.documents import select, windows
from mentra.evaluation.academy import completion_log_probability
from mentra.evaluation.language import next_token_metrics
from mentra.inference.language import sample
from mentra.infrastructure.devices import resolve_device
from mentra.infrastructure.hardware import probe
from mentra.training.language import LanguageOptions, train


def test_cpu_execution_recovery_identity_and_durable_snapshot(language_fixture, tmp_path):
    docs, tok = language_fixture
    options = LanguageOptions(profile='smoke', sequence_length=8, total_steps=2, eval_every=1)
    run = train(docs, tok, tmp_path / 'run', options, stop_after=1,
                snapshot_directory=tmp_path / 'private-drive')
    evidence = run['device_evidence']
    assert {evidence[k] for k in ('model', 'inputs', 'targets', 'gradients')} == {'cpu'}
    snapshot = next((tmp_path / 'private-drive').iterdir())
    copied = restore_snapshot(snapshot, tmp_path / 'recovered-copy')
    assert load(copied)['weights_sha256'] == run['weights_sha256']
    with pytest.raises(FileExistsError): restore_snapshot(snapshot, tmp_path / 'recovered-copy')
    pointer = snapshot / 'COMPLETED.json'
    data = json.loads(pointer.read_text()); data['sha256'] = '0' * 64
    pointer.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='hash'): verified_snapshot(snapshot)
    with pytest.raises(ValueError, match='device/environment'):
        from mentra.training import language
        original = language.execution_identity
        language.execution_identity = lambda device: {'different': True}
        try: train(docs, tok, tmp_path / 'wrong', options, resume_from=copied)
        finally: language.execution_identity = original
    model = restore_model(load(copied))
    assert model.head.weight is model.embedding.weight


def test_requested_cuda_never_silently_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    assert str(resolve_device('auto')) == 'cpu'
    with pytest.raises(RuntimeError, match='CUDA requested'): resolve_device('cuda')
    with pytest.raises(ValueError): resolve_device('mps')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='actual NVIDIA CUDA runtime unavailable')
def test_actual_cuda_gradients_optimizer_sampling_parity_and_portable_weights(language_fixture, tmp_path):
    docs, tok = language_fixture
    options = LanguageOptions(profile='smoke', sequence_length=8, total_steps=2, eval_every=1)
    parent_run = train(docs, tok, tmp_path / 'cpu', options, stop_after=1)
    parent = load(parent_run['checkpoint'])
    cpu = restore_model(parent); gpu = restore_model(parent, device='cuda')
    assert weights_digest(gpu) == parent['weights_sha256'] == weights_digest(cpu)
    x = torch.tensor([[1, 4, 5, 6]])
    assert torch.allclose(cpu(x)[0], gpu(x.cuda())[0].cpu(), atol=5e-4, rtol=5e-4)
    data = windows(select(docs, 'development', ('letters',)), tok, 8, split='development')
    assert next_token_metrics(gpu, data)['loss'] == pytest.approx(next_token_metrics(cpu, data)['loss'], abs=5e-4)
    assert completion_log_probability(gpu, tok, 'The', 'a') == pytest.approx(
        completion_log_probability(cpu, tok, 'The', 'a'), abs=5e-3)
    assert sample(gpu, tok, 'The', greedy=False, max_new_tokens=3)['device'].startswith('cuda')
    with pytest.raises(ValueError, match='device/environment'):
        train(docs, tok, tmp_path / 'bad-resume', replace(options, device='cuda'), resume_from=parent_run['checkpoint'])
    origin = {**parent, 'parent': {'sha256': '0' * 64, 'path': parent_run['checkpoint']}}
    child_run = train(docs, tok, tmp_path / 'cuda', replace(options, device='cuda'),
                      _continuation=origin, stop_after=1, snapshot_directory=tmp_path / 'drive')
    d = child_run['device_evidence']
    assert all(d[k].startswith('cuda') for k in ('model', 'inputs', 'targets', 'gradients'))
    assert d['optimizer']['moments'] == ['cuda:0'] and d['peak_allocated_vram_bytes'] > 0
    child = load(child_run['checkpoint'])
    assert child['initial_weights_sha256'] == parent['weights_sha256'] != child['weights_sha256']
    assert all(v.device.type == 'cpu' for v in child['model'].values())
    assert weights_digest(restore_model(child, device='cuda')) == weights_digest(restore_model(child))
    resumed = train(docs, tok, tmp_path / 'cuda', replace(options, device='cuda'), resume_from=child_run['checkpoint'])
    assert resumed['step'] == 2
    profile = probe(length=8, steps=1, device='cuda')
    assert profile['real_weight_update'] and profile['gradient_device'].startswith('cuda')


def test_incomplete_or_escaping_snapshot_rejected(trained_language, tmp_path):
    _, _, run = trained_language
    partial = tmp_path / 'partial'; partial.mkdir()
    with pytest.raises(FileNotFoundError): verified_snapshot(partial)
    snap = snapshot_checkpoint(run['checkpoint'], tmp_path / 'drive')
    p = snap / 'COMPLETED.json'; receipt = json.loads(p.read_text()); receipt['checkpoint'] = '../outside.pt'
    p.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='path'): verified_snapshot(snap)


def test_restore_cli_keeps_device_out_of_ledger_contract(monkeypatch, tmp_path):
    from mentra.curriculum import planner
    from mentra.interfaces import language
    from mentra.interfaces.cli import parser
    recorded = []
    monkeypatch.setattr(planner, 'restore_ledger', lambda *args: recorded.append(args) or {'verified': True})
    args = parser().parse_args(['v2', '--device', 'cpu', 'restore-ledger', '--record', str(tmp_path/'record'),
                                     '--checkpoint', str(tmp_path/'model'), '--ledger', str(tmp_path/'ledger')])
    assert language.execute(args) == {'verified': True} and len(recorded[0]) == 3
