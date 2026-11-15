from mentra.infrastructure import hardware


def test_insufficient_memory_stops_before_model(monkeypatch):
    monkeypatch.setattr(hardware, 'available_memory', lambda: 1)
    monkeypatch.setattr(hardware, 'LanguageModel', lambda cfg: (_ for _ in ()).throw(AssertionError('initialized')))
    report = hardware.probe(steps=1)
    assert not report['feasible'] and not report['canonical_initialized']


def test_actual_target_probe_preserves_rng():
    import torch
    before = torch.get_rng_state()
    report = hardware.probe(length=8, steps=1)
    assert report['parameters'] == 12194688
    assert report['tokens_per_second'] > 0 and report['feasible']
    assert torch.equal(before, torch.get_rng_state())
