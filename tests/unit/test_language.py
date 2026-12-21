import io
from dataclasses import asdict

import pytest
import torch

from mentra.modeling.language import LanguageConfig, LanguageModel, rotary


def test_locked_counts_tying_and_rope():
    expected = 4096 * 384 + 6 * (4 * 384 * 384 + 3 * 384 * 1024 + 2 * 384) + 384
    assert expected == 12194688
    assert LanguageModel(LanguageConfig()).parameter_count() == expected
    model = LanguageModel(LanguageConfig.smoke())
    assert model.parameter_count() == 926336
    assert model.head.weight is model.embedding.weight
    x = torch.randn(2, 4, 7, 32)
    y = rotary(x, 10000.0)
    assert x.shape == y.shape
    torch.testing.assert_close(x.square().sum(-1), y.square().sum(-1))
    with pytest.raises(ValueError):
        LanguageConfig(d_model=128)


def test_causal_logits_and_gradients_do_not_depend_on_future():
    torch.manual_seed(42)
    model = LanguageModel(LanguageConfig.smoke())
    a = torch.tensor([[1, 90, 91, 92, 93]])
    b = torch.tensor([[1, 90, 91, 120, 121]])
    left, _ = model(a)
    right, _ = model(b)
    torch.testing.assert_close(left[:, :3], right[:, :3], rtol=0, atol=0)
    captured = []
    def capture(module, args, output):
        output.retain_grad()
        captured.append(output)
    handle = model.embedding.register_forward_hook(capture)
    logits, _ = model(a)
    logits[0, 1, 37].backward()
    assert torch.count_nonzero(captured[0].grad[:, 2:]) == 0
    assert torch.count_nonzero(captured[0].grad[:, :2]) > 0
    handle.remove()


def test_pad_ignored_backward_and_state_restore():
    torch.manual_seed(42)
    cfg = LanguageConfig.smoke()
    model = LanguageModel(cfg)
    x = torch.tensor([[1, 80, 81, 0]])
    y = torch.tensor([[80, 81, 2, 0]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    before = model.embedding.weight.detach().clone()
    logits, loss = model(x, y)
    direct = torch.nn.functional.cross_entropy(logits[0, :3], y[0, :3])
    torch.testing.assert_close(loss, direct)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(before, model.embedding.weight)
    assert not torch.equal(model(x)[0][:, 0], model(x)[0][:, 1])
    stream = io.BytesIO()
    torch.save({'config': asdict(cfg), 'model': model.state_dict()}, stream)
    stream.seek(0)
    state = torch.load(stream, weights_only=True)
    restored = LanguageModel(LanguageConfig(**state['config']))
    restored.load_state_dict(state['model'], strict=True)
    torch.testing.assert_close(model(x)[0], restored(x)[0], rtol=0, atol=0)
    torch.testing.assert_close(model(x[:, :3])[0], model(x)[0][:, :3], rtol=1e-5, atol=1e-6)


def test_reasoning_profile_uses_full_8192_context_without_parameter_growth():
    cfg = LanguageConfig.reasoning()
    target = LanguageConfig()
    assert cfg.context_size == 8192
    assert (cfg.vocab_size, cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.intermediate) == (
        target.vocab_size, target.n_layers, target.d_model, target.n_heads, target.intermediate
    )
    assert cfg.profile == "reasoning"
    values = torch.randn(1, cfg.n_heads, cfg.context_size, cfg.d_model // cfg.n_heads)
    rotated = rotary(values, cfg.rope_base)
    assert rotated.shape == values.shape
    torch.testing.assert_close(values.square().sum(-1), rotated.square().sum(-1), rtol=1e-5, atol=1e-4)
    with pytest.raises(ValueError):
        LanguageConfig(profile="reasoning", context_size=4096)


def test_rmsnorm_preserves_fp16_activation_dtype():
    from mentra.modeling.language import RMSNorm
    values = torch.randn(2, 8, 384, dtype=torch.float16)
    result = RMSNorm(384, 1e-5)(values)
    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
