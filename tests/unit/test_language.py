import io
from dataclasses import asdict

import pytest
import torch

from mentra.modeling.language import LanguageConfig, LanguageModel, rotary


def test_locked_counts_tying_and_rope():
    expected = 4458752
    config = LanguageConfig()
    assert config.profile == "student"
    assert config.context_size == 8192
    assert LanguageModel(config).parameter_count() == expected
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


def test_canonical_student_extends_context_without_new_parameters():
    foundation = LanguageConfig.foundation()
    student = LanguageConfig.student()
    foundation_model = LanguageModel(foundation)
    student_model = LanguageModel(student)
    student_model.load_state_dict(foundation_model.state_dict(), strict=True)
    assert foundation.context_size == 512
    assert student.context_size == 8192
    assert student.profile == "student"
    assert foundation_model.parameter_count() == student_model.parameter_count() == 4458752
    assert foundation_model.parameter_count() == sum(
        tensor.numel() for tensor in foundation_model.state_dict().values()
    ) - foundation_model.embedding.weight.numel()
    torch.testing.assert_close(
        foundation_model.embedding.weight, student_model.embedding.weight, rtol=0, atol=0
    )
    values = torch.randn(1, student.n_heads, student.context_size, student.d_model // student.n_heads)
    rotated = rotary(values, student.rope_base)
    assert rotated.shape == values.shape
    torch.testing.assert_close(values.square().sum(-1), rotated.square().sum(-1), rtol=1e-5, atol=1e-4)
    with pytest.raises(ValueError):
        LanguageConfig(profile="student", context_size=4096)


def test_rmsnorm_preserves_fp16_activation_dtype():
    from mentra.modeling.language import RMSNorm
    values = torch.randn(2, 8, 384, dtype=torch.float16)
    result = RMSNorm(384, 1e-5)(values)
    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
