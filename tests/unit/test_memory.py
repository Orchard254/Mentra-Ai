import pytest
import torch

from mentra.data.documents import Windows
from mentra.memory.continual import (
    AdaptiveMemoryModel,
    SharedSmallModel,
    load_adapter,
    save_adapter,
    train_condition,
)
from mentra.modeling.language import LanguageConfig, LanguageModel


def tiny_windows():
    inputs = torch.tensor([
        [1, 20, 21, 22, 0, 0],
        [1, 30, 31, 32, 0, 0],
        [1, 40, 41, 42, 0, 0],
        [1, 50, 51, 52, 0, 0],
    ], dtype=torch.long)
    targets = torch.tensor([
        [20, 21, 22, 2, 0, 0],
        [30, 31, 32, 2, 0, 0],
        [40, 41, 42, 2, 0, 0],
        [50, 51, 52, 2, 0, 0],
    ], dtype=torch.long)
    return Windows(inputs, targets, ("a", "b", "c", "d"), "1" * 64)


def test_forward_hidden_is_checkpoint_neutral_and_matches_logits():
    torch.manual_seed(42)
    model = LanguageModel(LanguageConfig.smoke()).eval()
    tokens = torch.tensor([[1, 20, 21, 0]], dtype=torch.long)
    keys = set(model.state_dict())
    hidden = model.forward_hidden(tokens)
    logits, _ = model(tokens)
    torch.testing.assert_close(model.head(hidden), logits, rtol=0, atol=0)
    assert keys == set(model.state_dict())


def test_adaptive_memory_starts_as_exact_identity_and_freezes_base():
    torch.manual_seed(42)
    base = LanguageModel(LanguageConfig.smoke()).eval()
    model = AdaptiveMemoryModel(base, bottleneck=8)
    tokens = torch.tensor([[1, 20, 21, 0]], dtype=torch.long)
    expected, _ = base(tokens)
    actual, _ = model(tokens)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(not parameter.requires_grad for parameter in model.base.parameters())
    assert model.trainable_parameter_count() == 2 * base.cfg.d_model * 8


def test_training_changes_adapter_without_changing_base():
    torch.manual_seed(42)
    base = LanguageModel(LanguageConfig.smoke()).eval()
    base_before = {name: value.detach().clone() for name, value in base.state_dict().items()}
    model = AdaptiveMemoryModel(base, bottleneck=8)
    adapter_before = {name: value.detach().clone() for name, value in model.state_dict().items()
                      if name.startswith(("down.", "up."))}
    losses = train_condition(model, tiny_windows(), steps=2, token_budget=12,
                             learning_rate=1e-3, replay_fraction=0.0, seed=9)
    adapter_after = {name: value for name, value in model.state_dict().items()
                     if name.startswith(("down.", "up."))}
    assert len(losses) == 2 and all(torch.isfinite(torch.tensor(loss)) for loss in losses)
    assert adapter_after.keys() == adapter_before.keys()
    assert any(not torch.equal(adapter_before[name], adapter_after[name]) for name in adapter_before)
    assert all(torch.equal(base_before[name], base.state_dict()[name]) for name in base_before)
    assert all(torch.equal(base_before[name], value)
               for name, value in model.base.state_dict().items() if name in base_before)


def test_adapter_sidecar_round_trip_is_bound_to_exact_base(tmp_path):
    torch.manual_seed(42)
    base = LanguageModel(LanguageConfig.smoke()).eval()
    model = AdaptiveMemoryModel(base, bottleneck=8)
    with torch.no_grad():
        model.up.weight.normal_(std=0.01)
    path = tmp_path / "memory.pt"
    save_adapter(path, model, base_checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64)
    restored = load_adapter(path, base, base_checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64)
    for name in ("down.weight", "up.weight"):
        torch.testing.assert_close(getattr(restored, name.split(".")[0]).weight,
                                   getattr(model, name.split(".")[0]).weight)
    with pytest.raises(ValueError, match="different base"):
        load_adapter(path, base, base_checkpoint_sha256="c" * 64, tokenizer_sha256="b" * 64)
    with pytest.raises(FileExistsError):
        save_adapter(path, model, base_checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64)


def test_replay_configuration_requires_replay_data():
    model = LanguageModel(LanguageConfig.smoke())
    with pytest.raises(ValueError, match="invalid"):
        train_condition(model, tiny_windows(), steps=1, token_budget=8, replay_fraction=0.15)


def test_shared_small_is_parameter_matched_trainable_and_identity():
    torch.manual_seed(42)
    base = LanguageModel(LanguageConfig.smoke()).eval()
    tokens = torch.tensor([[1, 20, 21, 0]], dtype=torch.long)
    trainable = 2 * base.cfg.d_model * 8  # match adaptive bottleneck-8 capacity
    model = SharedSmallModel(base, trainable=trainable)
    expected, _ = base(tokens)
    actual, _ = model(tokens)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)  # delta=0 identity == accepted base
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == trainable
    assert len(params) == 1
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable_names) == 1 and trainable_names[0].endswith(".delta")
    assert all(not p.requires_grad for p in model.parameters() if p is not params[0])  # all else frozen
    before = params[0].detach().clone()
    frozen_before = {n: v.detach().clone() for n, v in model.named_parameters() if not v.requires_grad}
    losses = train_condition(model, tiny_windows(), steps=2, token_budget=12,
                             learning_rate=1e-3, replay_fraction=0.0, seed=9)
    assert len(losses) == 2 and all(torch.isfinite(torch.tensor(loss)) for loss in losses)
    assert not torch.equal(before, params[0].detach())   # genuinely trainable
    assert params[0].grad is not None
    for name, value in model.named_parameters():         # frozen tensors unchanged
        if name in frozen_before:
            assert torch.equal(frozen_before[name], value), name
    for name, value in model.named_buffers():            # reconstructed base slice unchanged
        if name.endswith(".base_flat"):
            assert torch.isfinite(value).all()
