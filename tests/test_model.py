import pytest
import torch

from mentra.model import MentraLM, ModelConfig
from mentra.tokenizer import ByteTokenizer
from mentra.train import sample_batch


def tiny_model() -> MentraLM:
    torch.manual_seed(0)
    return MentraLM(ModelConfig(context_size=16, n_layers=1, n_heads=2, d_model=32))


def test_tokenizer_roundtrip_unicode():
    tokenizer = ByteTokenizer()
    message = "Mentra can learn. Habari! 🐄"
    assert tokenizer.decode(tokenizer.encode(message)) == message


def test_model_shapes_and_finite_loss():
    model = tiny_model()
    x = torch.randint(0, 256, (2, 8))
    logits, loss = model(x, x)
    assert logits.shape == (2, 8, 256)
    assert torch.isfinite(loss)


def test_training_step_changes_weights():
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    x = torch.randint(0, 256, (2, 8))
    before = model.token_embedding.weight.detach().clone()
    _, loss = model(x, x)
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, model.token_embedding.weight)


def test_causality_no_future_token_leakage():
    model = tiny_model().eval()
    prefix = torch.tensor([[4, 8, 15, 16]], dtype=torch.long)
    a = torch.cat((prefix, torch.tensor([[23, 42]])), dim=1)
    b = torch.cat((prefix, torch.tensor([[90, 91]])), dim=1)
    with torch.no_grad():
        logits_a, _ = model(a)
        logits_b, _ = model(b)
    assert torch.allclose(logits_a[:, :4], logits_b[:, :4], atol=1e-6)


def test_generation_shape():
    model = tiny_model()
    x = torch.tensor([[65, 66]], dtype=torch.long)
    out = model.generate(x, max_new_tokens=5)
    assert out.shape == (1, 7)


def test_invalid_context_rejected():
    model = tiny_model()
    with pytest.raises(ValueError, match="context"):
        model(torch.zeros((1, 17), dtype=torch.long))


def test_batch_sampling_shapes():
    data = torch.arange(100, dtype=torch.long)
    x, y = sample_batch(data, batch_size=3, context_size=16, device="cpu")
    assert x.shape == y.shape == (3, 16)
    assert torch.equal(x[:, 1:], y[:, :-1])
