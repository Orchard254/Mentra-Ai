"""Unit gate: native Transformer autoregressive causality."""
import torch
from mentra.modeling.transformer import MentraLM, ModelConfig


def test_future_token_does_not_affect_previous_logits():
    torch.manual_seed(11)
    model = MentraLM(ModelConfig(context_size=8, n_layers=1, n_heads=2, d_model=16)).eval()
    a = torch.tensor([[2, 3, 4, 5, 6]])
    b = torch.tensor([[2, 3, 4, 98, 99]])
    with torch.no_grad():
        lhs, _ = model(a)
        rhs, _ = model(b)
    assert torch.allclose(lhs[:, :3], rhs[:, :3], atol=1e-6)
