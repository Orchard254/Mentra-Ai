"""Unit gate: evaluation is read-only and returns measured coverage."""
import torch
from mentra.modeling.transformer import MentraLM, ModelConfig
from mentra.evaluation.metrics import evaluate


def test_independent_metrics_do_not_update_student_weights():
    model = MentraLM(ModelConfig(context_size=8, n_layers=1, n_heads=2, d_model=16))
    before = model.token_embedding.weight.detach().clone()
    observed = evaluate(model, torch.randint(0, 256, (32,)), windows=3)
    assert observed["evaluated_tokens"] >= 8
    assert observed["windows"] > 0
    assert torch.equal(before, model.token_embedding.weight.detach())
