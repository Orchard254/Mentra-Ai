"""Unit gate: standalone inference with a native checkpoint and no teacher."""
import torch
from mentra.modeling.transformer import MentraLM, ModelConfig
from mentra.artifacts.checkpoints import atomic_torch_save, training_state
from mentra.inference.generate import generate


def test_inference_is_deterministic_without_teacher(tmp_path):
    model = MentraLM(ModelConfig(context_size=16, n_layers=1, n_heads=2, d_model=16))
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "student.pt"
    atomic_torch_save(training_state(model=model, optimizer=optimizer, step=0,
                                     data={}, training={}, best_val_loss=3.0), path)
    a = generate(str(path), "hello", max_new_tokens=2, greedy=True)
    b = generate(str(path), "hello", max_new_tokens=2, greedy=True)
    assert a == b
    assert a.startswith("hello")
