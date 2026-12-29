"""Guard CPU/CUDA checkpoint identity for the native tied-weight student."""
import hashlib
import io
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from mentra.artifacts.language import load, save, weights_digest
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import ByteBPE
from mentra.training.runtime import make_grad_scaler


def legacy_digest(tensors):
    stream = io.BytesIO()
    torch.save(dict(sorted(tensors.items())), stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def test_cpu_identity_and_distinct_storage(tmp_path):
    model = LanguageModel(LanguageConfig.student())
    expected = legacy_digest(model.state_dict())
    assert weights_digest(model) == expected
    # Emulate separate CUDA-to-host transfers without requiring a GPU.
    model.head.weight = torch.nn.Parameter(model.embedding.weight.detach().clone())
    assert legacy_digest(model.state_dict()) != expected
    assert weights_digest(model) == expected
    tokenizer = ByteBPE.load(Path(__file__).resolve().parents[1] / "fixtures/mentra-frozen-tokenizer.json")
    restored = LanguageModel(model.cfg)
    state = dict(schema="mentra-native-v2", config=asdict(model.cfg), tokenizer=tokenizer.payload(),
                 tokenizer_sha256=tokenizer.sha256, model=model.state_dict(), weights_sha256=expected,
                 optimizer=torch.optim.AdamW(restored.parameters()).state_dict(), step=0, global_step=0,
                 tokens=0, cpu_rng=torch.get_rng_state(), sampler_rng=torch.get_rng_state(), python_rng=(),
                 protocol=dict(profile="student", total_steps=500, sequence_length=512), sources={},
                 loss_history=[], parent=None, lesson_id="test", initial_weights_sha256=expected,
                 hardware={}, sampling_manifest={})
    assert load(save(state, tmp_path))["weights_sha256"] == expected
    with torch.no_grad():
        model.head.weight[0, 0] += 1
    with pytest.raises(ValueError, match="tied embedding"):
        weights_digest(model)
    with torch.no_grad():
        model.embedding.weight.copy_(model.head.weight)
    with pytest.raises(ValueError, match="checkpoint weight hash mismatch"):
        save(state, tmp_path)
    assert not make_grad_scaler(False).is_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA round trip")
def test_real_cuda_digest():
    model = LanguageModel(LanguageConfig.student())
    expected = weights_digest(model)
    assert weights_digest(model.cuda()) == expected
    assert weights_digest(model.cpu()) == expected
