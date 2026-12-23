"""Unit gate: standalone inference with a native checkpoint and no teacher."""
import hashlib

import torch
from mentra.modeling.transformer import MentraLM, ModelConfig
from mentra.artifacts.checkpoints import atomic_torch_save, training_state
from mentra.inference.generate import generate
from mentra.inference.language import _utf8_continuation_needed, _sample_raw, sample
from mentra.tokenization.bpe import ByteBPE


def _ascii_tokenizer():
    text = "hello world abc"
    source = {
        "id": "inference-unit", "text": text, "split": "train", "approved": True,
        "license": "CC0-1.0", "provenance": "authored unit fixture",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    return ByteBPE.fit([source], vocab_size=270)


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


def test_utf8_continuation_byte_is_only_allowed_after_a_lead_byte():
    tokenizer = _ascii_tokenizer()
    lead = 4 + 0xC3
    continuation = 4 + 0xA9
    assert tokenizer.vocabulary[lead] == b"\xc3"
    assert tokenizer.vocabulary[continuation] == b"\xa9"
    assert _utf8_continuation_needed(tokenizer, [4 + 0x41]) is False
    assert _utf8_continuation_needed(tokenizer, [lead]) is True
    assert _utf8_continuation_needed(tokenizer, [lead, continuation]) is False


def test_greedy_sample_never_starts_with_a_raw_utf8_continuation_byte():
    tokenizer = _ascii_tokenizer()

    class ContinuationBiasedModel:
        training = False
        cfg = type("Cfg", (), {"context_size": 16})()

        def train(self, mode):
            self.training = bool(mode)

        def eval(self):
            self.training = False

        def __call__(self, tokens):
            logits = torch.zeros(1, tokens.shape[1], tokenizer.vocab_size)
            logits[0, -1, 4 + 0x9F] = 10.0
            return (logits,)

    result = sample(ContinuationBiasedModel(), tokenizer, "Question:", max_new_tokens=3, greedy=True)
    assert result["token_ids"]
    assert all(not (0x80 <= token - 4 <= 0xBF) for token in result["token_ids"])
    assert "\ufffd" not in result["continuation"]



def test_candidate_sampler_accepts_full_trajectory_generation_budget():
    tokenizer = _ascii_tokenizer()

    class EndImmediatelyModel:
        training = False
        cfg = type("Cfg", (), {"context_size": 16})()

        def train(self, mode):
            self.training = bool(mode)

        def eval(self):
            self.training = False

        def __call__(self, tokens):
            logits = torch.zeros(1, tokens.shape[1], tokenizer.vocab_size)
            logits[0, -1, 2] = 10.0
            return (logits,)

    for prompt in ("Question:", "Question:\n"):
        result = sample(
            EndImmediatelyModel(), tokenizer, prompt,
            max_new_tokens=7000, greedy=True,
        )
        assert result["terminated"] is True
        assert result["token_ids"][0] != 2
        assert result["token_ids"][-1] == 2
