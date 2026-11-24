"""Unit gate for the opt-in neural copy readout (additive; default sampling unchanged)."""
import torch

from mentra.inference.language import CopyReadout, copy_with_readout, retrieve_and_copy, sample
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import SPECIALS, ByteBPE

from test_inference import _ascii_tokenizer


def test_copy_readout_emits_cued_tokens_and_delegates_without_cue():
    model = LanguageModel(LanguageConfig.foundation())
    model.eval()
    tokenizer = _ascii_tokenizer()
    readout = CopyReadout(LanguageConfig.foundation().d_model, 2)
    # give the readout a parent digest matching the model so the mandatory check passes
    from mentra.artifacts.language import weights_digest
    readout.parent_weights_sha256 = weights_digest(model)
    out = copy_with_readout(model, tokenizer, "COPY ab", readout)
    assert out["token_ids"][-1] == SPECIALS["EOS"]
    assert out["terminated"] is True
    assert len(out["token_ids"]) == 3
    a = copy_with_readout(model, tokenizer, "hello", readout, max_new_tokens=2)
    b = sample(model, tokenizer, "hello", max_new_tokens=2)
    assert a == b


def test_retrieve_and_copy_delegates_without_cue():
    model = LanguageModel(LanguageConfig.foundation()); model.eval()
    tokenizer = _ascii_tokenizer()
    readout = CopyReadout(LanguageConfig.foundation().d_model, 2)
    from mentra.artifacts.language import weights_digest
    readout.parent_weights_sha256 = weights_digest(model)
    p = "Write a short SMS to mother about cat."
    assert retrieve_and_copy(model, tokenizer, p, readout, max_new_tokens=2) == sample(model, tokenizer, p, max_new_tokens=2)


def test_copy_readout_rejects_parent_mismatch():
    model = LanguageModel(LanguageConfig.foundation())
    model.eval()
    tokenizer = _ascii_tokenizer()
    readout = CopyReadout(LanguageConfig.foundation().d_model, 2)
    readout.parent_weights_sha256 = "0" * 64
    try:
        copy_with_readout(model, tokenizer, "COPY ab", readout)
    except ValueError:
        return
    raise AssertionError("mismatched parent digest was not rejected")
