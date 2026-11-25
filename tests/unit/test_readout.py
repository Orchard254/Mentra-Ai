"""Unit gate for the opt-in neural copy readout (additive; default sampling unchanged)."""
import torch

from mentra.inference.language import (BindingReadout, CopyReadout, bind_with_readout,
                                       copy_with_readout, retrieve_and_copy, sample)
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


def test_binding_readout_read_shape_and_delegation():
    d = LanguageConfig.foundation().d_model
    readout = BindingReadout(d)
    subject = torch.randn(1, d)
    passage = torch.randn(1, 5, d)
    logits = readout.read(subject, passage)
    assert logits.shape == (1, 2)
    assert bool(torch.isfinite(logits).all())

    model = LanguageModel(LanguageConfig.foundation()); model.eval()
    tokenizer = _ascii_tokenizer()
    from mentra.artifacts.language import weights_digest
    readout.parent_weights_sha256 = weights_digest(model)
    plain = "Is blik in the aerial group?"
    assert bind_with_readout(model, tokenizer, plain, readout, max_new_tokens=2) == \
        sample(model, tokenizer, plain, max_new_tokens=2)


def test_binding_readout_cue_emits_base_answer_tokens():
    model = LanguageModel(LanguageConfig.foundation()); model.eval()
    tokenizer = _ascii_tokenizer()
    readout = BindingReadout(LanguageConfig.foundation().d_model)
    from mentra.artifacts.language import weights_digest
    readout.parent_weights_sha256 = weights_digest(model)
    prompt = ("BIND Is blik in the aerial group? IN: blik is a young wren. The wren is a "
              "glide. The glide is in the aerial group. chom is a young thorn. The thorn "
              "is a drift. The drift is in the damp group.")
    out = bind_with_readout(model, tokenizer, prompt, readout)
    assert out["terminated"] is True
    assert out["token_ids"][-1] == SPECIALS["EOS"]
    assert out["token_ids"][:-1] in (tokenizer.encode("yes."), tokenizer.encode("no."))


def test_binding_readout_rejects_parent_mismatch():
    model = LanguageModel(LanguageConfig.foundation()); model.eval()
    tokenizer = _ascii_tokenizer()
    readout = BindingReadout(LanguageConfig.foundation().d_model)
    readout.parent_weights_sha256 = "0" * 64
    prompt = "BIND Is x in the y group? IN: x is a young p. The p is a c. The c is in the y group."
    try:
        bind_with_readout(model, tokenizer, prompt, readout)
    except ValueError:
        return
    raise AssertionError("mismatched binding parent digest was not rejected")
