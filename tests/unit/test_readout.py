"""Unit gate for the opt-in neural copy readout (additive; default sampling unchanged)."""
import torch

from mentra.inference.language import CopyReadout, copy_with_readout, sample
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import SPECIALS, ByteBPE

from test_inference import _ascii_tokenizer


def test_copy_readout_emits_cued_tokens_and_delegates_without_cue():
    model = LanguageModel(LanguageConfig.foundation())
    model.eval()
    tokenizer = _ascii_tokenizer()
    readout = CopyReadout(LanguageConfig.foundation().d_model, 2)
    # cue present: two cued tokens plus EOS, terminated
    out = copy_with_readout(model, tokenizer, "COPY ab", readout)
    assert out["token_ids"][-1] == SPECIALS["EOS"]
    assert out["terminated"] is True
    assert len(out["token_ids"]) == 3
    # no cue: delegate to default sample (identical result)
    a = copy_with_readout(model, tokenizer, "hello", readout, max_new_tokens=2)
    b = sample(model, tokenizer, "hello", max_new_tokens=2)
    assert a == b
