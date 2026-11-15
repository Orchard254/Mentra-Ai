import hashlib
import json

import pytest

from mentra.tokenization.bpe import ByteBPE


def record(text="A small bird sat by the window. A child watched the bird."):
    return {"id": "authored", "text": text, "split": "train", "approved": True,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "license": "CC0-1.0", "provenance": "self-authored test"}


def test_deterministic_frozen_roundtrip_and_fallback(tmp_path):
    a = ByteBPE.fit([record()], vocab_size=280)
    assert a == ByteBPE.fit([record()], vocab_size=280)
    for text in ["", "A small bird", "ng'ombe 🐄 中文 café\n\x00", "<BOS> literally typed"]:
        assert a.decode(a.encode(text)) == text
        assert a.decode(a.encode(text, boundaries=True)) == text
    path = tmp_path / "bpe.json"
    a.save(path)
    a.save(path)
    assert ByteBPE.load(path) == a
    changed = json.loads(path.read_text())
    changed["merges"][0] = [4, 5]
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        ByteBPE.load(path)
    with pytest.raises(ValueError, match="overwrite"):
        a.save(path)


@pytest.mark.parametrize("field,value", [("split", "development"), ("split", "sealed"),
                                        ("approved", False), ("sha256", "bad"), ("license", "")])
def test_reject_eval_and_unverified_sources(field, value):
    doc = record()
    doc[field] = value
    with pytest.raises(ValueError):
        ByteBPE.fit([doc], vocab_size=265)


def test_insufficient_corpus_and_duplicate_ids_fail():
    with pytest.raises(ValueError, match="insufficient"):
        ByteBPE.fit([record("x")])
    with pytest.raises(ValueError, match="duplicate"):
        ByteBPE.fit([record(), record()])
    with pytest.raises(ValueError):
        ByteBPE.fit([record()], vocab_size=100)
