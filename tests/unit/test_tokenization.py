"""Unit gate: tokenizer contract."""
from mentra.tokenization.byte import ByteTokenizer


def test_utf8_roundtrip_and_raw_byte_vocabulary():
    tokenizer = ByteTokenizer()
    text = "Mentra — Nairobi 🧠"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.encode("A") == [65]
    assert tokenizer.vocab_size == 256
