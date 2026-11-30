"""Focused gates for the byte-level tokenizer wrapper."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.mentra.tokenization.bpe import ByteBPE
from src.mentra.tokenization.byte_level import ByteLevelTokenizer, BYTE_OFFSET, SPECIALS


def _make_tokenizer():
    # Minimal ByteBPE with no merges (just bytes)
    from src.mentra.tokenization.bpe import digest
    # Create a minimal tokenizer using fit with a tiny corpus
    docs = [{'id': 't1', 'text': 'abc', 'license': 'MIT', 'provenance': 'test',
             'sha256': __import__('hashlib').sha256(b'abc').hexdigest(),
             'split': 'train', 'approved': True}]
    tok = ByteBPE.fit(docs, vocab_size=260)
    return tok


def test_byte_level_encode_bypasses_merges():
    tok = _make_tokenizer()
    wrapper = ByteLevelTokenizer(tok)
    # Even though BPE might merge 'ab', byte-level should keep them separate
    ids = wrapper.encode('ab', boundaries=False)
    assert ids == [ord('a') + 4, ord('b') + 4], f'got {ids}'


def test_byte_level_encode_with_boundaries():
    tok = _make_tokenizer()
    wrapper = ByteLevelTokenizer(tok)
    ids = wrapper.encode('ab', boundaries=True)
    assert ids[0] == 1  # BOS
    assert ids[-1] == 2  # EOS
    assert ids[1:-1] == [ord('a') + 4, ord('b') + 4]


def test_byte_level_decode_round_trips():
    tok = _make_tokenizer()
    wrapper = ByteLevelTokenizer(tok)
    text = 'Hello, World!'
    ids = wrapper.encode(text)
    decoded = wrapper.decode(ids)
    assert decoded == text


def test_byte_level_preserves_tokenizer_sha():
    tok = _make_tokenizer()
    wrapper = ByteLevelTokenizer(tok)
    assert wrapper.sha256 == tok.sha256
    assert wrapper.vocab_size == tok.vocab_size
    assert wrapper.payload() == tok.payload()


def test_byte_level_single_char():
    tok = _make_tokenizer()
    wrapper = ByteLevelTokenizer(tok)
    for ch in 'abcdefghijklmnopqrstuvwxyz':
        ids = wrapper.encode(ch)
        assert ids == [ord(ch) + 4], f'{ch} -> {ids}'
        assert wrapper.decode(ids) == ch
