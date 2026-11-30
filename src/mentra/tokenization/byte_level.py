"""Byte-level encoding wrapper for the frozen ByteBPE tokenizer.

Provides individual byte tokens (IDs 4-259) as input/output units without
changing the tokenizer or architecture. BPE merges are bypassed; each UTF-8
byte maps to token ID = byte + 4.
"""
from __future__ import annotations

from .bpe import ByteBPE, SPECIALS, BYTE_OFFSET


class ByteLevelTokenizer:
    """Wraps a frozen ByteBPE tokenizer to provide byte-level encode/decode.

    All tokenizer metadata (sha256, payload, vocab_size) is delegated to the
    wrapped tokenizer so checkpoint integrity is preserved. Only encode() is
    overridden to bypass BPE merges.
    """

    def __init__(self, tokenizer: ByteBPE):
        self._tokenizer = tokenizer

    @property
    def merges(self):
        return self._tokenizer.merges

    @property
    def sources(self):
        return self._tokenizer.sources

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.vocab_size

    @property
    def sha256(self) -> str:
        return self._tokenizer.sha256

    def payload(self) -> dict:
        return self._tokenizer.payload()

    @property
    def vocabulary(self):
        return self._tokenizer.vocabulary

    def encode(self, text: str, *, boundaries: bool = False) -> list[int]:
        ids = [b + BYTE_OFFSET for b in text.encode('utf-8')]
        if boundaries:
            return [SPECIALS['BOS'], *ids, SPECIALS['EOS']]
        return ids

    def decode(self, ids, *, errors: str = 'strict') -> str:
        return self._tokenizer.decode(ids, errors=errors)

    def save(self, path) -> None:
        self._tokenizer.save(path)

    @classmethod
    def load(cls, path) -> 'ByteLevelTokenizer':
        return cls(ByteBPE.load(path))

    @classmethod
    def from_state(cls, state: dict) -> 'ByteLevelTokenizer':
        from ..artifacts.language import tokenizer_from_state
        return cls(tokenizer_from_state(state))

    def statistics(self) -> dict:
        return self._tokenizer.statistics()
