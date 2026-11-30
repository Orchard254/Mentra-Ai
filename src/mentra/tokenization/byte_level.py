"""Byte-level encoding wrapper for the frozen ByteBPE tokenizer.

Provides individual byte tokens (IDs 4-259) as input/output units without
changing the tokenizer or architecture. BPE merges are bypassed; each UTF-8
byte maps to token ID = byte + 4.
"""
from __future__ import annotations

import math

import torch
from torch import nn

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


# Byte-level constants
BYTE_TOKEN_START = 4   # first byte token (byte 0 -> token 4)
BYTE_TOKEN_END = 260   # one past last byte token (byte 255 -> token 259)
MERGE_TOKEN_START = 260  # first BPE merge token
EOS_TOKEN = SPECIALS['EOS']  # 2
BOS_TOKEN = SPECIALS['BOS']  # 1
PAD_TOKEN = SPECIALS['PAD']  # 0
DOCSEP_TOKEN = SPECIALS['DOCSEP']  # 3


@torch.no_grad()
def sample_bytes(model, tokenizer, prompt: str, *, max_new_tokens: int = 40,
                 seed: int = 42, temperature: float = 1.0, greedy: bool = True) -> dict:
    """Sample with output restricted to byte tokens (4-259) and EOS.

    Unlike the standard sample(), this masks all BPE merge tokens (260-4095)
    so that generation is strictly byte-by-byte. Only byte tokens and the EOS
    terminator can be emitted. UTF-8 validity is not enforced beyond ASCII;
    multibyte character handling is deferred to a later phase.
    """
    if not 0 <= max_new_tokens <= 4096 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('invalid sampling budget/temperature')

    # Use the wrapper's encode (byte-level, no merges)
    ids = [BOS_TOKEN, *tokenizer.encode(prompt)]
    rng = torch.Generator().manual_seed(seed)
    generated = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            tokens = torch.tensor([ids[-model.cfg.context_size:]], dtype=torch.long)
            logits = model(tokens)[0][0, -1].clone()
            # Mask specials: PAD, BOS, DOCSEP (allow EOS for termination)
            logits[[PAD_TOKEN, BOS_TOKEN, DOCSEP_TOKEN]] = -torch.inf
            # Mask all BPE merge tokens (260-4095) — only byte tokens allowed
            if MERGE_TOKEN_START < tokenizer.vocab_size:
                logits[MERGE_TOKEN_START:tokenizer.vocab_size] = -torch.inf
            # Mask beyond vocab
            logits[tokenizer.vocab_size:] = -torch.inf
            # Mask continuation bytes as first byte (same as standard sample)
            # For simplicity in ASCII-only mode, mask raw continuation bytes
            # when no lead byte has been emitted yet
            continuation_ids = [BYTE_TOKEN_START + byte for byte in range(0x80, 0xC0)]
            # Only mask if we're at a position where a lead byte is expected
            # (i.e., the last generated token is not a continuation byte)
            raw = bytearray()
            for token_id in generated:
                if BYTE_TOKEN_START <= token_id < BYTE_TOKEN_END:
                    raw.extend(bytes([token_id - BYTE_TOKEN_START]))
            index = len(raw) - 1
            continuation = 0
            while index >= 0 and 0x80 <= raw[index] <= 0xBF:
                continuation += 1
                index -= 1
            if index >= 0:
                lead = raw[index]
                if 0xC2 <= lead <= 0xDF:
                    expected = 1
                elif 0xE0 <= lead <= 0xEF:
                    expected = 2
                elif 0xF0 <= lead <= 0xF4:
                    expected = 3
                else:
                    expected = 0
                if expected > 0 and continuation >= expected:
                    # Complete character emitted; next must be a lead byte or ASCII
                    logits[continuation_ids] = -torch.inf
            else:
                # No bytes yet; mask continuation bytes
                logits[continuation_ids] = -torch.inf

            next_id = int(logits.argmax()) if greedy else int(torch.multinomial(
                torch.softmax(logits / temperature, dim=-1), 1, generator=rng))
            generated.append(next_id)
            ids.append(next_id)
            if next_id == EOS_TOKEN:
                break
    finally:
        model.train(was_training)
    return {'prompt': prompt, 'continuation': tokenizer.decode(generated, errors='replace'),
            'token_ids': generated, 'seed': seed, 'greedy': greedy, 'temperature': temperature,
            'max_new_tokens': max_new_tokens, 'terminated': bool(generated and generated[-1] == EOS_TOKEN),
            'tokenizer_sha256': tokenizer.sha256, 'source': 'byte-level character generation'}
