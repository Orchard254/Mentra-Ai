from pathlib import Path

from mentra.tokenization.bpe import ByteBPE


FIXTURE_TOKENIZER = Path(__file__).resolve().parents[1] / "fixtures" / "mentra-frozen-tokenizer.json"


def test_frozen_bpe_offsets_match_standard_encoding_and_cover_bytes():
    tokenizer = ByteBPE.load(FIXTURE_TOKENIZER)
    text = "Question:\nWhat is Mentra?\n\nIntent Recognition:\nIdentify the task.\n"
    ids, offsets = tokenizer.encode_with_offsets(text, boundaries=True)
    assert ids == tokenizer.encode(text, boundaries=True)
    assert len(ids) == len(offsets)
    raw = text.encode("utf-8")
    for token, (start, end) in zip(ids[1:-1], offsets[1:-1]):
        assert tokenizer.vocabulary[token] == raw[start:end]
    assert offsets[0] == (0, 0)
    assert offsets[-1] == (len(raw), len(raw))


def test_optimized_bpe_matches_original_ranked_merge_semantics():
    tokenizer = ByteBPE.load(FIXTURE_TOKENIZER)
    samples = ["aaaaaaa", "abababab", "Mentra — Nairobi 🧠", "the quick brown fox " * 4]
    for text in samples:
        ids = [value + 4 for value in text.encode("utf-8")]
        for replacement, pair in enumerate(tokenizer.merges, start=260):
            merged = []
            index = 0
            while index < len(ids):
                if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                    merged.append(replacement)
                    index += 2
                else:
                    merged.append(ids[index])
                    index += 1
            ids = merged
        assert tokenizer.encode(text, boundaries=True) == [1, *ids, 2]
