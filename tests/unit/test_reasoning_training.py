from pathlib import Path

from mentra.data.reasoning import PHASES, validate_phase_order
from mentra.tokenization.bpe import ByteBPE


FIXTURE_TOKENIZER = Path(__file__).resolve().parents[1] / "fixtures" / "mentra-frozen-tokenizer.json"


def test_reasoning_phase_contract_matches_canonical_specification():
    assert PHASES == (
        ("intent_recognition", "Intent Recognition"),
        ("conceptual_analysis", "Conceptual Analysis"),
        ("step_by_step_reasoning", "Step-by-Step Reasoning"),
        ("comparative_analysis", "Comparative Analysis"),
        ("validation", "Validation"),
        ("final_answer", "Final Answer"),
    )


def test_frozen_bpe_offsets_match_standard_encoding_and_cover_bytes():
    tokenizer = ByteBPE.load(FIXTURE_TOKENIZER)
    text = "Question:\nWhat is Mentra?\n\nIntent Recognition:\nIdentify the task and constraints.\n"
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



def test_dataset_phase_manifest_requires_exact_ids_keys_labels_and_order():
    valid = [
        {"id": i + 1, "key": key, "label": label}
        for i, (key, label) in enumerate(PHASES)
    ]
    validate_phase_order(valid)
    invalid = [dict(row) for row in valid]
    invalid[1]["label"] = "Knowledge Check"
    import pytest
    with pytest.raises(ValueError, match="canonical specification"):
        validate_phase_order(invalid)
    invalid = [dict(row) for row in valid]
    invalid[0], invalid[1] = invalid[1], invalid[0]
    with pytest.raises(ValueError, match="canonical specification"):
        validate_phase_order(invalid)
    with pytest.raises(ValueError, match="exactly six"):
        validate_phase_order(valid[:-1])



def test_reasoning_record_rejects_stale_phase_headings():
    import pytest

    from mentra.data.reasoning import _validate_record

    record = {
        "record_id": "fixture-001",
        "question": "Explain a simple calculation.",
        "source_document": "fixture.docx",
        "phases": {key: f"Content for {label}." for key, label in PHASES},
        "phase_headings": {key: label.upper() for key, label in PHASES},
    }
    _validate_record(record)
    stale = dict(record)
    stale["phase_headings"] = dict(record["phase_headings"])
    stale["phase_headings"]["intent_recognition"] = "TASK ANALYSIS"
    with pytest.raises(ValueError, match="record phase headings"):
        _validate_record(stale)
