"""Disposable V2 fixtures: never accepted students or sealed examinations."""
import hashlib
from pathlib import Path

import pytest

from mentra.data.documents import assigned_split, load_documents, select
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train


def make_records(count: int = 29) -> list[dict]:
    """Deterministic synthetic smoke corpus (replaces the deleted authored fixture).

    IDs use the mentra-v2-split-42 family so the stage/split assignments match
    assigned_split() across all generated documents.
    """
    topics = [
        ("letters", "Letter sounds and shapes"),
        ("sentences", "Matching words and phrases"),
        ("stories", "Small connected stories"),
        ("paragraphs", "Short connected paragraphs"),
    ]
    records = []
    for index in range(count):
        stage, theme = topics[index % len(topics)]
        family = f"synthetic:S0-{index:02d}"
        split = assigned_split(family)
        identity = f"smoke-{index:03d}"
        text = (
            f"{theme}\n\nLesson: {theme} practice number {index}.\n"
            f"Question: Solve the {theme.lower()} exercise {index}.\nAnswer: solution {index}\n\n"
            f"Explanation: This short example pairs the letters with their sounds."
        )
        records.append({
            "id": identity, "stage": stage, "family": family, "template_family": f"{family}-template",
            "version": "test-v1", "language": "en", "license": "CC0-1.0",
            "provenance": "synthetic test fixture for mentra", "source_line": index + 1,
            "source_file": "tests/conftest.py", "source_branch_commit": "1" * 40,
            "source_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "storage_location": "tests/conftest.py",
            "source_kind": "lesson",
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text": text,
            "approved": True,
            "consent": "test consent receipt",
            "split": split,
            "stage_mapping_reason": "test fixture",
            "original_stage": stage,
        })
    return records


@pytest.fixture
def language_fixture():
    records = make_records()
    tokenizer = ByteBPE.fit(select(records, 'train'), vocab_size=270)
    return records, tokenizer


@pytest.fixture
def trained_language(language_fixture, tmp_path):
    records, tokenizer = language_fixture
    report = train(records, tokenizer, tmp_path / 'trained', LanguageOptions(
        profile='smoke', sequence_length=16, total_steps=4, eval_every=4))
    return records, tokenizer, report
