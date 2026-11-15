"""Disposable V2 fixtures: never accepted students or sealed examinations."""
from pathlib import Path

import pytest

from mentra.data.documents import load_documents, select
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train


@pytest.fixture
def language_fixture():
    records = load_documents(Path(__file__).resolve().parents[1] / 'tests/fixtures/legacy/language/authored.jsonl')
    tokenizer = ByteBPE.fit(select(records, 'train'), vocab_size=270)
    return records, tokenizer


@pytest.fixture
def trained_language(language_fixture, tmp_path):
    records, tokenizer = language_fixture
    report = train(records, tokenizer, tmp_path / 'trained', LanguageOptions(
        profile='smoke', sequence_length=16, total_steps=4, eval_every=4))
    return records, tokenizer, report
