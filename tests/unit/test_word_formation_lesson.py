"""Focused gates for the canonical word-formation lesson."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import word_formation_lesson as lesson
from src.mentra.data.documents import load_documents
from word_formation_data import derived


def test_random_control_changes_derived_words_without_breaking_rows():
    rows = [row for row in load_documents(ROOT / 'datasets/curricula/word_formation/train.jsonl')
            if derived(row['family_id'].split(':', 1)[1]) in row['text']
            and derived(row['family_id'].split(':', 1)[1]) != row['family_id'].split(':', 1)[1]]
    by_root = {}
    for row in rows:
        by_root.setdefault(row['family_id'].split(':', 1)[1], []).append(row)
    selected = [by_root[root][0] for root in sorted(by_root)[:5]]
    # Pick a formation row for each root so the derived word is present.
    selected = [next(row for row in by_root[root] if 'formation' in row['component'])
                for root in sorted(by_root)[:5]]
    original = [row['text'] for row in selected]
    changed = lesson.randomize_derived_words([dict(row) for row in selected], 27182)
    assert all(changed[i]['text'] != original[i] for i in range(len(selected)))
    for row in changed:
        assert row['sha256'] == __import__('hashlib').sha256(row['text'].encode()).hexdigest()


def test_lesson_cannot_promote_or_change_architecture():
    source = Path(lesson.__file__).read_text()
    for forbidden in ('record_decision', 'LanguageConfig.smoke', 'weights_only=False'):
        assert forbidden not in source
    assert 'no_ledger' in source and 'allow_new_sources_with_frozen_tokenizer=True' in source
    assert 'answer_masked=True' in source
    assert 'allow_new_sources_with_frozen_tokenizer=True' in source


def test_lesson_files_exist():
    assert (ROOT / 'research/PRODUCTIVE_WORD_FORMATION_LESSON_PLAN.md').is_file()
    assert (ROOT / 'scripts/run_word_formation_lesson.py').is_file()
