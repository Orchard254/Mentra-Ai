"""Focused test for the targeted test runner."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import run_affected_tests as runner


def test_source_mapping():
    assert runner.test_for_source(Path('src/mentra/data/documents.py')) == \
        ROOT / 'tests/unit/test_data.py'
    assert runner.test_for_source(Path('scripts/word_formation_data.py')) == \
        ROOT / 'tests/unit/test_word_formation_data.py'
    assert runner.test_for_source(Path('tests/unit/test_word_formation_data.py')) == \
        ROOT / 'tests/unit/test_word_formation_data.py'
    assert runner.test_for_source(Path('research/PLAN.md')) is None


def test_runner_selects_existing_tests_only():
    test = runner.test_for_source(Path('scripts/word_formation_data.py'))
    assert test is not None and test.exists()
