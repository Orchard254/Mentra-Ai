"""Artifact-free checks for the read-only positive-control investigation."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import binding_positive_control_probe as control


def test_minimal_pairs_come_from_both_answer_classes():
    pairs = control.build_pairs(8)
    assert pairs
    for passage, subject, yes_group, no_group in pairs:
        assert yes_group != no_group
        assert passage and subject


def test_prompt_uses_training_answer_line_format():
    prompt = control.prompt_for('a passage', 'alpha', 'animal')
    assert prompt == 'a passage Is alpha in the animal group?\n'
