"""Focused gates for the character pilot lesson script."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import character_pilot_lesson as cpl


def test_no_promotion_or_ledger_write():
    source = Path(cpl.__file__).read_text()
    for forbidden in ('record_decision', 'accepted(', 'ledger_lock', 'promote'):
        assert forbidden not in source, f'forbidden token: {forbidden}'


def test_uses_byte_level_wrapper():
    source = Path(cpl.__file__).read_text()
    assert 'ByteLevelTokenizer' in source
    assert 'sample_bytes' in source


def test_supports_control_arm():
    source = Path(cpl.__file__).read_text()
    assert '--control' in source
    assert 'character_pilot_control' in source


def test_accepted_weights_frozen():
    assert cpl.ACCEPTED_WEIGHTS == 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'


def test_answer_masked():
    # The script should use answer_masked=True (supervise only the answer)
    source = Path(cpl.__file__).read_text()
    assert 'answer_masked=True' in source


def test_space_not_stripped_in_evaluator():
    """The evaluator must not strip spaces, or space generation cannot be scored."""
    source = Path(cpl.__file__).read_text()
    # The expected line must not use .strip() (which removes leading space)
    import re
    # Find the exact_match function
    assert "expected = lines[-1]" in source, "expected must preserve spaces"
    assert "expected = lines[-1].strip()" not in source, "strip() on expected removes spaces"
