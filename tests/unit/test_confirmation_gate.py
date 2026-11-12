"""Frozen confirmation scorer: candidates must match development evidence.

Issue #80 item 5: the frozen confirmation must fail closed when the scored
checkpoint is not byte-identical to the development candidate, even if every
score is perfect. The predicate lives in `research/f1-confirmation/confirm.py`;
this test binds it with a truth table. The already-recorded F1 confirmation
remains valid (every arm matched); future confirmation workflows re-freeze a
protocol whose runner hash includes this rule.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIRM = ROOT / 'research' / 'f1-confirmation' / 'confirm.py'


def _load():
    spec = importlib.util.spec_from_file_location('f1_confirm', CONFIRM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_true_passes():
    confirm = _load()
    assert confirm.confirmation_candidate_pass(
        gate_passed=True, learned_mapping=True, fully_verified=True,
        terminated=True, diagnosis_passed=True,
        matches_development_candidate=True) is True


def test_a_mismatched_candidate_fails_closed_even_with_perfect_scores():
    confirm = _load()
    assert confirm.confirmation_candidate_pass(
        gate_passed=True, learned_mapping=True, fully_verified=True,
        terminated=True, diagnosis_passed=True,
        matches_development_candidate=False) is False


def test_every_single_false_input_fails_the_candidate():
    confirm = _load()
    base = dict(gate_passed=True, learned_mapping=True, fully_verified=True,
                terminated=True, diagnosis_passed=True,
                matches_development_candidate=True)
    for key in list(base):
        broken = dict(base, **{key: False})
        assert confirm.confirmation_candidate_pass(**broken) is False, key
