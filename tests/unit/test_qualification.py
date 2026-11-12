"""Qualification predicate and fail-closed control tests (owner review, PR #79)."""
from mentra.evaluation.operations import category_gate, qualification_decision


def test_qualification_requires_two_trained_and_zero_passing_controls():
    # The preregistered rule: at least 2 of 3 trained seeds pass and NO control passes.
    assert qualification_decision([True, True, False], [False, False, False])['qualified'] is True
    assert qualification_decision([True, True, True], [False, False, False])['qualified'] is True
    assert qualification_decision([True, False, False], [False, False, False])['qualified'] is False


def test_a_passing_control_forces_qualification_false():
    # Injection: a control that passes must sink the qualification even with
    # every trained seed passing.
    decision = qualification_decision([True, True, True], [False, True, False])
    assert decision['qualified'] is False
    assert decision['controls_passed'] == 1
    decision = qualification_decision([True, True, False], [True, False, False])
    assert decision['qualified'] is False


def test_missing_control_comparator_fails_closed():
    categories = {'code:Q': {'correct': 160, 'total': 160}}
    # Without a required comparator the category reports beats_control=None.
    open_gate = category_gate(categories, threshold=0.95, min_items=128, control={})
    assert open_gate['categories']['code:Q']['beats_control'] is None
    assert open_gate['categories']['code:Q']['passed'] is True
    # With require_control the missing comparator sinks the category.
    strict = category_gate(categories, threshold=0.95, min_items=128, control={},
                           require_control=True)
    assert strict['categories']['code:Q']['beats_control'] is False
    assert strict['categories']['code:Q']['control_missing'] is True
    assert strict['categories']['code:Q']['passed'] is False
    assert strict['passed'] is False
    assert strict['failed_categories'] == ['code:Q']


def test_require_control_with_full_comparators_matches_existing_behavior():
    categories = {'code:Q': {'correct': 160, 'total': 160},
                  'code:R': {'correct': 120, 'total': 128}}
    strict = category_gate(categories, threshold=0.95, min_items=128,
                           control={'code:Q': 0.25, 'code:R': 0.25},
                           require_control=True)
    assert strict['categories']['code:Q']['passed'] is True
    assert strict['categories']['code:Q']['control_missing'] is False
    assert strict['categories']['code:R']['passed'] is False
    assert strict['failed_categories'] == ['code:R']
