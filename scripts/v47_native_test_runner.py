"""Fail closed unless all nine actual native V47 integration tests execute.

A successful unittest-discover process with zero tests, missing tests, or
skipped tests must never be accepted as a native evidence gate.
"""
import sys
import unittest

EXPECTED_NATIVE_TESTS = 9
EXPECTED_CASE_IDS = frozenset((
    'test_original_source_is_qualified',
    'test_positions_are_inferred_not_hardcoded',
    'test_native_reader_capacity_and_frozen_weights',
    'test_training_uses_original_teacher_budget',
    'test_main_native_50step_repair_chain',
    'test_native_source_weights_never_change_from_factor_training',
    'test_heldout_factor_states_not_used_to_form_anchors',
    'test_redundant_inconsistent_feedback_fails_closed',
    'test_sealed_seeds_are_refused',
))


def _flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _flatten(item)
        else:
            yield item


def require_expected_case_identities(suite):
    cases=list(_flatten(suite))
    names=[case.id().rsplit('.',1)[-1] for case in cases]
    class_names=[case.__class__.__name__ for case in cases]
    if (len(cases)!=EXPECTED_NATIVE_TESTS or set(names)!=EXPECTED_CASE_IDS
            or len(set(names))!=EXPECTED_NATIVE_TESTS
            or set(class_names)!={'V47NativeIntegrationTests'}):
        raise AssertionError('EXACT_NATIVE_TEST_IDENTITIES_MISMATCH')
    return True


def require_exact_native_tests(result, expected=EXPECTED_NATIVE_TESTS):
    if type(expected) is not int or expected < 1:
        raise ValueError('INVALID_EXPECTED_NATIVE_TEST_COUNT')
    if result.testsRun != expected:
        raise AssertionError(f'EXACT_NATIVE_TEST_DISCOVERY_MISMATCH: {result.testsRun} != {expected}')
    if result.skipped:
        raise AssertionError(f'EXACT_NATIVE_TESTS_SKIPPED: {len(result.skipped)}')
    if result.errors:
        raise AssertionError(f'EXACT_NATIVE_TESTS_ERRORED: {len(result.errors)}')
    if result.failures:
        raise AssertionError(f'EXACT_NATIVE_TESTS_FAILED: {len(result.failures)}')
    if result.expectedFailures or result.unexpectedSuccesses:
        raise AssertionError('EXACT_NATIVE_INCONCLUSIVE_EXPECTED_FAILURE')
    if not result.wasSuccessful():
        raise AssertionError('EXACT_NATIVE_TEST_RESULT_NOT_SUCCESS')
    print(f'EXACT_NATIVE_INTEGRATION_{expected}_OF_{expected}_PASS_ZERO_SKIPS',flush=True)
    return True


def run_native_tests():
    suite=unittest.defaultTestLoader.discover(
        start_dir='tests', pattern='test_native_factor_recovery_integration_v47.py')
    require_expected_case_identities(suite)
    result=unittest.TextTestRunner(verbosity=2,stream=sys.stdout).run(suite)
    require_exact_native_tests(result)
    return result


if __name__=='__main__':
    run_native_tests()
