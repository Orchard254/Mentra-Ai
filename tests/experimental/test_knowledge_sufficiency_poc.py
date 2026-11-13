"""Safety/regression gates for synthetic bounded Knowledge Sufficiency study."""
import sys
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))
from knowledge_sufficiency_poc import Case, LABELS, run  # noqa: E402


@pytest.mark.parametrize('seed', [20261113, 20261114, 20261115])
def test_knowledge_sufficiency_heldout_and_retention(seed):
    result = run(seed)
    assert result['old_foundation_unchanged'] is True
    assert result['prior_join_unchanged'] is True
    assert result['existing_join_heldout_accuracy'] == 1.0
    assert result['gate_accuracy_on_heldout_pairs_and_unseen_operation_names'] >= .95
    assert result['novelty_only_baseline_accuracy'] < .5
    assert result['development_accuracy'] >= .95
    assert result['train_pairs'] == 70
    assert result['heldout_pairs'] == 30
    assert result['gate_test_cases'] == 360
    assert set(result['class_accuracy']) == set(LABELS)
    for name, accuracy in result['class_accuracy'].items():
        assert accuracy >= .95, (seed, name, accuracy)
    assert result['example_decisions']['case_1']['expected'] == 'REUSE'
    assert result['example_decisions']['case_4']['expected'] == 'PENDING'
    for name, example in result['example_decisions'].items():
        assert example['gate_output'] == example['expected'], (seed, name)


def test_novel_pair_flag_cannot_directly_change_gate_features():
    standard = Case('JOIN', 'MA', 1, 1, .99, 2, 2, 1.0, 0, 'REUSE')
    familiar = Case('JOIN', 'MA', 1, 1, .99, 2, 2, 1.0, 1, 'REUSE')
    assert standard.features() == familiar.features()
    assert len(standard.features()) == 6
