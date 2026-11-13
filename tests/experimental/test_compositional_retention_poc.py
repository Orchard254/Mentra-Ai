"""Acceptance checks for the isolated bounded compositional-retention POC."""
import importlib.util
from pathlib import Path
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "compositional_retention_poc.py"

def _load_module():
    spec = importlib.util.spec_from_file_location("mentra_compositional_poc", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

@pytest.mark.parametrize("seed", [20261113, 20261114, 20261115])
def test_frozen_foundation_and_unseen_join_generalization(seed):
    poc = _load_module()
    poc.SEED = seed
    result = poc.run()
    assert result["foundation_parameters_unchanged"] is True
    assert result["foundation_digest_before"] == result["foundation_digest_after"]
    assert result["foundational_accuracy_before"] == 1.0
    assert result["foundational_accuracy_after"] == 1.0
    assert result["join_heldout_pair_count"] == 30
    assert result["join_train_pair_count"] == 70
    assert result["join_unseen_heldout_accuracy"] >= 0.95
    assert result["join_unseen_heldout_accuracy"] > result["join_untrained_heldout_accuracy"]
    for word in ("MA", "CO", "OW", "BR", "RO", "WN", "AM"):
        assert result["examples"][word] == word
        assert word in result["held_out"]
