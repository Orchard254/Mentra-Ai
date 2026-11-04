"""Post-hoc V0.15b gradient-step scale safety and reproducibility."""
import json
import pytest
import torch

from mentra.gradient_step_calibration_v015 import protocol, verify, unit_clipped_direction
from mentra.gradient_interference_v015 import gradient_pair


def test_clip_preserves_small_gradients_and_bounds_large_norm():
    small=torch.tensor([.1,.2],dtype=torch.float64)
    huge=torch.tensor([10.,20.],dtype=torch.float64)
    assert torch.equal(small,unit_clipped_direction(small))
    clipped=unit_clipped_direction(huge)
    assert torch.linalg.vector_norm(clipped).item()==pytest.approx(1.)
    assert gradient_pair(clipped,huge)['cosine']==pytest.approx(1.)
    assert torch.equal(unit_clipped_direction(torch.zeros(2)),torch.zeros(2))


def test_clip_rejects_bad_inputs():
    with pytest.raises(ValueError):unit_clipped_direction(torch.ones(2,2))
    with pytest.raises(ValueError):unit_clipped_direction(torch.tensor([float('nan')]))
    with pytest.raises(ValueError):unit_clipped_direction(torch.ones(2),norm_cap=0)


def test_posthoc_protocol_reproducible_and_bound_to_initial_results():
    p=protocol()
    assert p==json.loads(json.dumps(p))
    verify(p)
    assert p['after_initial_results_exposed'] and not p['independent_replication']
    assert p['virtual_step_direction_norm_cap']==1.
    p['virtual_step_learning_rate']=.05
    with pytest.raises(ValueError):verify(p)
