"""V0.29 schedules and protocol guards."""
from collections import Counter
from pathlib import Path
import copy
import pytest
from mentra.mastery_replay_v029 import training_step,protocol,verify,SEEDS,MAX_STEPS


def test_replay_balance():
    for seed in SEEDS:
        steps=[training_step(seed,i) for i in range(1,MAX_STEPS+1)]
        assert Counter(tag for tag,_ in steps)=={'new':120,'replay':120}
        assert all((step-1)%20>=15 for tag,step in steps if tag=='replay')
        assert steps==[training_step(seed,i) for i in range(1,MAX_STEPS+1)]

def test_paired_data_reused_with_v028b():
    from mentra.mastery_stage_v028 import spec_for
    for seed in SEEDS:
        for step in range(1,MAX_STEPS+1):
            if (step-1)%20<10:
                tag,idx=training_step(seed,step)
                assert tag=='new' and idx==spec_for(seed,step)['indices']

def test_refuses_unfrozen_revisions():
    p=protocol();verify(p)
    p['lr']=0.01
    with pytest.raises(ValueError):verify(p)
