"""Guard against silently starving previously learned roles again."""
from collections import Counter

import pytest

from mentra.order_curriculum import NEW_SKILLS
from mentra.qa_data import SKILLS as OLD_SKILLS
from mentra.rehearsal_policy import RECIPES, rehearsal_coverage, rehearsal_skill


def test_exact_legacy_v012_reproduces_historical_starvation():
    counts = rehearsal_coverage('v0.12', 400, 'legacy')
    assert counts['old_qa'] == {'who': 0, 'action': 40}
    assert counts['grammar'] == {'who': 0, 'action': 40}
    assert counts['prior_order'] == {'first_who': 0, 'last_who': 20,
                                      'first_action': 0, 'last_action': 20}


def test_exact_legacy_v010_reproduces_historical_starvation():
    counts = rehearsal_coverage('v0.10', 600, 'legacy')
    assert counts['old_qa'] == {'who': 0, 'action': 60}
    assert counts['grammar'] == {'who': 0, 'action': 60}
    assert counts['prior_order'] == {'first_who': 0, 'last_who': 60,
                                      'first_action': 0, 'last_action': 30}


def test_v012_balanced_covers_every_skill_exactly():
    counts = rehearsal_coverage('v0.12', 400, 'balanced')
    assert counts['old_qa'] == dict.fromkeys(OLD_SKILLS,20)
    assert counts['grammar'] == dict.fromkeys(OLD_SKILLS,20)
    assert counts['prior_order'] == dict.fromkeys(NEW_SKILLS,10)


def test_v010_balanced_coverage_is_within_one_update():
    counts = rehearsal_coverage('v0.10', 600, 'balanced')
    assert all(max(values.values())-min(values.values()) <=1 for values in counts.values())
    assert sum(counts['prior_order'].values()) == 90
    assert sum(counts['grammar'].values()) == 60
    assert sum(counts['old_qa'].values()) == 60


def test_no_stage_is_used_outside_its_slot():
    for version, groups in RECIPES.items():
        for stage, positions in groups.items():
            for slot in range(20):
                if slot not in positions:
                    with pytest.raises(ValueError):
                        rehearsal_skill(version,slot+1,stage)


def test_legacy_index_formula_matches_original_every_update():
    stages = {"old_qa":OLD_SKILLS, "grammar":OLD_SKILLS,"prior_order":NEW_SKILLS}
    for version, groups in RECIPES.items():
        for step in range(1,601):
            slot=(step-1)%20
            for stage, positions in groups.items():
                if slot in positions:
                    assert rehearsal_skill(version,step,stage,'legacy') == stages[stage][(step+slot)%len(stages[stage])]


def test_invalid_policy_step_version_and_stage_fail_closed():
    for version, step, stage, policy in (
        ('v0.12',0,'old_qa','balanced'),
        ('v0.12',18,'old_qa','random'),
        ('v0.99',18,'old_qa','balanced'),
        ('v0.12',18,'bad','balanced'),
    ):
        with pytest.raises(ValueError):
            rehearsal_skill(version,step,stage,policy)


def test_policy_does_not_modify_regression_budgets_or_source_train_defaults():
    import inspect
    from mentra.transfer_curriculum import train_arm
    assert inspect.signature(train_arm).parameters['replay_policy'].default == 'legacy'
    assert rehearsal_skill('v0.12',17,'old_qa','balanced') == 'who'
    assert rehearsal_skill('v0.12',18,'old_qa','balanced') == 'action'


def test_individual_role_checks_detect_regression_masked_by_aggregate():
    from mentra.rehearsal_policy import role_regression_failures,ROLE_DROP_LIMITS
    base = dict.fromkeys(ROLE_DROP_LIMITS,0.8)
    observed = dict(base)
    observed['order_first_who'] = 0.5
    observed['order_last_action'] = 1.0
    observed['grammar_who'] = 0.55
    failures=role_regression_failures(base,observed)
    assert failures == {'grammar_who': 0.25,'order_first_who': 0.3}
    assert not role_regression_failures(base,base)
    with pytest.raises(ValueError):
        role_regression_failures({},observed)
