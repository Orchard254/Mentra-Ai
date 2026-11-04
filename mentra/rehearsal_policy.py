"""Pure deterministic rehearsal schedules with explicit old-skill coverage.

`legacy` exactly reproduces the V0.10/V0.12 indexing bug for scientific
comparisons. `balanced` rotates each skill family without starving a role.
Neither policy selects examples from a validation or test split.
"""
from collections import Counter

from .order_curriculum import NEW_SKILLS
from .qa_data import SKILLS as OLD_SKILLS

RECIPES = {
    "v0.10": {"prior_order": (10, 11, 12), "grammar": (13, 14), "old_qa": (15, 16)},
    "v0.12": {"prior_order": (12, 13), "grammar": (14, 15), "old_qa": (16, 17)},
}
SKILLS = {"prior_order": NEW_SKILLS, "grammar": OLD_SKILLS, "old_qa": OLD_SKILLS}


def rehearsal_skill(version: str, step: int, stage: str, policy: str = "balanced") -> str:
    """Return the actual rehearsal label scheduled at a positive update step.

    The slot is always (step-1) % 20, including for historical runs. Selecting
    the stage's training-only corpus remains the caller's responsibility.
    """
    if version not in RECIPES or stage not in SKILLS:
        raise ValueError("Unknown version or rehearsal stage")
    if policy not in ("legacy", "balanced", "first_actor_tilt") or not isinstance(step, int) or step < 1:
        raise ValueError("Unknown policy or invalid step")
    slot = (step - 1) % 20
    positions = RECIPES[version][stage]
    if slot not in positions:
        raise ValueError("This update does not rehearse the requested stage")
    if policy == "legacy":
        index = (step + slot) % len(SKILLS[stage])
    elif policy == "first_actor_tilt" and stage == "prior_order":
        cycle = (step - 1) // 20
        # Keep one of the two prior-order rehearsal slots for first-actor;
        # rotate the other over ALL remaining roles, never starving any.
        if positions.index(slot) == 0:
            return "first_who"
        return ("last_who", "first_action", "last_action")[cycle % 3]
    else:
        cycle = (step - 1) // 20
        index = (cycle * len(positions) + positions.index(slot)) % len(SKILLS[stage])
    return SKILLS[stage][index]


def rehearsal_coverage(version: str, steps: int, policy: str) -> dict:
    if steps < 1:
        raise ValueError("steps must be positive")
    output = {}
    for stage, positions in RECIPES[version].items():
        counts = Counter({skill: 0 for skill in SKILLS[stage]})
        for step in range(1, steps + 1):
            if (step-1) % 20 in positions:
                counts[rehearsal_skill(version, step, stage, policy)] += 1
        output[stage] = dict(counts)
    return output

# These are recommended *additional* V0.13+ checks. Historical V0.10/V0.12
# reports intentionally retain their original aggregate retention decisions.
ROLE_DROP_LIMITS = {
    'qa_who': 0.10, 'qa_action': 0.10,
    'grammar_who': 0.20, 'grammar_action': 0.20,
    'order_first_who': 0.15, 'order_last_who': 0.15,
    'order_first_action': 0.15, 'order_last_action': 0.15,
}


def role_regression_failures(initial: dict, observed: dict) -> dict:
    """Detect role-specific regression hidden by an aggregate retention score.

    Accepts normalized retention scores from ``rehearsal_study.summarize_arm``.
    Each larger-is-better skill is independently protected. It deliberately
    does not replace copying or language-loss checks in the existing gates.
    """
    for key in ROLE_DROP_LIMITS:
        if key not in initial or key not in observed:
            raise ValueError(f'Missing role retention score: {key}')
    return {key: round(initial[key]-observed[key], 6)
            for key,limit in ROLE_DROP_LIMITS.items()
            if initial[key]-observed[key] > limit + 1e-9}
