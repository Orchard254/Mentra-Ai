"""V25: streaming shadow-model adequacy safeguard, finite synthetic domain.

Protects V24's learned one-clause predictions against *plausible alternative*
patterns (five-literal conjunctions and unions of two three-literal clauses).
It may abstain, never overrides the primary learner's output with a new label.
This is mathematical *conditional* consensus, NOT open-world safety, autonomous
feature discovery, or a calibrated uncertainty probability.

All masks are computed from the predeclared six binary inputs, not teacher truth.
After initialization only fixed-sized version-space bitsets, counters, evidence
hash and original V24 state are retained; no chronological labeled rows. Note
that the used-state bitmask records visited states in the finite 64-state world.
"""
from __future__ import annotations
from itertools import combinations, product
from .blind_reuse import CLAUSES, STATES
from .rule_patch import OnlineRulePatch


def _flipmask(mask: int, value: int) -> int:
    return sum(1 << s for s in STATES if s & mask == value)


def _candidates():
    """Distinct full-domain truth tables: unchanged, 3/4/5 AND clauses, 3+3 ORs."""
    seen = {0}
    triple = []
    for mask, value in CLAUSES:
        f = _flipmask(mask, value)
        seen.add(f)
        if mask.bit_count() == 3:
            triple.append(f)
    five = []
    for positions in combinations(range(6), 5):
        mask = sum(1 << p for p in positions)
        for values in product((0, 1), repeat=5):
            value = sum(v << p for v, p in zip(values, positions))
            five.append(_flipmask(mask, value))
    seen.update(five)
    for i, left in enumerate(triple):
        for right in triple[i + 1:]:
            seen.add(left | right)
    return tuple(sorted(seen))


SHADOW_MASKS = _candidates()
SHADOW_COUNT = len(SHADOW_MASKS)
FULL_SHADOW = (1 << SHADOW_COUNT) - 1
# One bit per shadow hypothesis at each observable input; fixed six-bit world.
SHADOW_AT = tuple(sum(1 << idx for idx, mask in enumerate(SHADOW_MASKS)
                      if mask & (1 << state)) for state in STATES)


class ShadowAdequacyPatch(OnlineRulePatch):
    """V24 query policy, stricter final predicted-label consensus over V25 bank.

    Every observed label updates BOTH candidate spaces. No extra teacher labels,
    no request preview; query schedule identical to V24 for equal seed/policy.
    """

    def __init__(self, bank, ordinary, witness_pool, *, policy, seed, budget=20):
        self.shadow_survivors = FULL_SHADOW
        self.shadow_conflicts = 0
        super().__init__(bank, ordinary, witness_pool, policy=policy, seed=seed, budget=budget)

    def _consume(self, state, label):
        if label == self.bank[state]:
            self.shadow_survivors &= ~SHADOW_AT[state]
        else:
            self.shadow_survivors &= SHADOW_AT[state]
        super()._consume(state, label)
        if self.shadow_survivors == 0:
            self.shadow_conflicts += 1

    def predict(self, state):
        original = super().predict(state)
        if original is None:
            return None
        if not self.shadow_survivors:
            return None
        flipped = self.shadow_survivors & SHADOW_AT[state]
        unflipped = self.shadow_survivors & ~SHADOW_AT[state]
        # When any two plausible models disagree, no confidence certificate.
        if bool(flipped) and bool(unflipped):
            return None
        shadow_result = self.bank[state] ^ int(bool(flipped))
        return original if original == shadow_result else None

    def report(self):
        record = super().report()
        record.update({
            'shadow_template_count': SHADOW_COUNT,
            'shadow_survivors': self.shadow_survivors.bit_count(),
            'shadow_family_inadequacy_flag': self.shadow_survivors == 0,
            'shadow_conflict_events': self.shadow_conflicts,
            'shadow_truth_guarantee': False,
            'extra_teacher_labels': 0,
            'shadow_includes_five_literal_and_two_triple_unions': True,
            'no_new_operator_weights': True,
        })
        return record


class ShadowBackoffPatch(ShadowAdequacyPatch):
    """Retain V24 output, but learn composed rule if old family falsified.

    This is *not* a safety filter on existing V24 predictions. It can add
    predictions only when the old family is empty, shadow hypotheses survive,
    >=3 observed disagreements with old skill, and all surviving shadow
    hypotheses agree. Thus out-of-class mistakes made by V24 may remain.
    """

    def predict(self, state):
        # Validates unseen states/evidence and retains any V24 prediction.
        legacy = OnlineRulePatch.predict(self, state)
        if legacy is not None:
            return legacy
        if (self.invalidated or self.survivors != 0 or
                self.confirmed_disagreements < 3 or not self.shadow_survivors):
            return None
        flip = self.shadow_survivors & SHADOW_AT[state]
        no_flip = self.shadow_survivors & ~SHADOW_AT[state]
        if bool(flip) and bool(no_flip):
            return None
        return self.bank[state] ^ int(bool(flip))

    def report(self):
        record = super().report()
        record.update({
            'structural_gap_supported':self.survivors==0 and
                                       bool(self.shadow_survivors) and
                                       self.confirmed_disagreements>=3,
            'backoff_is_unconditionally_safe':False,
            'legacy_predictions_unchanged':True,
        })
        return record
