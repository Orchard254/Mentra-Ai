"""V27 research: use 20 existing witness slots to distinguish Boolean programs.

The fixed grammar and entire finite six-bit input domain are supplied a priori.
No additional label calls, raw observation rows, future request coordinates, or
neural weight updates. This is not an honest-teacher or OOD guarantee.
"""
from __future__ import annotations
from functools import lru_cache
from .circuit_invention import CircuitInventionPatch, enumerate_circuits


@lru_cache(maxsize=1)
def program_index():
    """Frozen bitset indexes for all 36,354 semantically distinct circuits."""
    levels = enumerate_circuits()
    at = [0] * 64
    level_masks = []
    index = 0
    for level in levels:
        mask = 0
        for table, _ in level:
            bit = 1 << index
            mask |= bit
            bits = table
            while bits:
                low = bits & -bits
                state = low.bit_length() - 1
                at[state] |= bit
                bits ^= low
            index += 1
        level_masks.append(mask)
    return tuple(at), tuple(level_masks), (1 << index) - 1


class ProgramDisagreementPatch(CircuitInventionPatch):
    """V26 predictions, program-aware questions after old libraries fail.

    Active probing weights each still-plausible circuit-complexity stratum,
    balancing predictions at candidate pool states. The within-stratum share
    is normalized so the largest enumerated stratum cannot overwhelm all
    smaller programs merely because it has more equivalent-length hypotheses.
    Policy 'patch_fixed' reuses original preplanned V26 fixed schedule.
    """

    def __init__(self, bank, ordinary, witness_pool, *, policy, seed, budget=20):
        self._at, self._levels, full = program_index()
        self.program_survivors = full
        self.program_query_count = 0
        super().__init__(bank, ordinary, witness_pool,
                         policy=policy, seed=seed, budget=budget)

    def _consume(self, state, label):
        # V26 holds frozen neural expert values, never teacher truth features.
        if label == self.bank[state]:
            self.program_survivors &= ~self._at[state]
        else:
            self.program_survivors &= self._at[state]
        super()._consume(state, label)

    def _score_program(self, state):
        total_weight = 0
        flipped_weight = 0.0
        # Fixed cost weights for 0/1/2/3 binary gates. Not learned or tuned on
        # teacher labels. Normalize by survivors per complexity stratum.
        for weight, level_mask in zip((8, 4, 2, 1), self._levels):
            survivors = self.program_survivors & level_mask
            total = survivors.bit_count()
            if total:
                flipped = (survivors & self._at[state]).bit_count()
                flipped_weight += weight * (flipped / total)
                total_weight += weight
        if not total_weight:
            return -1.0
        p = flipped_weight / total_weight
        return p * (1.0 - p)

    def next_query(self):
        if (self.invalidated or self.witness_count == self.budget):
            return None
        # No intervention before both prior hypothesis families are disproved.
        if (self.policy != 'patch_active' or self.survivors != 0 or
                self.shadow_survivors != 0 or not self.program_survivors):
            return super().next_query()
        unused = [s for s in self.pool if not self.used_mask & (1 << s)]
        return max(unused, key=lambda state: (self._score_program(state), -state))

    def observe(self, state, label):
        program_aware = (self.policy == 'patch_active' and self.survivors == 0 and
                         self.shadow_survivors == 0 and bool(self.program_survivors))
        super().observe(state, label)
        if program_aware:
            self.program_query_count += 1

    def report(self):
        base = super().report()
        base.update({
            'program_query_count': self.program_query_count,
            'program_hypothesis_count_after_evidence': self.program_survivors.bit_count(),
            'additional_teacher_queries': 0,
            'future_request_preview': 0,
            'extra_neural_training': False,
            'program_query_weight_by_gate_cost': (8, 4, 2, 1),
            'candidate_programs_are_hand_grammared': True,
        })
        return base
