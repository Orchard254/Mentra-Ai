"""V26 research: bottom-up bounded Boolean program induction, no template labels.

The frozen native neural expert supplies a Boolean answer bank. When the V25
finite shadow family cannot explain current labels, synthesize a correction
circuit over six raw input bits, literals and generic AND/OR/XOR operators.
This does not invent features, operators, or learn shared neural weights.
"""
from __future__ import annotations
from functools import lru_cache
from hashlib import sha256
from .blind_reuse import STATES
from .shadow_adequacy import ShadowBackoffPatch

FULL = (1 << 64) - 1
MAX_GATES = 3
OPS = ('&', '|', '^')


def truth_table(code):
    """Given a function on 0..63 return its 64-bit complete truth table."""
    return sum(1 << s for s in STATES if code(s))


@lru_cache(maxsize=1)
def enumerate_circuits():
    """Bottom-up semantic deduplication; minimal-cost program per truth table.

    Only GENERIC grammar: signed input literals and AND/OR/XOR gates. There are
    no named parity, pair-XOR, conditional, or teacher-rule templates. Negation
    is available only at input leaves; equivalent higher NOTs are expressible
    using De Morgan/XOR. No target examples enter candidate construction.
    """
    atoms = {}
    for bit in range(6):
        table = truth_table(lambda s, bit=bit: (s >> bit) & 1)
        atoms[table] = f'x{bit}'
        atoms[table ^ FULL] = f'~x{bit}'
    atoms[0] = '0'
    atoms[FULL] = '1'
    levels = (atoms,)
    seen = set(atoms)
    for size in range(1, MAX_GATES + 1):
        level = {}
        for left_cost in range((size - 1) // 2 + 1):
            right_cost = size - 1 - left_cost
            for a, a_src in levels[left_cost].items():
                for b, b_src in levels[right_cost].items():
                    if left_cost == right_cost and b < a:
                        continue
                    for op in OPS:
                        result = ((a & b) if op == '&' else
                                  (a | b) if op == '|' else (a ^ b))
                        if result not in seen and result not in level:
                            level[result] = f'({a_src}{op}{b_src})'
        levels += (level,)
        seen.update(level)
    return tuple(tuple(level.items()) for level in levels)


class CircuitInventionPatch(ShadowBackoffPatch):
    """V25 behavior plus evidence-gated synthesis when *both* old banks fail.

    Raw observations are consumed into two 64-bit masks (visited and flipped)
    rather than kept as ordered example rows. No heldout inputs/labels used in
    circuit selection, and V25's witness ordering remains unchanged.
    """
    def __init__(self, bank, ordinary, witness_pool, *, policy, seed, budget=20):
        self.delta_observed = 0
        self._synthesis = None
        super().__init__(bank, ordinary, witness_pool,
                         policy=policy, seed=seed, budget=budget)

    def _consume(self, state, label):
        super()._consume(state, label)
        if label != self.bank[state]:
            self.delta_observed |= 1 << state

    def _infer(self):
        if self._synthesis is not None:
            return self._synthesis
        self._synthesis = {'status':'NOT_ELIGIBLE', 'gate_cost':None,
                           'candidate_count':0, 'program':None, 'tables':()}
        if (self.invalidated or self.witness_count != self.budget or
                self.survivors != 0 or self.shadow_survivors != 0 or
                self.confirmed_disagreements < 4):
            return self._synthesis
        observed = self.used_mask
        flipped = self.delta_observed
        for gate_cost, level in enumerate(enumerate_circuits()):
            candidates = tuple((table, expression) for table, expression in level
                               if ((table ^ flipped) & observed) == 0)
            if candidates:
                self._synthesis = {'status':'MIN_COST_PROGRAMS', 'gate_cost':gate_cost,
                                   'candidate_count':len(candidates),
                                   'program':candidates[0][1],
                                   'tables':tuple(table for table, _ in candidates)}
                return self._synthesis
        self._synthesis = {'status':'OUT_OF_GRAMMAR', 'gate_cost':None,
                           'candidate_count':0, 'program':None, 'tables':()}
        return self._synthesis

    def predict(self, state):
        # Calls canonical V25 validation; no change to any V25 accepted answer.
        legacy = super().predict(state)
        if legacy is not None:
            return legacy
        synthesis = self._infer()
        if synthesis['status'] != 'MIN_COST_PROGRAMS':
            return None
        # Per-request unanimous prediction across minimal-cost consistent
        # functions; no decision based on future teacher labels.
        results = {(table >> state) & 1 for table in synthesis['tables']}
        if len(results) != 1:
            return None
        return self.bank[state] ^ next(iter(results))

    def report(self):
        report = super().report()
        inferred = self._infer()
        report.update({
            'induction_status':inferred['status'],
            'induced_program':inferred['program'],
            'induced_gate_cost':inferred['gate_cost'],
            'min_cost_consistent_program_count':inferred['candidate_count'],
            'grammar_operator_names':OPS,
            'grammar_max_binary_gates':MAX_GATES,
            'primitive_input_features':6,
            'new_teacher_labels_for_invention':0,
            'frozen_neural_weights_unchanged_by_invention':True,
            'invented_new_primitive_operator':False,
            'invented_new_primitive_feature':False,
            'candidate_generation_method':'bottom_up_semantic_dedup_before_labels',
        })
        return report
