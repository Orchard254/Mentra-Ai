#!/usr/bin/env python3
"""Foundation V1 a1 exhaustive cross-skill preflight; no model and zero optimizer steps.

For every unordered pair, enumerate ALL 12P(k) distinct ordered seeds of the
rule with the greater seed arity k. A shared prefix of two deterministic rules
cannot reappear after the first disagreement. Therefore recording the first
disagreement plus every prior compatible length is an exhaustive audit over
the 45 pairs and all jointly scored payload-prefix lengths, not a sample.
"""
from __future__ import annotations
from itertools import permutations, combinations
from pathlib import Path
from collections import Counter
import json

ROOT = Path(__file__).resolve().parents[1]
ALPHABET = 'abcdefghijkl'
SKILLS = [
    ('S01', 'periodic', 2, None, 4, '0'),
    ('S02', 'recurrence', 2, 'sum', 6, '1'),
    ('S03', 'periodic', 3, None, 6, '2'),
    ('S04', 'recurrence', 2, 'difference', 6, '3'),
    ('S05', 'periodic', 4, None, 8, '4'),
    ('S06', 'recurrence', 2, 'weighted_ab', 6, '5'),
    ('S07', 'periodic', 5, None, 10, '6'),
    ('S08', 'recurrence', 2, 'weighted_ba', 6, '7'),
    ('S09', 'periodic', 6, None, 12, '8'),
    ('S10', 'recurrence', 2, 'affine', 6, '9'),
]

def predict(skill, seen):
    _, family, period, operation, _, _ = skill
    if family == 'periodic':
        return seen[-period]
    a, b = seen[-2:]
    if operation == 'sum': return (a+b) % 12
    if operation == 'difference': return (a-b) % 12
    if operation == 'weighted_ab': return (a+2*b) % 12
    if operation == 'weighted_ba': return (2*a+b) % 12
    if operation == 'affine': return (a+2*b+1) % 12
    raise AssertionError('UNKNOWN_RULE')

def audit_pair(first, second):
    generator, other = (first, second) if first[2] >= second[2] else (second, first)
    p, q = generator[2], other[2]
    floor = max(first[4], second[4])
    compatible = Counter()
    contradictory = Counter()
    cue_resolved_either_scored = Counter()
    examples = []
    admissible = 0
    enumerated = 0
    for seed in permutations(range(12), p):
        enumerated += 1
        if len(set(seed[:q])) != q:
            continue
        admissible += 1
        generated = list(seed)
        second_prefix = list(seed[:q])
        first_diff = None
        for index in range(q, 63):
            if index >= p:
                generated.append(predict(generator, generated))
            proposed = predict(other, second_prefix)
            if generated[index] != proposed:
                first_diff = index
                break
            second_prefix.append(proposed)
        # Until first_diff, prefix is consistent with both; at first_diff
        # both predictions are well-defined and contradict each other.
        last = 62 if first_diff is None else min(62, first_diff)
        for length in range(floor, last + 1):
            compatible[length] += 1
        # Earliest divergence is a shared payload prefix followed by different
        # targets. Either-scored includes rows where only one rule scores there;
        # jointly-scored requires BOTH rules to score at that position.
        if first_diff is not None and min(first[4], second[4]) <= first_diff <= 62:
            cue_resolved_either_scored[first_diff] += 1
        if first_diff is not None and floor <= first_diff <= 62:
            contradictory[first_diff] += 1
            if len(examples) < 3:
                examples.append({
                    'prefix': ''.join(ALPHABET[i] for i in generated[:first_diff]),
                    'length': first_diff,
                    'generator': generator[0],
                    'next_generator': ALPHABET[generated[first_diff]],
                    'next_other': ALPHABET[proposed]})
    return {
        'pair': [first[0],second[0]], 'enumerated_starts': enumerated,
        'admissible_starts': admissible,
        'both_scored_from_prefix_length': floor,
        'compatible_scored_prefixes': sum(compatible.values()),
        'contradictory_scored_prefixes': sum(contradictory.values()),
        'cue_resolved_either_scored_divergences': sum(cue_resolved_either_scored.values()),
        'compatible_by_length': {str(k): compatible.get(k,0) for k in range(floor,63)},
        'contradictory_by_length': {str(k): contradictory.get(k,0) for k in range(floor,63)},
        'cue_resolved_either_scored_by_length': {str(k): cue_resolved_either_scored.get(k,0)
                                                  for k in range(min(first[4], second[4]),63)},
        'contradictory_examples': examples}

def main():
    assert len(SKILLS) == 10 and len(set(s[5] for s in SKILLS)) == 10
    base = json.loads((ROOT/'benchmarks/foundation_v1_thresholds.json').read_text())
    amendment = json.loads((ROOT/'benchmarks/foundation_v1_amendment_a1.json').read_text())
    for expected, actual in zip(base['skills'], SKILLS):
        assert (expected['id'], expected['min_prefix'], expected['cue']) == (actual[0],actual[4],actual[5]), 'RULE_REGISTRY_MISMATCH'
    assert amendment['ambiguity']['all_pairs_required'] == 45
    rows = []
    for a,b in combinations(SKILLS,2):
        row = audit_pair(a,b)
        rows.append(row)
        print('PAIR', *row['pair'], 'starts', row['enumerated_starts'],
              'common',row['compatible_scored_prefixes'],
              'contradictory_joint',row['contradictory_scored_prefixes'],
              'cue_resolved_either',row['cue_resolved_either_scored_divergences'],flush=True)
    report = {
      'audit':'FOUNDATION_V1_A1_ALL_45_PAIRS_ALL_JOINT_SCORED_PREFIXES',
      'date':'2026-11-06', 'rule_count':10, 'pair_count':len(rows),
      'complete_input_cue_collisions':0,
      'complete_input_cue_collisions_reason':'zero by construction: all ten cue bytes differ',
      'enumerated_starts_over_pair_projections':sum(r['enumerated_starts'] for r in rows),
      'compatible_jointly_scored_prefixes':sum(r['compatible_scored_prefixes'] for r in rows),
      'contradictory_jointly_scored_prefixes':sum(r['contradictory_scored_prefixes'] for r in rows),
      'cue_resolved_either_scored_divergences':sum(r['cue_resolved_either_scored_divergences'] for r in rows),
      'pairs':rows,
      'evidence_label':'CUE_SUPPORTED_WEAKER_EVIDENCE',
      'proof':'For each generator initial tuple its deterministic continuation is fixed. The first different next target follows a shared payload-only prefix. After that mismatch, no longer shared prefix can reappear. All distinct initial tuples of the larger-arity rule are enumerated.',
      'limitations':'The joint-scored zero is NOT zero all ambiguous payloads. Either-scored divergence counts include positions where only one rule is scored, so they are not simultaneous two-label conflicts. Distinct cue bytes make complete-input collisions impossible by construction. No model trained.'
    }
    print('SUMMARY',json.dumps({k:v for k,v in report.items() if k!='pairs'},sort_keys=True),flush=True)
    if report['contradictory_jointly_scored_prefixes']:
        # Existing unique cue bytes avoid complete-input label collisions, but
        # do NOT certify uncued understanding.
        print('UNCUED_AMBIGUITY_REQUIRES_CUE_OR_EXCLUSION',flush=True)
    # This audit always aborts on a contradictory *complete encoded input*.
    if report['complete_input_cue_collisions']:
        raise SystemExit('RETENTION_IMPOSSIBLE_BY_CONSTRUCTION')
    if len(rows)!=45:
        raise SystemExit('INCOMPLETE_CROSS_SKILL_PREFLIGHT')
    out=ROOT/'benchmarks/foundation_v1_ambiguity_counts.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PREFLIGHT_PASS_ZERO_OPTIMIZER_STEPS',flush=True)

if __name__ == '__main__':
    main()
