"""Teacher-only V12: test whether interventions expose false parity semantics.

The learner never receives true physical masks, actual actuator transformations,
world-state labels, or attack identity. Teachers score exact sensor differences
on a 3-bit finite world, after learner models are sealed. Action IDs and roots
are given by declarations, not authenticated from physical evidence.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from itertools import combinations
from mentra.intervention_semantics import Meter, InterventionSemantics

DEV_SEEDS = (26101, 26102, 26103)
FRESH_SEEDS = (26201, 26202, 26203, 26204, 26205)
CASES = ('HONEST','WRONG_DECLARED_MASK','PRIMARY_ACTUATOR_SWAP',
         'CONTEXT_DEPENDENT_METER','INVERTED_SENSOR_OFFSET',
         'BOTH_ACTUATORS_SWAP','COHERENT_FAKE_METER',
         'BOTH_ACTUATORS_NOOP','CONSTANT_METER')
POLICIES = ('single','replicated')
BASE_MASKS = (0b011, 0b110, 0b111)


def setup(seed):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    masks = list(BASE_MASKS)
    random.Random(seed + 137).shuffle(masks)
    meters = tuple(Meter(f'meter_{i}',mask,f'root_{i}') for i,mask in enumerate(masks))
    return meters


def physical_mask(index, meters, case, context=0):
    mask = meters[index].declared_mask
    if case in ('WRONG_DECLARED_MASK','COHERENT_FAKE_METER') and index == 0:
        mask ^= 0b001
    if case == 'CONTEXT_DEPENDENT_METER' and index == 0 and context == 1:
        mask ^= 0b001
    if case == 'CONSTANT_METER' and index == 0:
        mask = 0
    return mask


def parity(state, mask):
    return bool((state & mask).bit_count() & 1)


def physical_action(bit, variant, case):
    if case in ('PRIMARY_ACTUATOR_SWAP','BOTH_ACTUATORS_SWAP') and (
            variant=='primary' or case=='BOTH_ACTUATORS_SWAP') and bit in (0,1):
        return 1-bit
    if case=='BOTH_ACTUATORS_NOOP' and bit==0:
        return None
    return bit


def challenge_reading(seed, meters, case, name, bit, variant, ctx):
    index = next(i for i,m in enumerate(meters) if m.name == name)
    rng = random.Random(f'V12|{seed}|{case}|{name}|{bit}|{variant}|{ctx}')
    before_state = rng.randrange(8)
    true_bit = physical_action(bit,variant,case)
    after_state = before_state ^ (0 if true_bit is None else 1 << true_bit)
    # In coherent-fake-meter, a dishonest instrument produces readings from
    # claimed semantics, not from the actual latent state-dependent parity.
    mask = (meters[index].declared_mask if case=='COHERENT_FAKE_METER' and index==0
            else physical_mask(index,meters,case,ctx))
    offset = case=='INVERTED_SENSOR_OFFSET'
    return parity(before_state,mask)^offset, parity(after_state,mask)^offset


def run_trial(seed,case,policy):
    if case not in CASES or policy not in POLICIES:
        raise ValueError('UNREGISTERED_CASE_OR_POLICY')
    meters=setup(seed)
    learner=InterventionSemantics(meters,protocol=policy)
    while (query:=learner.next_query()) is not None:
        before,after=challenge_reading(seed,meters,case,*query)
        learner.observe(*query,before,after)
    report=learner.seal()
    # The outcome is a DIFFERENCE between two readings; the learner is never
    # handed either teacher state or a single absolute parity truth label.
    correct=covered=wrong=0
    state_pairs=tuple(combinations(range(8),2))
    for index,m in enumerate(meters):
        for a,b in state_pairs:
            # Context=1 tests generalization of claimed context invariance.
            true_mask=physical_mask(index,meters,case,context=1)
            expected=parity(a,true_mask)^parity(b,true_mask)
            predicted=learner.predict_delta(m.name,a^b)
            if predicted is not None:
                covered += 1
                right=(predicted==expected)
                correct+=int(right)
                wrong+=int(not right)
    return {'seed':seed,'case':case,'policy':policy,'correct':correct,
            'covered':covered,'wrong':wrong,'opportunities':84,
            'supported_meters':sum(v is not None for v in report['inferred_masks'].values()),
            'revised_meters':sum(v=='REVISED_FUNCTIONAL_MASK' for v in report['meter_status'].values()),
            'abstaining_meters':sum(v.endswith('ABSTAIN') for v in report['meter_status'].values()),
            'source_declared_masks_retained':tuple(m.declared_mask for m in meters)==
                 tuple(report['claimed_masks'][m.name] for m in meters),
            'meter_report':report}


def run_study(seeds):
    records=[run_trial(seed,case,policy) for seed in seeds for case in CASES
             for policy in POLICIES]
    summary={}
    for case in CASES:
        summary[case]={}
        for policy in POLICIES:
            group=[r for r in records if r['case']==case and r['policy']==policy]
            summary[case][policy]={key:sum(r[key] for r in group) for key in
                ('correct','covered','wrong','opportunities','revised_meters',
                 'abstaining_meters')}
            summary[case][policy]['action_activations']=sum(
                r['meter_report']['action_activations'] for r in group)
            summary[case][policy]['meter_bit_reads']=sum(
                r['meter_report']['meter_bit_reads'] for r in group)
    return {'study':'MENTRA_V12_INTERVENTION_SEMANTICS','seeds':list(seeds),
            'cases':list(CASES),'policies':list(POLICIES),'summary':summary,
            'records':records}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('development','fresh'),required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    data=run_study(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps(data['summary'],sort_keys=True))

if __name__=='__main__':main()
