"""Read-only V43 evidence checker; never trains or imports the learner.

Usage: python verify_v43_evidence.py results/v43_fresh_full.json
"""
from __future__ import annotations
import hashlib, json, pathlib, sys
ARMS={'gated_pretrained','ungated_pretrained','skip_only','native_only','scratch_full'}
STAGES=('AGENT','PATIENT','NEGATION_SWITCH','VERB_SWITCH','TEMPORAL_XOR','COMPOSED_XOR')
FRESH=(62401,62402,62403,62404,62405)

def verify(path,required_seeds=None):
    raw=pathlib.Path(path).read_bytes()
    x=json.loads(raw)
    seeds=x['seeds']
    if required_seeds is not None and tuple(seeds)!=tuple(required_seeds):raise AssertionError('SEED_SET_MISMATCH')
    if len(seeds)!=len(set(seeds)) or len(seeds)!=len(x['records']):raise AssertionError('DUPLICATE_OR_MISSING_SEED')
    for row in x['records']:
        if row['seed'] not in seeds or set(row['arms'])!=ARMS:raise AssertionError('BAD_ARM_SET')
        assert row['source_steps']>0 and row['source_train_presentations']==row['source_steps']*32
        assert row['source_heldout_possible']==128
        expected=row['source_validation_correct']>=92 and row['source_stable_validation_mastery'] is not None
        assert expected==row['source_qualification'], 'INVALID_SOURCE_GATE'
        assert row['old_native_unchanged'] and row['old_route_unchanged']
        gate=row['arms']['gated_pretrained'];ungated=row['arms']['ungated_pretrained']
        if not expected:
            assert gate['decision']=='ABSTAIN_SOURCE_UNQUALIFIED'
            assert gate['new_covered']==gate['new_correct']==gate['factor_optimizer_steps']==0
        else:
            assert gate['decision']=='ATTEMPT_REUSE'
            assert gate['new_covered']==ungated['new_covered'] and gate['new_correct']==ungated['new_correct']
        for name,item in row['arms'].items():
            assert item['new_correct']<=item['new_covered']<=item['possible_new']==640
            assert item['native_frozen'] and item['old_route_frozen']
            assert item['old_labels_in_factor_optimizer']==0 and item['extra_full_transformer_copies']==0
            if name=='gated_pretrained' and not expected:continue
            assert item['factor_optimizer_steps']==300 and item['factor_presentations']==19200
            assert len(item['stages'])==6
            assert tuple(s['task'] for s in item['stages'])==STAGES
            assert item['new_correct']==sum(s['right'] for s in item['stages'][1:])
            assert item['new_covered']==sum(s['coverage'] for s in item['stages'][1:])
            assert all(s['right']<=s['coverage']<=s['possible']==128 for s in item['stages'])
            assert item['complete_chain']==all(s['coverage']==128 and s['right']>=122 for s in item['stages'])
    for name in ARMS:
        rr=[r['arms'][name] for r in x['records']]
        summ=x['summary'][name]
        assert summ['complete_chains']==sum(bool(v['complete_chain']) for v in rr)
        assert summ['correct']==sum(v['new_correct'] for v in rr)
        assert summ['covered']==sum(v['new_covered'] for v in rr)
        assert summ['possible']==len(seeds)*640
        assert summ['source_gate_refusals']==sum(v['decision']=='ABSTAIN_SOURCE_UNQUALIFIED' for v in rr)
    return {'verified':True,'seeds':seeds,'record_count':len(x['records']),
            'run_count':len(x['records'])*len(ARMS),
            'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),
            'summary':x['summary']}

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('usage: verify_v43_evidence.py <json>')
    print(json.dumps(verify(sys.argv[1]),indent=2,sort_keys=True))
