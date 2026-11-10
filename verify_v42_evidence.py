"""Read-only V42 evidence verifier: no training, optimizer or repo writes."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

SEEDS=[62201,62202,62203,62204,62205]
ARMS=['pretrained_sidecar','scratch_sidecar','frozen_head_only','scrambled_actions','oracle_features']
TASKS=['AGENT','PATIENT','NEGATION_SWITCH','VERB_SWITCH','TEMPORAL_XOR','COMPOSED_XOR']


def inspect(path):
    raw=Path(path).read_bytes(); data=json.loads(raw)
    assert data['seeds']==SEEDS
    assert [x['seed'] for x in data['records']]==SEEDS
    computed={}
    for arm in ARMS:
        pool=[]
        for rec in data['records']:
            assert rec['old_source_steps']==200
            assert 0<=rec['old_source_correct']<=128
            assert sorted(rec['results'])==sorted(ARMS)
            r=rec['results'][arm]
            assert len(r['stages'])==len(TASKS)
            assert [stage['task'] for stage in r['stages']]==TASKS
            assert r['old_source_correct_before']==rec['old_source_correct']
            assert r['old_source_correct_after']==rec['old_source_correct']
            assert r['old_native_unchanged'] and r['old_route_unchanged']
            assert r['old_labels_replayed']==0 and r['extra_native_copies']==0
            assert r['new_five_correct']==sum(x['right'] for x in r['stages'][1:])
            assert r['new_five_covered']==sum(x['coverage'] for x in r['stages'][1:])
            assert all(0<=x['right']<=x['coverage']<=x['possible']==128 for x in r['stages'])
            assert all(x['selected_teacher_labels'] in (0,8) for x in r['stages'])
            if arm!='oracle_features':
                f=r['factor_fit']; assert f['steps']==300
                assert f['presentations']==19200 and f['unique_action_id_triplets']==512
                assert f['native_trainable_values']==0
                assert r['extra_sidecar_parameters']==1213
                assert r['factor_recovery']['possible_each']==128
                assert len(r['factor_recovery']['individual_correct_up_to_sign'])==4
            else:
                assert r['factor_fit'] is None and r['extra_sidecar_parameters']==0
            if r['all_six_mastered']:
                assert all(x['coverage']==128 and x['right']>=122 for x in r['stages'])
                assert all(x['selected_teacher_labels']==8 for x in r['stages'])
                assert all(x['distinct_heldout_unlabelled_states']==8 for x in r['stages'])
            pool.append(r)
        computed[arm]={
            'complete_chains':sum(x['all_six_mastered'] for x in pool),
            'new_five_right':sum(x['new_five_correct'] for x in pool),
            'new_five_covered':sum(x['new_five_covered'] for x in pool),
            'new_five_possible':3200,
            'old_correct_lost':sum(x['old_source_correct_before']-x['old_source_correct_after'] for x in pool),
            'factor_joint_recovery_seeds':None if arm=='oracle_features' else sum(x['factor_recovery']['joint_full_state'] for x in pool),
            'out_of_family_and_refused':sum(x['out_of_family_and_refused'] for x in pool),
            'source_unchanged':all(x['old_native_unchanged'] and x['old_route_unchanged'] for x in pool),
            'current_teacher_labels':sum(sum(s['selected_teacher_labels'] for s in x['stages']) for x in pool),
            'mean_lookup_coverage':sum(sum(s.get('memorizer_coverage',0) for s in x['stages']) for x in pool)/30,
        }
    assert computed==data['summary'],'SUMMARY_MISMATCH'
    assert sum(r['old_source_correct']>=122 for r in data['records'])==4,'MISSING_SOURCE_FAILURE'
    assert data['records'][1]['seed']==62202 and data['records'][1]['old_source_correct']==58,'SOURCE_62202_FAILURE_MUST_REMAIN'
    s62204=data['records'][3]['results']['pretrained_sidecar']
    assert s62204['new_five_covered']==384 and s62204['factor_recovery']['individual_correct_up_to_sign'][1]==72,'FACTOR_FAILURE_MUST_REMAIN'
    primary=[r['results']['pretrained_sidecar'] for r in data['records']]
    drift_pass=sum(bool((p['drift'].get('after_new_feedback') is not None) and
                        p['drift'].get('new_trusted_probe_labels')==4 and
                        all(v>=122 for v in p['drift']['after_new_feedback'].values()) and
                        p['drift']['unknown_guard']=='ABSTAIN_UNSEEN_TOKEN') for p in primary)
    assert drift_pass==4,'MISSING_DRIFT_NONSUCCESS'
    assert computed['pretrained_sidecar']['complete_chains']==4
    assert computed['scratch_sidecar']['complete_chains']==5
    assert computed['scrambled_actions']['new_five_covered']==0
    return {'raw_sha256':hashlib.sha256(raw).hexdigest(),
            'raw_size_bytes':len(raw),'seeds':SEEDS,'model_arm_runs':25,'task_records':150,
            'source_qualification_seeds':4,'primary_complete_chains':4,
            'scratch_complete_chains':5,'semantic_repair_pass_seeds':drift_pass,
            'source_gate':'FAIL','full_prereg_certification':'FAIL',
            'bounded_acquisition_gate':'PASS_4_OF_5',
            'transfer_advantage':'NOT_DEMONSTRATED'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw_json');args=p.parse_args()
    print(json.dumps(inspect(args.raw_json),sort_keys=True,indent=2))
