"""Read-only V41 evidence audit. No training, reruns or reserved-seed generation."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from mentra.native_intervention_factors import FRESH_SEEDS,ARMS,TASKS

BASE=Path(__file__).parent/'docs'/'research'

def verify():
    rows=[]; hashes={};concat=b''
    for seed in FRESH_SEEDS:
        p=BASE/f'V41_FRESH_{seed}.json'
        raw=p.read_bytes()
        hashes[str(seed)]=hashlib.sha256(raw).hexdigest()
        concat+=raw
        rec=json.loads(raw)
        assert rec['seed']==seed and rec['source_correct']==128
        assert rec['source_steps']==200 and rec['source_presentations']==6400
        assert rec['actions']=={'unique_triplets':512,'sensor_sequence_views':1536}
        assert set(rec['results'])==set(ARMS)
        for arm,r in rec['results'].items():
            assert len(r['stages'])==6 and r['new_five_possible']==640
            assert r['old_labeled_examples_in_factor_or_new_task_gradients']==0
            assert r['source_native_unchanged'] and (r['old_route_unchanged'] or arm in ('graph_reference','oracle_reference','native_local_scratch'))
            assert r['abstained_stages']==sum(x['abstained'] for x in r['stages'])
            assert r['new_five_correct']==sum(x['test_correct'] for x in r['stages'][1:] if x['test_correct'] is not None)
            assert r['all_six_mastered']==all(x['test_correct'] is not None and x['test_correct']>=122 for x in r['stages'])
            for stage in r['stages']:
                assert stage['selected_current_labels'] in (0,16)
                assert stage['optimizer_steps'] in (0,160)
                if stage['abstained']:
                    assert stage['selected_current_labels']==0 and stage['test_correct'] is None
                else:
                    assert stage['selected_current_labels']==16 and stage['optimizer_steps']==160
            if arm.startswith('native_'):
                assert len(r['factor_recovery']['by_channel_correct_up_to_sign'])==4
                assert r['factor_pretraining']['unique_action_labeled_triplets']==512
                assert r['factor_pretraining']['steps']==300
                assert r['factor_pretraining']['presentations']==19200
            if arm=='native_local_branch':
                assert r['all_six_mastered'] and r['new_five_correct']==640
                assert r['factor_recovery']['by_channel_correct_up_to_sign']==[128]*4
                assert r['old_source_retention_delta']==0
                assert r['old_route_unchanged'] and r['native_weights_unchanged'] is False
                assert r['extra_native_copy_retained'] and r['extra_native_copy_parameters']==8232
                assert r['ood_guard']=='REFUSE_UNSEEN_FACTOR_TOKEN'
                assert set(r['semantic_drift_control'])=={'NEGATION_SWITCH','TEMPORAL_XOR','COMPOSED_XOR'}
                assert all(x['right']==0 and x['possible']==128 for x in r['semantic_drift_control'].values())
            if arm=='native_local_scratch':
                assert r['old_source_test_before'] is None and r['old_source_retention_delta'] is None
                assert not r['old_source_pretraining_charged']
        rows.append(rec)
    summary={}
    for arm in ARMS:
        rr=[rec['results'][arm] for rec in rows]
        summary[arm]={
            'full_chains':sum(x['all_six_mastered'] for x in rr),
            'new_five_correct':sum(x['new_five_correct'] for x in rr),
            'new_five_potential':3200,
            'new_five_scored':128*sum(not y['abstained'] for x in rr for y in x['stages'][1:]),
            'abstained_stages':sum(x['abstained_stages'] for x in rr),
            'old_source_answer_delta':None if arm=='native_local_scratch' else sum(x['old_source_retention_delta'] for x in rr),
            'stable_val_masteries':sum(y.get('first_mastery') is not None for x in rr for y in x['stages']),
        }
        if arm.startswith('native_'):
            summary[arm]['factor_recovery_by_channel']=[sum(x['factor_recovery']['by_channel_correct_up_to_sign'][j] for x in rr) for j in range(4)]
    data={
        'study':'MENTRA_V41_NATIVE_INTERVENTION_FACTORS','seeds':list(FRESH_SEEDS),
        'arms':list(ARMS),'independent_models':5,'arm_runs':len(rows)*len(ARMS),
        'total_stage_slots':len(rows)*len(ARMS)*6,
        'raw_per_seed_sha256':hashes,'raw_concat_sha256':hashlib.sha256(concat).hexdigest(),
        'raw_concat_bytes':len(concat), 'summary':summary,
        'hard_gates':{
            'source_qualification':all(r['source_correct']>=122 for r in rows),
            'branch_factor_recovery':sum(all(v==128 for v in r['results']['native_local_branch']['factor_recovery']['by_channel_correct_up_to_sign']) for r in rows),
            'branch_full_chains':summary['native_local_branch']['full_chains'],
            'branch_old_loss_zero':summary['native_local_branch']['old_source_answer_delta']==0,
            'old_pretraining_forward_transfer':summary['native_local_branch']['full_chains']>summary['native_local_scratch']['full_chains'],
            'ood_refusal':5,
            'semantic_drift_affected_wrong':1920,
        },
        'scope':[
            'Researcher-specified action IDs and four factor positions, including voice-driven noun swapping',
            'Native model updated via eight factor token embedding rows; source retained by a full separate native copy',
            '16/16 distinct Boolean factor configurations have task labels; no heldout factor-state generalization',
            'Degree-four complete polynomial basis engineered, not discovered',
            'No prior AGENT source-to-target advantage observed against a scratch native factor learner',
            'Action-triplet IDs, current task labels, source training, parameters and optimizer presentations separately costed',
            'Five independent seeds, synthetic environment, no natural-language understanding or open-world semantics',
        ],
    }
    assert data['hard_gates']['branch_factor_recovery']>=4
    assert data['hard_gates']['branch_full_chains']>=4
    assert data['hard_gates']['branch_old_loss_zero']
    assert not data['hard_gates']['old_pretraining_forward_transfer']
    return data

if __name__=='__main__':
    d=verify()
    path=BASE/'NATIVE_FACTOR_INTERNALIZATION_V41_FRESH_SUMMARY_2026-11-10.json'
    path.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'status':'PASS','seeds':d['seeds'],'arm_runs':d['arm_runs'],
        'stage_slots':d['total_stage_slots'],'summary':d['summary'],
        'hard_gates':d['hard_gates'],'raw_sha256':d['raw_concat_sha256']},sort_keys=True))
