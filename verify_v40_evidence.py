"""Read-only V40 raw-evidence verifier, standard library only."""
import hashlib
import json
import sys
from pathlib import Path

EXPECTED_SEEDS=(60201,60202,60203,60204,60205)
ARMS=('graph_active16','graph_random16','graph_degree3_active16',
      'raw_mlp_active16','raw_mlp_random64','oracle_active16')
TASKS=('AGENT','PATIENT','NEGATION_SWITCH','VERB_SWITCH','TEMPORAL_XOR','COMPOSED_XOR')
EXPECTED_SHA='e89c3de5a5250be4e7832956080e7826b2276ba13ad2ab297e04aca50b3fc2b2'

def verify(path):
    blob=Path(path).read_bytes()
    digest=hashlib.sha256(blob).hexdigest()
    assert digest==EXPECTED_SHA,('RAW_SHA256_MISMATCH',digest)
    d=json.loads(blob)
    assert tuple(d['seeds'])==EXPECTED_SEEDS
    assert len(d['records'])==5
    assert set(d['summary'])==set(ARMS)
    for record,seed in zip(d['records'],EXPECTED_SEEDS):
        assert record['seed']==seed
        assert record['source_correct']==128
        assert record['active_query_count']==16 and record['active_state_coverage']==16
        assert record['random_query_count']==16
        assert record['unique_intervention_pairs']==512
        assert record['intervention_readings']==1536
        assert record['no_factor_bit_labels_used_to_identify'] is True
        assert record['source_native_used_by_factor_classifier'] is False
        assert record['ood_unseen_token_refused'] is True
        assert tuple(record['identified_factor']['positions'])==(1,3,5,6)
        assert record['identified_factor']['raw_example_rows_retained']==0
        assert record['silent_polarity_rewire_correct']=={
            'COMPOSED_XOR':0,'NEGATION_SWITCH':0,'TEMPORAL_XOR':0}
        assert set(record['arms'])==set(ARMS)
        for arm in ARMS:
            x=record['arms'][arm]
            assert len(x['stages'])==6
            assert [z['task'] for z in x['stages']]==list(TASKS)
            assert x['scores']==[z['correct'] for z in x['stages']]
            assert x['masteries']==[z['first_mastery'] for z in x['stages']]
            assert x['new_correct']==sum(x['scores'][1:])
            assert x['total_steps']==960 and x['supervised_presentations']==30720
            assert x['forgotten_old_correct']==0
            assert x['old_native_source_stable'] and x['old_source_route_stable']
            assert x['source_cost_not_used_in_readouts'] is True
            label_count=64 if arm=='raw_mlp_random64' else 16
            assert x['distinct_current_labels_per_task']==label_count
            for i,stage in enumerate(x['stages']):
                assert 0<=stage['correct']<=128 and 0<=stage['val_correct']<=96
                assert stage['optimizer_steps']==160
                assert stage['supervised_presentations']==5120
                assert stage['unique_current_labels']==label_count
                assert stage['old_labeled_replay']==0 and stage['future_test_labels_in_gradients']==0
                assert stage['previous_readout_hashes_unchanged'] is True
                assert len(stage['retained_correct_by_task'])==i+1
                assert stage['retained_correct_by_task']==x['scores'][:i+1]
                m=stage['first_mastery']
                assert m is None or (m%20==0 and 40<=m<=160)
    for arm in ARMS:
        rows=[r['arms'][arm] for r in d['records']]
        summary=d['summary'][arm]
        assert summary['per_task_correct']==[sum(r['scores'][i] for r in rows) for i in range(6)]
        assert summary['new_correct']==sum(r['new_correct'] for r in rows)
        assert summary['forgotten_old_correct']==0
        assert summary['full_chain_mastered']==sum(all(v>=122 for v in r['scores']) for r in rows)
        assert summary['stage_stable_mastery']==[sum(r['masteries'][i] is not None for r in rows) for i in range(6)]
    assert d['summary']['graph_active16']['full_chain_mastered']==5
    assert d['summary']['graph_active16']['new_correct']==3200
    assert d['summary']['graph_random16']['full_chain_mastered']==0
    assert d['summary']['graph_degree3_active16']['full_chain_mastered']==0
    return {'status':'PASS','raw_sha256':digest,'seeds':len(d['records']),
            'arm_runs':len(d['records'])*len(ARMS),
            'stage_records':len(d['records'])*len(ARMS)*6,
            'primary_full_chains':5,'unknown_token_refusals':5,
            'silent_known_token_drift_failure_cases':5*3,
            'source_model_training_is_separate':True}

if __name__=='__main__':
    target=sys.argv[1] if len(sys.argv)>1 else 'docs/research/V40_GRAPH_FRESH_FULL.json'
    print(json.dumps(verify(target),sort_keys=True,indent=2))
