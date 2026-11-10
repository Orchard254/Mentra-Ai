"""Independent read-only V45 research evidence verifier. Never trains a model."""
from __future__ import annotations
from pathlib import Path
import hashlib,json,sys

EXPECTED_SEEDS=(64601,64602,64603,64604,64605)
ARMS=('source','scratch','scratch_with_embeddings','scratch_with_attention',
      'scratch_with_mlp','scratch_with_final_norm','source_reset_embeddings',
      'source_reset_attention','source_reset_mlp','source_reset_final_norm')
GROUPS=('embeddings','attention','mlp','final_norm')


def verify(directory):
    directory=Path(directory)
    observed=[];raw_hashes={}
    for seed in EXPECTED_SEEDS:
        path=directory/f'fresh_{seed}.json'
        blob=path.read_bytes()
        raw_hashes[str(seed)]=hashlib.sha256(blob).hexdigest()
        record=json.loads(blob)
        assert record['seed']==seed
        assert record['source_steps']==200
        assert record['source_presentations']==6400
        assert record['source_native_digest_unchanged'] is True
        assert record['source_route_digest_unchanged'] is True
        assert record['source_qualified']==(record['source_val_correct']>=92 and record['source_stable_val_mastery'] is not None)
        assert 0<=record['source_val_correct']<=96
        assert 0<=record['source_heldout_audit_correct']<=128
        assert set(record['group_changes'])==set(GROUPS)
        assert all(d['parameter_values']>0 and len(d['source_sha256'])==64 and len(d['initial_sha256'])==64 for d in record['group_changes'].values())
        assert set(record['runs'])==set(ARMS)
        for arm in ARMS:
            r=record['runs'][arm]
            assert r['arm']==arm
            assert r['possible_new']==640
            assert r['frozen_base_intact'] is True
            assert r['no_old_labels_in_new_gradients'] is True
            assert r['token_id_shortcut'] is False
            assert r['factor_cost']['steps']==300
            assert r['factor_cost']['factor_label_presentations']==19200
            assert r['factor_cost']['distinct_action_labelled_triplets']==512
            assert r['factor_cost']['scrambled'] is False
            assert 0<=r['new_correct']<=r['new_covered']<=640
            assert len(r['stages'])==6
            assert all(0<=s['right']<=s['coverage']<=128 for s in r['stages'])
            assert r['complete_chain']==all(s['coverage']==128 and s['right']>=122 for s in r['stages'])
            assert sum(s['right'] for s in r['stages'][1:])==r['new_correct']
            assert sum(s['coverage'] for s in r['stages'][1:])==r['new_covered']
            acc=r['factor_accuracy_up_to_sign']
            assert len(acc['individual_correct_up_to_sign'])==4
            assert all(64<=v<=128 for v in acc['individual_correct_up_to_sign'])
            assert acc['joint_full_state']==all(v==128 for v in acc['individual_correct_up_to_sign'])
            assert r['old_source_training_used_for_this_arm']==(arm!='scratch')
        observed.append(record)
    summary={arm:{'chains':sum(int(r['runs'][arm]['complete_chain']) for r in observed),
                  'correct':sum(r['runs'][arm]['new_correct'] for r in observed),
                  'covered':sum(r['runs'][arm]['new_covered'] for r in observed),
                  'possible':5*640}
             for arm in ARMS}
    qual=sum(r['source_qualified'] for r in observed)
    localization=[]
    for g in GROUPS:
        if (summary['scratch']['chains']>=4 and summary[f'scratch_with_{g}']['chains']<=1
                and summary[f'source_reset_{g}']['chains']>=4 and summary['source']['chains']<=1):
            localization.append(g)
    verdict={'source_qualified':qual,
             'certified_transfer':qual==5 and summary['source']['chains']>=4 and summary['source']['correct']>=.95*3200 and summary['source']['covered']==3200,
             'single_group_candidates':localization,
             'localization_verdict':'CANDIDATE' if localization else 'NO_SINGLE_GROUP_CAUSAL_LOCALIZATION',
             'summaries':summary,'raw_sha256':raw_hashes,
             'checked_seed_count':len(observed),'checked_arm_count':len(observed)*len(ARMS),
             'checked_task_stages':len(observed)*len(ARMS)*6}
    return verdict

if __name__=='__main__':
    report=verify(sys.argv[1] if len(sys.argv)>1 else '/mnt/data/mentra_v45/results')
    print(json.dumps(report,sort_keys=True,indent=2))
