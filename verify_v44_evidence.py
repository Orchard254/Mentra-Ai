"""Read-only V44 raw-evidence verifier; no model training and no GitHub writes."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from mentra.native_lora_factors import DEV_SEEDS,FRESH_SEEDS,ARMS,examples,triplets

def verify(path):
    blob=Path(path).read_bytes();data=json.loads(blob)
    if data['study']!='V44_NATIVE_QKV_LORA_FACTOR_REPRESENTATION':raise AssertionError('BAD_STUDY')
    if data['seeds'] not in (list(DEV_SEEDS),list(FRESH_SEEDS)):raise AssertionError('BAD_SEEDS')
    if len(data['records'])!=len(data['seeds']):raise AssertionError('BAD_RECORD_COUNT')
    for seed,r in zip(data['seeds'],data['records']):
        assert r['seed']==seed
        assert r['source_pretrain_steps']==200
        assert r['source_pretrain_presentations']==6400
        assert (r['source_val_correct']>=92 and r['source_stable_val_mastery'] is not None)==r['source_qualified']
        assert 0<=r['source_test_correct_audit']<=128
        assert set(r['arms'])==set(ARMS)
        pool=triplets(seed,examples(seed,'train'))
        assert len(pool)==512 and all(a==c for a,b,c,act in pool)
        for arm,x in r['arms'].items():
            assert x['possible_new']==640
            assert x['factor_cost']['steps']==300
            assert x['factor_cost']['factor_label_presentations']==19200
            assert x['factor_cost']['distinct_action_labelled_triplets']==512
            assert x['factor_cost']['scrambled']==(arm=='scrambled_lora')
            assert x['rank']==(0 if arm=='pretrained_head_only' else 4)
            assert x['new_trainable_values']==(128 if arm=='pretrained_head_only' else 512)
            assert x['old_correct_before']==x['old_correct_after']==r['source_test_correct_audit']
            assert x['old_native_frozen'] and x['old_route_frozen']
            assert x['no_past_labels_used_in_factor_gradients']
            assert not x['native_model_copied'] and not x['learned_token_embeddings']
            assert not x['explicit_factor_positions']
            assert len(x['stages'])==6
            for stage in x['stages']:
                assert stage['possible']==128
                assert 0<=stage['right']<=stage['coverage']<=128
            assert sum(t['right'] for t in x['stages'][1:])==x['new_correct']
            assert sum(t['coverage'] for t in x['stages'][1:])==x['new_covered']
            assert x['complete_chain']==all(t['coverage']==128 and t['right']>=122 for t in x['stages'])
            assert 0<=x['task_teacher_labels']<=48
    for arm in ARMS:
        rr=[r['arms'][arm] for r in data['records']]
        expected={'chains':sum(x['complete_chain'] for x in rr),
                  'new_correct':sum(x['new_correct'] for x in rr),
                  'new_covered':sum(x['new_covered'] for x in rr),
                  'possible':len(rr)*640,'factor_optimizer_steps':len(rr)*300}
        assert data['summary'][arm]==expected
    assert data['source_qualified']==sum(r['source_qualified'] for r in data['records'])
    return {'verified':True,'sha256':hashlib.sha256(blob).hexdigest(),
            'seed_count':len(data['records']),'arm_records':len(data['records'])*len(ARMS),
            'task_records':len(data['records'])*len(ARMS)*6,
            'source_qualified':data['source_qualified'],'summary':data['summary']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('--output');a=p.parse_args()
    result=verify(a.path)
    if a.output:Path(a.output).write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps(result,sort_keys=True))
