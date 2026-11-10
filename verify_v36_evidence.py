"""Read-only V36 evidence verifier. No model training or source modification."""
from __future__ import annotations
import glob
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
FRESH_SEEDS=(56801,56802,56803,56804,56805)
ARMS=('full352','full_strict','random32','disagreement32','stratified32','certified96')
TASKS=11

def read_all():
    out=[]
    for seed in FRESH_SEEDS:
        p=ROOT/f'docs/research/V36_FRESH_SEED_{seed}.json'
        assert p.is_file(),str(p)
        data=p.read_bytes()
        obj=json.loads(data)
        assert obj['seeds']==[seed]
        assert obj['arms']==list(ARMS)
        assert len(obj['records'])==len(ARMS)
        assert {v['arm'] for v in obj['records']}==set(ARMS)
        out.append((p,data,obj))
    return out

def verify():
    out=read_all()
    totals={arm:{} for arm in ARMS}
    records=[]
    for p,b,d in out:
        seen=set()
        for row in d['records']:
            arm=row['arm']
            assert row['seed']==d['seeds'][0]
            assert (row['seed'],arm) not in seen
            seen.add((row['seed'],arm))
            records.append(row)
            assert len(row['stages'])==TASKS
            assert [s['stage'] for s in row['stages']]==list(range(TASKS))
            assert row['final_possible']==TASKS*128
            assert row['final_correct']==sum(v['correct'] for v in row['stages'][-1]['heldout'])
            assert row['acquisition_correct']==sum(s['heldout'][-1]['correct'] for s in row['stages'])
            assert row['current_labels']==sum(s['queried_unique_labels'] for s in row['stages'])
            assert row['steps']==sum(s['optimizer_steps'] for s in row['stages'])
            assert row['routes']==sum(1 for s in row['stages'] if not s['reused'])
            assert row['steps']==row['routes']*240
            assert row['all_old_adapter_hashes_stable'] and row['native_source_stable']
            assert row['wrong_reuse']==sum(s['reused'] and not s['reuse_correct'] for s in row['stages'])
            assert row['undertrained_reuse']==sum(s['subthreshold_reuse_audit_only'] for s in row['stages'])
            for s in row['stages']:
                assert s['old_adapter_stable'] and s['base_frozen_after_first']
                assert s['no_old_labels_replayed'] and s['no_test_truth_leak']
                assert len(s['heldout'])==s['stage']+1
                assert all(v['possible']==128 for v in s['heldout'])
                assert s['optimizer_steps'] in (0,240)
                assert s['queried_unique_labels']==(352 if not s['reused'] else
                       150 if arm=='certified96' else 32 if arm in ('random32','disagreement32','stratified32') else 352)
                if s['reused'] and arm in ('stratified32','certified96'):
                    assert s['grammar_coverage']==32
                if s['stage']>0 and arm=='certified96' and s['reused']:
                    assert s['router_queried_labels']==150
                if s['stage']==0:assert not s['reused']
            for name in ('form','noun'):
                probe=row['negative_controls'][name]
                assert probe['teacher_only_rule']==name
                assert not probe['teacher_rule_exposed_to_selector']
                assert probe['train_truth_changes']>0
                assert probe['test_truth_changes']>=0
                assert probe['heldout_possible']==128
                assert probe['queried_labels']<=352
            for field in ('final_correct','final_possible','acquisition_correct','net_forgetting',
                          'reused','wrong_reuse','undertrained_reuse','routes','steps','current_labels','cpu_process_seconds'):
                totals[arm][field]=totals[arm].get(field,0)+row[field]
            for rule in ('form','noun'):
                k=rule+'_false_reuse'
                totals[arm][k]=totals[arm].get(k,0)+int(row['negative_controls'][rule]['accepted_false_equivalence'])
            totals[arm]['auxiliary_labels']=totals[arm].get('auxiliary_labels',0)+sum(row['negative_controls'][k]['queried_labels'] for k in ('form','noun'))
            totals[arm]['training_label_presentations']=totals[arm].get('training_label_presentations',0)+row['steps']*32
    assert len(records)==len(FRESH_SEEDS)*len(ARMS)
    for arm in ARMS:
        expect=totals[arm]
        expect['seeds']=len(FRESH_SEEDS)
        for _,_,d in out:
            sm=d['summary'][arm]
            for field in ('final_correct','final_possible','reused','wrong_reuse','undertrained_reuse','routes','steps','current_labels','cpu_process_seconds'):
                assert abs(sm[field]-sum(x[field] for x in d['records'] if x['arm']==arm))<1e-7
            for name in ('form','noun'):
                assert sm[name+'_false_reuse']==sum(
                    int(x['negative_controls'][name]['accepted_false_equivalence'])
                    for x in d['records'] if x['arm']==arm)
    assert totals['certified96']['final_correct']==7040
    assert totals['certified96']['current_labels']==15522
    assert totals['full352']['current_labels']==19360
    assert totals['certified96']['undertrained_reuse']==0
    assert totals['certified96']['form_false_reuse']==0
    assert totals['certified96']['noun_false_reuse']==1
    assert totals['full_strict']['noun_false_reuse']==0
    manifest=[{'file':p.name,'seed':d['seeds'][0],'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()} for p,b,d in out]
    flags={
      'integrity':True,
      'heldout_quality':totals['certified96']['final_correct']>=6800 and totals['certified96']['final_correct']>=totals['full352']['final_correct']-10 and totals['certified96']['net_forgetting']==0,
      'annotation_savings':totals['certified96']['current_labels']<=0.85*totals['full352']['current_labels'],
      'known_pool_96_percent_quality':totals['certified96']['undertrained_reuse']==0,
      'curriculum_reuse':totals['certified96']['reused']>=16 and totals['certified96']['steps']<=totals['full352']['steps']+480,
      'form_exception':totals['certified96']['form_false_reuse']==0,
      'noun_exact_equivalence':totals['certified96']['noun_false_reuse']==0,
      'cpu_ratio':totals['certified96']['cpu_process_seconds']<=1.5*totals['full352']['cpu_process_seconds'],
    }
    summary={
      'study':'MENTRA_V36_STRATIFIED_REUSE_FRESH','phase':'prospectively_locked_fresh',
      'prereg_git_commit':'549120f2f7672d8cb06dc452c0f3def7adb3946f',
      'seeds':list(FRESH_SEEDS),'arms':list(ARMS),'model_arm_runs':len(records),
      'sequential_skill_stages':len(records)*TASKS,
      'summary':totals,'gates':flags,
      'annotation_savings_pct':100*(1-totals['certified96']['current_labels']/totals['full352']['current_labels']),
      'cpu_ratio_vs_full352':totals['certified96']['cpu_process_seconds']/totals['full352']['cpu_process_seconds'],
      'raw_file_manifest':manifest,
      'source_integrity':{'mentra/stratified_skill_reuse.py':'64f6e12ce4c104b302e2cfa871d2624ba58ca9e8',
                          'tests/test_stratified_skill_reuse.py':'8520cafb810a43fbcf3946acc0f86b3078b768e5'},
      'warnings':['Noun-dependent near-match failed exact equivalence in 1/5 certified seeds',
                   'All fresh models share a researcher-specified finite synthetic grammar and labels assumed honest',
                   'A known-pool 96% statistical certificate is NOT a global exact equivalence certificate',
                   'No shared Transformer weights changed after first skill and genuinely new task cost is unchanged',
                   'Original repository complete CI not run; local 10 new focused tests passed',
                   'Current seeded pseudo-random verification is not adversary-secret and is not robust to adaptive malicious teacher'],
    }
    return summary

if __name__=='__main__':
    s=verify()
    p=ROOT/'docs/research/NATIVE_STRATIFIED_REUSE_V36_FRESH_SUMMARY_2026-11-10.json'
    p.write_text(json.dumps(s,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'gates':s['gates'],'savings_pct':s['annotation_savings_pct'],
                      'cpu_ratio':s['cpu_ratio_vs_full352'],'raw_file_manifest':s['raw_file_manifest']},sort_keys=True,indent=2))
