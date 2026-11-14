from pathlib import Path
import json,collections
HERE=Path(__file__).resolve().parent
seeds=(1301,1302,1303)
two=[json.loads((HERE/'results'/f'seed_{s}'/'report.json').read_text()) for s in seeds]
direct=[json.loads((HERE/'results_direct'/f'seed_{s}'/'report.json').read_text()) for s in seeds]
new=json.loads((HERE/'new_confirmation.json').read_text())
summary={'experiment':'E115 verified-feedback cross-skill training','status':'negative on naturally occurring repairs; selective abstention works',
         'seeds':list(seeds),'parents':'E106 surrogate research lineage E108-E114, not accepted Academy',
         'old_parameters_per_seed':two[0]['old_frozen_parameters'],
         'two_gate_parameters':two[0]['new_parameters'],
         'direct_parameters':direct[0]['params'],
         'data_counts':{'train_samples_by_seed':[x['train']['trained_examples'] for x in two],
                        'train_helpful_by_seed':[x['train']['helpful'] for x in two],
                        'train_harmful_by_seed':[x['train']['harmful'] for x in two]},
         'metrics':{},'new_confirmation_metrics':{},'new_confirmation_word_splits':new['splits']}
for category in ('test_known','test_oov','confirmation_known','confirmation_oov','historical_greedy'):
    summary['metrics'][category]={}
    for label in ('old','E113_fixed','E114_learned','E115_two_stage','E115_direct'):
        a=[]
        for i in range(3):
            score=two[i]['scores'][category]
            dr=direct[i]['scores'][category]
            if label=='old': m=score['baselines']['unchanged']
            elif label=='E113_fixed':m=score['baselines']['e113_fixed_gate']
            elif label=='E114_learned':
                old=json.loads((HERE.parent/'mentra_e114'/'results'/f'seed_{seeds[i]}'/'report.json').read_text())
                m=old['results'][category]['model']
            elif label=='E115_two_stage':m=score['model']
            else:m=dr['direct']
            a.append(m)
        fields=('correct','total','repaired','broken','changed','queries')
        summary['metrics'][category][label]={f:sum(x.get(f,0) or 0 for x in a) for f in fields}
        v=summary['metrics'][category][label];v['accuracy']=round(v['correct']/v['total'],5)
for cohort in ('new_real','new_one_edit_near_bank'):
    summary['new_confirmation_metrics'][cohort]={}
    for label,orig in [('old','unchanged'),('E113_fixed','e113_fixed_gate'),('E114_learned','E114'),('E115_two_stage','two_gate'),('E115_direct','direct')]:
        ms=[new['seeds'][str(s)][cohort]['scores'][orig] for s in seeds]
        obj={f:sum(x.get(f,0) or 0 for x in ms) for f in ('correct','total','repaired','broken','changed','queries')}
        obj['accuracy']=round(obj['correct']/obj['total'],5)
        summary['new_confirmation_metrics'][cohort][label]=obj
(HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2)[:8500])