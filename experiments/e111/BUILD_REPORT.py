from pathlib import Path
import json,torch,time,platform,hashlib
from e111_missing_word import HERE,WORDS,tfidf_baseline,LESSONS

seeds=[1301,1302,1303]
run_reports=[json.loads((HERE/'results'/f'seed_{seed}'/'report.json').read_text()) for seed in seeds]
controls=[json.loads((HERE/'results'/f'seed_{seed}'/'context_controls.json').read_text()) for seed in seeds]
metric={}
for label in ('rnn','lexical_only','lexical_plus_frozen_e106'):
    evals=[r['examinations'] if label=='rnn' else c[label] for r,c in zip(run_reports,controls)]
    metric[label]={part:{'correct':sum(x[part]['correct'] for x in evals),
                         'total':sum(x[part]['total'] for x in evals)} for part in ('train','dev','test')}
    for v in metric[label].values():v['accuracy']=round(v['correct']/v['total'],5)
benchmark=tfidf_baseline()
summary={'name':'E111_failure_focused_missing_word','parent':'E110 surrogate (not E105 original or accepted Academy)',
 'seeds':seeds,'distinct_training_sentences':96,'distinct_dev_sentences':24,'distinct_heldout_sentence_templates':48,
 'target_words':list(WORDS),'metrics':metric,'controls':{
     'word_unigram_bigram_tfidf_logistic_regression':{'correct':benchmark['correct'],'total':benchmark['total'],'accuracy':benchmark['accuracy']},
     'constant_12_way_guess':{'correct':4,'total':48,'accuracy':round(1/12,5)}},
 'parent_frozen_parameters_per_run':76705,'new_parameters':{'rnn':41868,'lexical_only':8688,'lexical_plus_frozen_e106':9456},
 'all_old_weights_and_outputs_unchanged':all(r['freeze_verified'] and r['old_predictions_unchanged'] for r in run_reports),
 'selection_criterion':'maximum development correct; reports from three checkpoint lineages; all 48 test examples repeated across seeds',
 'independence_warning':'Data were human-authored and heldout templates are distinct, but original test inspected during model comparison and control development; this is not a sealed independent confirmation. Only 48 unique test examples.',
 'test_leakage_notes':'Every target word is in training vocabulary. The model chooses exactly 1 of 12 outputs. Heldout context words and syntactic forms are partly shared.',
 'scientific_verdict':'FAILED GENERALIZATION TO NEW SENTENCE CONTEXTS; no Academy promotion. Simple TFIDF baseline outperforms neural heads.',
 'software':{'python':platform.python_version(),'torch':torch.__version__},
 'dataset_sha256':hashlib.sha256(json.dumps(LESSONS,sort_keys=True).encode()).hexdigest()}
(HERE/'results_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:{x:f'{v[x]["correct"]}/{v[x]["total"]}' for x in v} for k,v in metric.items()},indent=2))