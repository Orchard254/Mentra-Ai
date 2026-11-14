"""Read the actual persisted E112 trials and produce a provenance-oriented report."""
import hashlib,json,platform
from pathlib import Path
from e112_missing_letters import HERE,HARD,HARD_POS,HARD_REV

SEEDS=(1301,1302,1303)
PARTS=['familiar_reserved','failed_words_reserved','new_word_types','nonce_strings','development']

def aggregate():
    trials=[]
    for seed in SEEDS:
        p=HERE/'results'/f'seed_{seed}'
        char=json.loads((p/'report.json').read_text())
        memory=json.loads((p/'memory_report.json').read_text())
        random=json.loads((p/'random_embedding_control.json').read_text())
        older=json.loads((p/'prior_recognizer_baseline.json').read_text())
        trials.append({'seed':seed,'character':char,'memory':memory,'random_control':random,'prior_recognizer':older})
    def t_sum(source):
        return {'correct':sum(d['correct'] for d in source),'total':sum(d['total'] for d in source)}
    combined={}
    for part in PARTS:combined['character_'+part]=t_sum([d['character']['eval'][part] for d in trials])
    for part in ['familiar_reserved','hardword_reserved']:
        combined['memory_'+part]=t_sum([d['memory'][part] for d in trials])
        combined['unique_pattern_dictionary_'+part]=t_sum([d['memory'][part]['train_word_bank_unique_match'] for d in trials])
    combined['random_frozen_chars_new_word_types']=t_sum([d['random_control']['new_test'] for d in trials])
    combined['random_frozen_chars_nonce']=t_sum([d['random_control']['new_nonce'] for d in trials])
    prior={}
    for n in ('1','2','3'):
        prior[n]=t_sum([d['prior_recognizer']['results'][n] for d in trials])
    by_num={}
    for task,part in [('familiar_memory','familiar_reserved'),('known_failures_memory','hardword_reserved')]:
        by_num[task]={}
        for n in ('1','2','3'):
            by_num[task][n]=t_sum([d['memory'][part]['per_missing'][n] for d in trials])
    for task,part in [('unknown_chars','new_word_types'),('nonce_chars','nonce_strings'),('familiar_chars','familiar_reserved')]:
        by_num[task]={}
        for n in ('1','2','3'):
            by_num[task][n]=t_sum([d['character']['eval'][part]['by_missing_count'][n] for d in trials])
    for key in combined.values():key['accuracy']=round(key['correct']/key['total'],6)
    for key in prior.values():key['accuracy']=round(key['correct']/key['total'],6)
    for group in by_num.values():
        for key in group.values():key['accuracy']=round(key['correct']/key['total'],6)
    sizes={}
    for s in SEEDS:
        p=HERE/'results'/f'seed_{s}'
        sizes[str(s)]={name:{'bytes':(p/name).stat().st_size,'sha256':hashlib.sha256((p/name).read_bytes()).hexdigest()}
           for name in ['masked_letter_head.pt','familiar_memory_head.pt']}
    return {'experiment':'E112_frozen_parent_missing_letters','status':'FAMILIAR RECALL SUCCESS; UNKNOWN-WORD GENERALIZATION NOT ESTABLISHED',
        'parent_lineage':'E111 on E106 surrogate (E105 original checkpoints unavailable)',
        'seeds':list(SEEDS),'dataset_seed':112031,'unique_heldout_new_words':270,
        'same_word_types_reused_across_seeds':True,'hard_words':HARD,'historical_sources':{'POS/cloze':HARD_POS,'E109 reversal':HARD_REV},
        'comparison':combined,'per_missing_letter_count':by_num,'E106_prior_110_known_word_recognizer_deleted_underscores':prior,
        'new_trainable_parameters':{'character':trials[0]['character']['params_new'],'memory':trials[0]['memory']['trained_params']},
        'frozen_params':trials[0]['character']['params_frozen'],
        'word_type_counts':trials[0]['character']['data'],'training_examples':{
            'character_per_run':trials[0]['character']['training_examples'],
            'memory_per_run':trials[0]['memory']['trained_examples']},
        'optimizer_steps':{'character':700,'memory':500},
        'times_seconds':{'character':[d['character']['time_seconds'] for d in trials],
                         'memory':[d['memory']['training_seconds'] for d in trials]},
        'saved_weight_files':sizes,
        'sources_of_evidence':{'reports':'results/seed_*/report.json + memory_report.json','prior_failure_counts':'mentra_e111/error_selection.json',
        'prior_reversal_mistakes':'mentra_e109/results/seed_*/report.json'},
        'caveats':['Previously seen hard word failures were from category/cloze/reversal tasks, not missing-letter tasks',
            'Character model predicts only at known underscore positions and preserves all other letters',
            'A masked unknown spelling can have many valid completions and no unique answer',
            'No prospective independent sealed examination; development was iterative',
            'Model does not beat a simple familiar-word pattern matching baseline',
            'Random frozen embeddings perform similarly to trained E106 embeddings on novel word types',
            'No broad-language understanding, no E105 original weights, no accepted Academy promotion']}

if __name__=='__main__':
    d=aggregate()
    (HERE/'summary.json').write_text(json.dumps(d,indent=2))
    for k,v in d['comparison'].items():print(f"{k}: {v['correct']}/{v['total']} = {v['accuracy']:.1%}")
    print('new_params',d['new_trainable_parameters'],'frozen',d['frozen_params'])