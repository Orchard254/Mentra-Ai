from pathlib import Path
from collections import defaultdict,Counter
import json,hashlib,glob,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
ERRORS=defaultdict(list); sources=[]
e107_trials=sorted(glob.glob(str(ROOT/'mentra_e107/results/source_*/report.json'))) or sorted(glob.glob(str(HERE/'historical_evidence/E107/source_*.json')))
for trial in e107_trials:
    raw=Path(trial).read_bytes();d=json.loads(raw);sources.append({'experiment':'E107','trial':Path(trial).parent.name if Path(trial).name=='report.json' else Path(trial).stem,'file_sha256':hashlib.sha256(raw).hexdigest()})
    for kind in ('word_type_holdout','genuine_e106_oov'):
        for x in d['metrics'][kind]['predictions']:
            if x['gold']!=x['predicted']:
                ERRORS[x['word']].append({'source':'E107','seed':d['source_seed'],'split':d['split_seed'],'test':kind,'gold':x['gold'],'prediction':x['predicted']})
e108_trials=sorted(glob.glob(str(ROOT/'mentra_e108/results/source_*/report.json'))) or sorted(glob.glob(str(HERE/'historical_evidence/E108/source_*.json')))
for trial in e108_trials:
    raw=Path(trial).read_bytes();d=json.loads(raw);sources.append({'experiment':'E108','trial':Path(trial).parent.name if Path(trial).name=='report.json' else Path(trial).stem,'file_sha256':hashlib.sha256(raw).hexdigest()})
    for kind in ('novel_exam','familiar_inductive','familiar_unlabeled_pool'):
        for x in d['pre_adaptation'][kind]['predictions']:
            if x['gold']!=x['predicted']:
                ERRORS[x['word']].append({'source':'E108 Stage A','seed':d['source_seed'],'split':d['split_seed'],'test':kind,'gold':x['gold'],'prediction':x['predicted']})
chosen=['blanket','kettle','crystal','brother','feather','bridge','capture','combine','calculate','escape','monitor','compare']
assert sorted(chosen)==sorted(__import__('lesson_data').LESSONS)
assert all(len(ERRORS[w])>=6 for w in chosen)
d={'experiment':'E111 failure-guided cloze', 'metric':'count of wrong NOUN/VERB predictions in original E107 heldout categories and E108 Stage-A (PRE adaptation) evaluations across 12 trial reports','scope_excluded':'E109/E110 command or reversal errors not used for selecting semantic cloze words',
   'sources':sources,'chosen_words':[{ 'word':w,'previous_errors':len(ERRORS[w]),'original_errors':ERRORS[w]} for w in chosen],
   'all_word_failure_counts':[{ 'word':w,'failures':len(v)} for w,v in sorted(ERRORS.items(),key=lambda kv:(-len(kv[1]),kv[0]))],
   'selection_note':'Six highly error-prone nouns and six highly error-prone verbs chosen for a reasonably clear one-word cloze answer; not claimed to be unique top-12 most frequent across both categories. Historical gold labels describe a selected use, not every possible POS use.'}
(HERE/'error_selection.json').write_text(json.dumps(d,indent=2))
print([(w,len(ERRORS[w])) for w in chosen])