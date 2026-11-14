import json
from pathlib import Path
import pytest
from e137 import PatternMemory,make_world,raw_tfidf,oracle_predict,prediction,tok
from posthoc_prune import make_pruned_copy,score_pruned,contained

HERE=Path(__file__).resolve().parent

def test_raw_tokenization():
 assert tok('Today, the Cow eats grass.')==('today','the','cow','eats','grass')

def test_corpus_size_and_hidden_counts():
 w=make_world(100003)
 assert len(w['sentences'])==224
 assert len(w['features'])==32 and len(w['held'])==24 and len(w['hard'])==8
 assert len(w['anchors'])==4

def test_learner_accepts_only_raw_sentences():
 w=make_world(100003)
 m=PatternMemory().fit(w['sentences'])
 assert len(m.inferred_entities)==32 and m.inferred_entities==set(w['features'])

def test_extracted_patterns_are_observed_not_hardcoded():
 w=make_world(100003)
 m=PatternMemory().fit(w['sentences'])
 # 'has hooves' is actually dropped because its support is too low for the MDL threshold.
 # This is a real limitation, not a test failure we should conceal.
 assert ('has','hooves') not in m.motifs
 assert ('carries','goods') in m.motifs
 assert ('drinks','water') in m.motifs

def test_nested_substring_comparison():
 assert contained(('noted','by'),('is','noted','by','observer'))
 assert not contained(('is','near'),('is','noted','by'))

def test_motif_pruning_reduces_redundant_fragments():
 w=make_world(100003);a=PatternMemory().fit(w['sentences']);b,num=make_pruned_copy(a)
 assert num>0 and len(b.motifs)<len(a.motifs)
 assert ('is','noted') not in b.motifs
 assert ('is','noted','by','observer') in b.motifs

def test_pruning_keeps_class_specific_evidence():
 w=make_world(100003);b,_=make_pruned_copy(PatternMemory().fit(w['sentences']))
 assert ('has','wheels') in b.motifs and ('drinks','water') in b.motifs
 # The pruner cannot restore information discarded by first-stage acceptance.
 assert ('has','hooves') not in b.motifs

def test_repeated_world_is_deterministic():
 a=make_world(100003);b=make_world(100003)
 assert a==b

def test_original_and_fresh_summaries_preserved():
 p=json.loads((HERE/'POSTHOC_SUMMARY.json').read_text())
 assert p['old']['metrics']['pattern_mdl']['correct']==197
 assert p['old']['metrics']['after_pruning']['correct']==263
 assert p['fresh']['metrics']['after_pruning']['correct']==273
 assert p['fresh']['metrics']['raw_unigram']['correct']==273

def test_out_of_style_failure_not_hidden():
 s=json.loads((HERE/'STYLE_STRESS_SUMMARY.json').read_text())
 assert s['metrics']['pattern_pruned']['correct']==194
 assert s['metrics']['raw_unigram']['correct']==266
 assert s['mean_slot_recall']==1