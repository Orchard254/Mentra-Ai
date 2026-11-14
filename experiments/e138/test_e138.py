import json
from pathlib import Path
import e138
import posthoc_audit
BASE=Path(__file__).resolve().parent

def test_training_budget():
    w=e138.make_events(9001,90)
    assert len(w)==540
    assert all(len(e['views'])==3 for e in w)

def test_cross_pair_entity_identity_is_separate():
    a=e138.make_events(9001,90);b=e138.make_events(21102,24)
    an={n for e in a for n in e['names']};bn={n for e in b for n in e['names']}
    assert not(an & bn)

def test_roles_survive_normalization():
    assert e138.replace_names('pzz protects qww','pzz','qww')=='enta protects entb'
    assert e138.swap_names('enta protects entb')=='entb protects enta'

def test_no_exact_heldout_paraphrases_in_training():
    w=e138.make_events(9001,90);forms={x for e in w for x in e['forms']}
    held=[e138.replace_names(e138.HELD_PHRASES[e['key']].format(x=e['names'][0],y=e['names'][1]),*e['names']) for e in w]
    assert not any(s in forms for s in held)

def test_coevent_graph_has_twelve_components_and_perfect_known_phrase_recall():
    w=e138.make_events(9001,90);z=e138.make_events(21102,24)
    g=posthoc_audit.graph_baseline(w,e138.assemble_trials(z,1234,3000))
    assert g['connected_components']==12 and g['template_nodes']==48
    assert g['correct']==3000 and g['ambiguous']==0

def test_finite_template_test_is_not_novel_phrase_test():
    w=e138.make_events(9001,90);z=e138.make_events(21102,24)
    forms={s for e in w for s in e['forms']}
    assert all(q['query'] in forms for q in e138.assemble_trials(z,1234,3000))

def test_saved_summary_no_false_qualification():
    a=json.loads((BASE/'SUMMARY.json').read_text())
    assert a['qualifies'] is False
    assert a['neural_17']['novel']>a['tfidf_ngram']['novel']
    assert a['neural_17']['held']<a['tfidf_ngram']['held']

def test_audit_contains_negative_shuffle_and_no_name_leak():
    a=json.loads((BASE/'AUDIT.json').read_text())
    assert a['train_test_identifier_overlap']==0
    assert a['shuffled']['main_test']['accuracy']<.20
    assert a['non_neural_graph']['accuracy']==1.0

def test_balanced_negation_audit_includes_neutral_comparison():
    a=json.loads((BASE/'NEGATION_AUDIT.json').read_text())
    assert all('unprefixed_over_neutral' in x for x in a.values())