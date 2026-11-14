"""Focused diagnostic tests; do not depend on guessed future behavior."""
from pathlib import Path
import json, hashlib
import run_probe as Q
import diagnose as D

def test_observation_labels_grounded():
    obs=Q.E.build_observations()
    assert Q.observed_category_examples(obs)==['cow','horse','sheep']
    assert not any('goat' in Q.E.tokenize(s) and 'animal' in Q.E.tokenize(s) for s in obs)

def test_saved_checkpoint_unchanged():
    r=json.loads((Path(__file__).parent/'RESULTS.json').read_text())
    lex=Q.E.Lexicon(Q.E.build_observations())
    for row in r['predictions']:
        model,sha=Q.get_model(row['seed'],row['arm'],lex)
        assert sha==row['checkpoint_sha256']

def test_raw_rank_is_unrestricted():
    r=json.loads((Path(__file__).parent/'RESULTS.json').read_text())
    assert len(r['predictions'])==12
    # Cars, plants, and unrelated words are *allowed* by the model; not filtered.
    first=next(x for x in r['predictions'] if x['seed']==1301 and x['arm']=='PARENT')
    assert first['cases'][0]['raw_top12'][0]['word']=='car'
    assert first['cases'][0]['raw_top12'][1]['word']=='rose'

def test_category_influence_failure():
    d=json.loads((Path(__file__).parent/'SUMMARY.json').read_text())
    assert len(d['per_model'])==12
    for row in d['per_model']:
        assert len(set(row['top1_by_category'].values()))==1
        assert row['TV_animal_vs_plant'] < .05

def test_natural_instruction_not_supported():
    d=json.loads((Path(__file__).parent/'SUMMARY.json').read_text())
    assert d['unknown_words_in_open_instruction']==['animals','give','list','me']