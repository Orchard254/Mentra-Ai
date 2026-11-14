"""E133 focused invariant tests: data adequacy, label withholding, and immutable checkpoints."""
import hashlib, json, sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import e133_debug_retrain as D

R=Path(__file__).resolve().parent
L=D.E.Lexicon(D.E.build_observations())
SETS=D.data(L)

def test_original_exposure():
    obs=D.E.build_observations()
    for name in ('goat','cow','tractor','truck','cactus','rose'):
        prop=sum(name in D.E.tokenize(x) and not any(k in D.E.tokenize(x) for k in D.GROUPS) for x in obs)
        assert prop==42,(name,prop)
    assert sum('animal' in D.E.tokenize(s) for s in obs)==27
    assert sum('vehicle' in D.E.tokenize(s) for s in obs)==27
    assert sum('plant' in D.E.tokenize(s) for s in obs)==27

def test_all_new_words_in_frozen_lexicon():
    for cat,fact in SETS.values():
        assert all(w in L.ids for r in cat+fact for w in r['tokens'])

def test_no_held_category_supervision():
    for arm,(cat,fact) in SETS.items():
        assert all(not any(w in r['tokens'] for w in D.E.HELD) for r in cat)
        assert all(r['answer'] not in D.GROUPS for r in fact)

def test_correct_trial_counts():
    assert (len(SETS['A'][0]),len(SETS['A'][1]))==(81,504)
    assert (len(SETS['B'][0]),len(SETS['B'][1]))==(108,216)

def test_no_exact_new_training_test_overlap():
    f,c=D.E.split_evaluation();tests={tuple(x['tokens']) for x in f+c}
    assert all(tuple(x['tokens']) not in tests for a in SETS['B'] for x in a)

def test_same_parent_checkpoint_for_both_arms():
    for sd in D.SEEDS:
        for arm in ('A','B'):
            ck=D.torch.load(R/f'seed_{sd}_arm_{arm}.pt',map_location='cpu',weights_only=True)
            h=hashlib.sha256((R/'e132_parent'/f'seed_{sd}_neural.pt').read_bytes()).hexdigest()
            assert ck['parent_sha256']==h
            assert ck['category_targets']==5760 and ck['property_targets']==5760

def test_reconstructed_counts_and_shown_failure():
    result=json.loads((R/'SUMMARY.json').read_text())
    assert result['denominators']=={'known':81,'held':27,'fact':648,'familiar':300}
    assert result['PARENT']['held']==9
    assert result['A']['held']==14
    assert result['B']['held']==10

def test_unknown_words_collapse_to_same_id():
    assert L.ids['<unk>']==L.encode('giraffe')[0]==L.encode('unicorn')[0]

def test_c_posthoc_explicit_holdouts_not_exact_sentence():
    import e133_direct_label_control as C
    l,cat,props=C.build_c()
    assert len(cat)==144 and len(props)==216
    held=[r for r in cat if any(w in r['tokens'] for w in D.E.HELD)]
    assert len(held)==36
    originals={tuple(r['tokens']) for group in D.E.split_evaluation() for r in group}
    assert not any(tuple(r['tokens']) in originals for r in held)

def test_c_results_still_fail_one_seed():
    d=json.loads((R/'DIRECT_LABEL_CONTROL.json').read_text())
    scores={seed:d['seeds'][str(seed)]['scores']['held']['correct'] for seed in D.SEEDS}
    assert scores=={1301:3,1302:7,1303:9}