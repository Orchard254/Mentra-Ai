from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import pytest,torch,numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import e132_foundation as E
from e132_working_memory import NeuralWorkingMemory

@pytest.fixture(scope='module')
def env():
 observations=E.build_observations();lex=E.Lexicon(observations);facts,cats=E.split_evaluation()
 return observations,lex,facts,cats

def test_alphabet_fixed_and_reusable_words(env):
 obs,lex,_,_=env
 assert len(lex.alphabet)==26
 assert all(lex.counts[w]>=3 for w in lex.words[3:])
 assert all(v<3 for v in lex.provisional.values())
 assert all(w in lex.ids for w in ['cow','goat','tractor','cactus','animal','vehicle','plant'])

def test_no_category_answer_leakage(env):
 obs,lex,facts,cats=env
 E.assert_holdouts(obs,facts,cats)
 assert len(cats)==9 and len(facts)==216
 assert {r['entity'] for r in cats}==set(E.HELD)

def test_word_boundary_is_known_assumption(env):
 obs,lex,_,_=env
 assert E.tokenize('The goat drinks water.') == ['the','goat','drinks','water']
 assert lex.encode_words(['goat','drinks'])!=lex.encode_words(['cow','drinks'])

def test_neural_checkpoint_is_saved_and_unchanged(env):
 obs,lex,_,_=env
 for seed in [1301,1302,1303]:
  ck=torch.load(HERE/f'seed_{seed}_neural.pt',weights_only=True)
  m=E.AttentionCloze(len(lex.words));m.load_state_dict(ck['weights']);m.eval()
  hash_before=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()
  assert hash_before==ck['fingerprint']
  E.score_one(m,lex,{'tokens':E.tokenize('the goat drinks water'),'mask':3})
  hash_after=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()
  assert hash_before==hash_after

def test_working_memory_read_only(env):
 obs,lex,facts,_=env
 ck=torch.load(HERE/'seed_1301_neural.pt',weights_only=True)
 m=E.AttentionCloze(len(lex.words));m.load_state_dict(ck['weights']);m.eval()
 before=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()
 mem=NeuralWorkingMemory(m,lex,obs);prediction,candidates=mem.predict(facts[0])
 assert prediction in lex.words and len(candidates)>0
 assert before==hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()

def test_statistical_baseline_does_not_use_hidden_holdout_class(env):
 obs,lex,facts,cats=env
 for ent,kind in E.HELD.items():
  assert E.category_overlap_baseline(obs,ent)==kind

def test_no_test_category_used_in_optimization(env):
 obs,lex,facts,cats=env
 assert all(ent not in s or (kind not in E.tokenize(s)) for s in obs for ent,kind in E.HELD.items())

def test_saved_results_match_evaluation_sizes(env):
 r=json.loads((HERE/'RESULTS.json').read_text())
 assert len(r['seeds'])==3
 for x in r['seeds']:
  assert x['summary']['fact']['total']==216
  assert x['summary']['category']['total']==9
  assert x['summary']['category']['provisional']==9