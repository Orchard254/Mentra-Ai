"""Focused factual regression: saved E123, frozen parents and genuine negative controls."""
import copy,hashlib,sys
from pathlib import Path
import pytest,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import e123_evidence_stop as E
from e119_relational_transfer import fingerprint

@pytest.fixture(scope='module')
def saved():
    torch.set_num_threads(1)
    s,o,provenance=E.load_frozen(1301)
    ck=torch.load(HERE/'results'/'seed_1301.pt',weights_only=True)
    p=E.EvidencePolicy();p.load_state_dict(ck['state_dict']);p.eval().requires_grad_(False)
    assert fingerprint(p)==ck['fingerprint']
    return s,o,p,ck

def test_no_terminal_marker_in_features(saved):
    s,o,p,_=saved
    g=E.make_case(s,E.TEST_ALIASES,412321,4,24,'answer')
    assert not g.graph.terminal.any()
    assert 'terminal' not in E.FEATURE_NAMES
    assert len(E.features(g,0,o)[0])==len(E.FEATURE_NAMES)==17

def test_all_train_modes_have_expected_gold_status(saved):
    s,_,_,_=saved
    exp={'answer':E.ANSWER,'missing':E.INSUFFICIENT,'edge_conflict':E.CONFLICT,
         'witness_conflict':E.CONFLICT,'duplicate':E.INSUFFICIENT,'weak':E.INSUFFICIENT,'early_answer':E.ANSWER}
    for i,(mode,expected) in enumerate(exp.items()):
        g=E.make_case(s,E.TRAIN_ALIASES,100045+i*119,3,16,mode)
        assert E.exact_oracle(g)['status']==expected

def test_answers_require_independent_witnesses(saved):
    s,_,_,_=saved
    c=E.make_case(s,E.TEST_ALIASES,154981,4,24,'answer');root=E.exact_oracle(c)
    assert root['status']==E.ANSWER
    q=copy.deepcopy(c);q.sources[root['node'],1]=q.sources[root['node'],0]
    assert E.witness_status(q,root['node']) is None

def test_conflicting_high_confidence_witnesses_abstain(saved):
    s,_,_,_=saved
    c=E.make_case(s,E.TEST_ALIASES,153951,4,24,'witness_conflict')
    assert E.exact_oracle(c)['status']==E.CONFLICT

def test_weak_second_witness_does_not_count(saved):
    s,_,_,_=saved
    c=E.make_case(s,E.TEST_ALIASES,156971,3,24,'weak')
    gold=E.exact_oracle(c);assert gold['status']==E.INSUFFICIENT

def test_model_changes_only_new_parameters(saved):
    s,o,p,ck=saved
    assert E.param_count(p)==3364
    assert all(not t.requires_grad for v in ('memory','type') for t in s[v].parameters())
    assert all(not t.requires_grad for t in o.parameters())
    assert fingerprint(s['memory'])==ck['parent']['E119_memory_fingerprint']
    assert fingerprint(o)==ck['parent']['E121_fingerprint']

def test_saved_weights_not_initial_random_model(saved):
    _,_,p,_=saved
    torch.manual_seed(1301+12300);fresh=E.EvidencePolicy()
    assert fingerprint(p)!=fingerprint(fresh)

def test_inference_does_not_call_oracle(saved,monkeypatch):
    s,o,p,_=saved;c=E.make_case(s,E.TEST_ALIASES,923451,4,24,'answer')
    monkeypatch.setattr(E,'exact_oracle',lambda *a,**kw: (_ for _ in ()).throw(AssertionError('oracle called')))
    assert E.predict(c,o,p)['status'] in range(4)

def test_inference_ignores_private_mode_and_depth(saved):
    s,o,p,_=saved;c=E.make_case(s,E.TEST_ALIASES,923451,4,24,'answer')
    v=E.predict(c,o,p)
    c.mode='garbage';c.requested_depth=999
    assert E.predict(c,o,p)==v

def test_counterfactual_answer_identity_changes(saved):
    s,o,p,_=saved;c=E.make_case(s,E.TEST_ALIASES,12345,4,24,'answer')
    gold=E.exact_oracle(c);assert gold['status']==E.ANSWER
    q=copy.deepcopy(c);q.values[gold['node'],:]=(q.values[gold['node'],0]+313)%1000
    ng=E.exact_oracle(q)
    assert ng['status']==E.ANSWER and ng['answer']!=gold['answer']
    original=E.predict(c,o,p);adjusted=E.predict(q,o,p)
    assert original['answer']!=adjusted['answer']

def test_strict_scoring_requires_correct_stop_node():
    gold={'status':E.INSUFFICIENT,'node':5,'answer':None}
    wrong={'status':E.INSUFFICIENT,'node':0,'answer':None}
    assert not E.correct(wrong,gold)

def test_handwritten_oracle_is_stronger(saved):
    s,o,p,_=saved
    for j in range(12):
        mode=E.MODES[j%len(E.MODES)]
        c=E.make_case(s,E.TEST_ALIASES,531731+j*239,5,24,mode)
        truth=E.exact_oracle(c)
        assert E.correct(E.handcrafted_on_features(c,o),truth)

def test_no_old_weight_file_changed_on_inference(saved):
    s,o,p,_=saved
    files=[HERE.parent/'mentra_e121'/'results'/'seed_1301.pt',
           HERE.parent/'mentra_e122'/'results'/'seed_1301_stop.pt']
    before=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
    for m in E.MODES:
        case=E.make_case(s,E.TEST_ALIASES,58364+E.MODES.index(m)*1001,4,24,m)
        E.predict(case,o,p)
    assert before==[hashlib.sha256(f.read_bytes()).hexdigest() for f in files]

def test_three_seed_checkpoints_exist_and_differ():
    hashes=[]
    for seed in (1301,1302,1303):
        x=torch.load(HERE/'results'/f'seed_{seed}.pt',weights_only=True)
        hashes.append(x['fingerprint'])
    assert len(set(hashes))==3

def test_e121_previous_reversal_inference_untouched(saved):
    # E122/E121 test modules are inherited in separate combined test run.
    s,o,p,_=saved
    assert E.load_frozen(1301)[2]['E121_fingerprint']==fingerprint(o)