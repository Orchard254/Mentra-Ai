from __future__ import annotations
import json,torch,pytest
from pathlib import Path
from lesson_data import LESSONS,items
from e111_missing_word import (HERE,WORDS,TRAIN,DEV,TEST,load_e110_parent,make_features,train_head,
  evaluate,fingerprint,check_data,tokenize_sentence,tfidf_baseline,sha_file)
from e111_context_controls import (fit_lexical_vectorizer,train_one,frozen_context)
from e111_predict import predict_one

def test_fixed_word_disjoint_sentences_and_splits():
    assert check_data()
    assert len(WORDS)==12 and (len(TRAIN),len(DEV),len(TEST))==(96,24,48)
    assert len({s for s,w in TRAIN+DEV+TEST})==168
    assert all(y in WORDS for _,y in TRAIN+DEV+TEST)
    assert all(y not in tokenize_sentence(s) for s,y in TRAIN+DEV+TEST)

def test_error_driven_word_selection_provenance():
    d=json.loads((HERE/'error_selection.json').read_text())
    assert len(d['sources'])==12
    assert sorted([x['word'] for x in d['chosen_words']])==list(WORDS)
    assert min(x['previous_errors'] for x in d['chosen_words'])>=6
    assert len({(x['experiment'],x['trial']) for x in d['sources']})==12

def test_reject_invalid_mask_structure():
    for s in ('There is no blank','The [MASK] was [MASK].'):
        with pytest.raises(ValueError):tokenize_sentence(s)

def test_frozen_parent_has_real_saved_weights_and_all_old_outputs_immutable():
    models,hashes,files,known=load_e110_parent(1301)
    assert len(models)==5 and len(hashes)==5
    assert sum(p.numel() for m in models for p in m.parameters())==76705
    assert all(not p.requires_grad for m in models for p in m.parameters())
    assert all(fingerprint(m)==hashes[k] for k,m in zip(['source','recognizer','pos','reverse','router'],models))

def test_gradient_updates_only_new_sentence_head():
    torch.set_num_threads(1)
    models,hashes,files,known=load_e110_parent(1301)
    features={k:make_features(models[0],[s for s,_ in xs]) for k,xs in [('train',TRAIN),('dev',DEV),('test',TEST)]}
    h,stats=train_head(features,seed=1301,steps=50,dev_every=25)
    assert stats['updates']==50 and stats['trainable_parameters']==41868
    assert all(fingerprint(m)==hashes[k] for k,m in zip(['source','recognizer','pos','reverse','router'],models))
    assert all(not p.requires_grad for p in h.parameters())

def test_old_source_fingerprint_unchanged_by_lexical_context_training():
    models,hashes,files,_=load_e110_parent(1301)
    v,lex=fit_lexical_vectorizer()
    assert 'woolen' not in v.vocabulary_  # heldout-only word
    features={name:(x,frozen_context(models[0],rows)) for name,(rows,x) in zip(['train','dev','test'],[(TRAIN,lex['train']),(DEV,lex['dev']),(TEST,lex['test'])])}
    h,stats=train_one(1301,models[0],features,True,steps=50)
    assert stats['steps']==50
    assert all(fingerprint(m)==hashes[k] for k,m in zip(['source','recognizer','pos','reverse','router'],models))

def test_actual_saved_checkpoints_verify_and_reproduce_prediction():
    for seed in (1301,1302,1303):
        models,hashes,files,_=load_e110_parent(seed)
        p=HERE/'results'/f'seed_{seed}'/'frozen_missing_word_head.pt'
        ck=torch.load(p,weights_only=True,map_location='cpu')
        assert ck['parent_state_hashes']==hashes
        assert ck['candidate_words']==list(WORDS)
        assert predict_one('The camera can [MASK] a clear image.',seed,'rnn') in WORDS
        assert predict_one('The camera can [MASK] a clear image.',seed,'lexical_plus_frozen_e106') in WORDS

def test_benchmark_not_mislabeled_as_open_vocabulary():
    score=tfidf_baseline()
    assert score['total']==48 and score['correct']==29
    with pytest.raises(ValueError):predict_one('The camera is recording.',1301)

def test_report_matches_actual_saved_inference_on_all_heldout_sentences():
    for seed in (1301,1302,1303):
        report=json.loads((HERE/'results'/f'seed_{seed}'/'report.json').read_text())
        assert report['freeze_verified'] and report['old_predictions_unchanged']
        assert sum(not v['correct'] for v in report['examinations']['test']['predictions'])==48-report['examinations']['test']['correct']
        # Re-evaluate the actual trained frozen head, not just report JSON.
        models,hashes,files,_=load_e110_parent(seed)
        ck=torch.load(HERE/'results'/f'seed_{seed}'/'frozen_missing_word_head.pt',map_location='cpu',weights_only=True)
        from e111_missing_word import MissingWordHead
        h=MissingWordHead();h.load_state_dict(ck['model_state_dict'],strict=True)
        assert fingerprint(h)==ck['head_state_hash']
        exam=evaluate(h,make_features(models[0],[s for s,_ in TEST]),TEST)
        assert exam['correct']==report['examinations']['test']['correct']