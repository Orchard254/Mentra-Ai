from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mentra.artifacts.language import load, restore_model
from mentra.curriculum.planner import accepted, register_root
from mentra.data.academy import AcademyCorpus
from mentra.data.blanks import audit_separation, diagnose_error, teaching_documents, validate_rows
from mentra.data.documents import sample_tokens
from mentra.data.supervision import supervised_windows
from mentra.evaluation.blanks import evaluate, mastery_reasons
from mentra.tokenization.bpe import digest
from mentra.training.blanks import diagnose_train, run_blank
from mentra.training.language import LanguageOptions, train

ROOT = Path(__file__).resolve().parents[2]


def row(identity='r', level='B1', mode='complete', frame='The ___ sits.', replacement='cat', split='train'):
    pos = 'beginning' if frame.startswith('___') else 'end' if frame.endswith('___.') else 'middle'
    answer = replacement if mode in {'copy', 'missing'} else frame.replace('___', replacement)
    return {'id': identity, 'split': split, 'level': level, 'mode': mode, 'frame': frame,
            'replacement': replacement, 'answer': answer, 'position': pos if mode != 'copy' else 'none',
            'replacement_words': len(replacement.split()), 'family': identity, 'template_family': identity,
            'instruction_family': identity, 'prompt': f'{identity}: {frame} Insert {replacement}. {mode}.\nA:',
            'license': 'owner-authorized', 'provenance': 'original disposable unit fixture',
            'approved_for_neural_training': split == 'train'}


def test_teacher_verifies_position_answer_modes_and_never_trains_exam():
    a = row(); validate_rows([a], 'train')
    with pytest.raises(ValueError, match='reconstruction'): validate_rows([{**a, 'answer': 'The dog sits.'}], 'train')
    with pytest.raises(ValueError, match='position'): validate_rows([{**a, 'position': 'end'}], 'train')
    with pytest.raises(ValueError, match='split'): teaching_documents([{**a, 'split': 'examination'}])
    good = {'continuation': a['answer'], 'terminated': True}
    assert diagnose_error(a, good) == 'correct'
    assert diagnose_error(a, {**good, 'continuation': ''}) == 'empty_response'
    assert diagnose_error(a, {**good, 'continuation': 'cat'}) == 'missing_text_instead_of_complete'
    assert diagnose_error(a, {**good, 'continuation': 'The sits. cat'}) == 'wrong_observed_word_order'
    assert diagnose_error(a, {**good, 'continuation': 'The dog sits.'}) == 'different_replacement'
    with pytest.raises(ValueError, match='overlap'): audit_separation([a], [{**a, 'split': 'examination'}])


def test_sparse_answer_mask_shift_quota_and_real_gradients(trained_language):
    _, tok, report = trained_language
    docs = teaching_documents([row(frame='___ sits.', replacement='cat', mode='missing')])
    data = supervised_windows(docs, tok, 128)
    x, y = sample_tokens(data, 3, torch.Generator().manual_seed(42))
    assert int((y != 0).sum()) == 3 and torch.nonzero(y[0]).min() > 0
    model = restore_model(load(report['checkpoint']))
    logits, loss = model(x, y)
    positions = y != 0
    assert torch.allclose(loss, F.cross_entropy(logits[positions], y[positions]))
    loss.backward()
    assert model.embedding.weight.grad.abs().sum() > 0
    expected = [*tok.encode(' cat'), 2]
    assert data.targets[data.targets != 0].tolist() == expected
    with pytest.raises(ValueError, match='exceeds'): supervised_windows(docs, tok, 8)


def test_masked_curriculum_exact_recovery_and_rehearsal(trained_language, tmp_path):
    prior, tok, run = trained_language; parent = load(run['checkpoint'])
    rows = [row('first', level='B0', mode='copy'), row('second', level='B1')]
    docs = teaching_documents(rows)
    old_ids = tuple(r[0] for r in parent['sources']['receipts'] if r[2] == 'train')
    origin = {**parent, 'replay_ids': old_ids, 'parent': {'sha256': '0'*64, 'path': run['checkpoint']}}
    options = LanguageOptions(profile='smoke', sequence_length=128, total_steps=4, eval_every=2,
                              stages=('sentences',), training_ids=tuple(d['id'] for d in docs), objective='answer-only',
                              curriculum=(('B0',2),('B1',4)), labels_per_step=8)
    whole = train(prior + docs, tok, tmp_path/'whole', options, _continuation=origin)
    part = train(prior + docs, tok, tmp_path/'part', options, _continuation=origin, stop_after=2)
    resumed = train(prior + docs, tok, tmp_path/'part', options, resume_from=part['checkpoint'])
    assert whole['weights_sha256'] == resumed['weights_sha256'] != parent['weights_sha256']
    state = load(resumed['checkpoint'])
    assert state['initial_weights_sha256'] == parent['weights_sha256']
    assert state['new_presented'] + state['replay_presented'] == 32 and state['replay_presented'] == 4
    assert whole['context_tokens_presented'] == resumed['context_tokens_presented']
    with pytest.raises(ValueError, match='existing student'):
        train(prior + docs, tok, tmp_path/'reset', options)
    with pytest.raises(ValueError, match='curriculum'): replace(options, curriculum=(('B1',2),))


def test_three_native_arms_stop_at_train_gate_and_reject(trained_language, tmp_path, monkeypatch):
    # Short fixture-only feedback avoids imposing the target tokenizer/context on a smoke fixture.
    import mentra.data.blanks as teacher
    monkeypatch.setattr(teacher, 'teacher_explanation', lambda r, o: 'Write ' + r['answer'] + '.')
    corpus = AcademyCorpus.load(ROOT/'data/curricula/english/academy_native_v05/documents.jsonl')
    controls = [r['id'] for r in corpus.records if r['stage']=='sentences' and r['split']=='train'
                and '___' not in r['text'] and 'blank' not in r['text'].casefold()][:2]
    prior, tok, run = trained_language; ledger = tmp_path/'ledger'; parent = register_root(run['checkpoint'], ledger)
    rows = [row('b0', level='B0', mode='copy'),row('b1',level='B1'),row('b2',level='B2',mode='missing')]
    observations = diagnose_train(rows, tok, ledger, tmp_path/'observations.json', max_new_tokens=2)
    probes = []
    for pos, frame in [('beginning','___ moves.'),('middle','We saw ___ today.'),('end','We saw ___.')]:
        for mode in ['complete','missing']:
            for repl in ['Zivora','two glints']:
                probes.append(row(f'ex-{len(probes)}', level='B2', mode=mode, frame=frame, replacement=repl, split='examination'))
    docs = {'demonstrations':teaching_documents(rows),'mistake-explanations':teaching_documents(rows,
            {r['id']:r['output'] for r in observations['results']['items']})}
    plan={'schema':'mentra-blank-plan-v1','levels':['B0','B1','B2'],'replay_percent':15,'attempts':1,
          'arms':['demonstrations','mistake-explanations','unrelated-control'],'teaching_sha256':digest(rows),
          'examination_sha256':digest(probes),'observations_sha256':digest(observations),
          'parent_sha256':parent['checkpoint_sha256'],'weights_sha256':parent['weights_sha256'],
          'tokenizer_sha256':tok.sha256,'arm_documents_sha256':{k:digest(v) for k,v in docs.items()},
          'steps_per_level':1,'length':128,'labels_per_step':8,'eval_every':1,'max_runtime_seconds_per_stage':60,
          'max_new_tokens':2,'old_behavior_prefix_lengths':[2], 'train_readiness_min':1.,
          'mastery_min':.8,'format_min':.8,'gain_min':.25,'control_margin_min':.15,'old_behavior_max_drop':.1,
          'control_ids':controls}
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    result=run_blank(rows=rows, diagnostic=probes, corpus=AcademyCorpus.load(ROOT/'data/curricula/english/academy_native_v05/documents.jsonl'),
                     prior=prior, tokenizer=tok, plan_path=path, observations_path=tmp_path/'observations.json', ledger=ledger,
                     output=tmp_path/'experiment')
    assert len(result['stages'])==1 and not result['stages'][0]['advance'] and result['rollback']
    assert accepted(ledger)['digest']==parent['digest']
    states=[load(r['training']['checkpoint']) for r in result['arms'].values()]
    assert {s['initial_weights_sha256'] for s in states}=={parent['weights_sha256']}
    assert all(s['weights_sha256']!=parent['weights_sha256'] for s in states)
    assert {s['new_presented']+s['replay_presented'] for s in states}=={8}
    # Inflating reported aggregates cannot turn raw wrong responses into a pass.
    assessment=result['arms']['mistake-explanations']['tasks']
    for group in assessment['groups'].values():group['exact_accuracy']=1.;group['format_accuracy']=1.
    assert mastery_reasons(plan,result['baseline']['tasks'],assessment,result['arms']['unrelated-control']['tasks'])
    model=restore_model(states[0]); measured=evaluate(model,tok,[probes[0]],2)
    assert measured['items'][0]['output']['source']=='unedited native V2 model output'


def test_blank_related_control_is_rejected_before_any_training():
    from mentra.data.blanks import validate_unrelated_controls
    clean = {'id':'clean','split':'train','stage':'sentences','text':'The wind moves the leaves.'}
    validate_unrelated_controls([clean], ['clean'])
    for text in ['Complete with a verb: The farmer ___ maize.', 'A lesson about a blank.']:
        with pytest.raises(ValueError, match='not unrelated'):
            validate_unrelated_controls([{**clean,'text':text}], ['clean'])
    with pytest.raises(ValueError, match='missing/duplicate'):
        validate_unrelated_controls([clean], ['clean','clean'])
