"""Teacher-side literal replacement verification and TRAIN-only error explanations."""
from __future__ import annotations

import hashlib
from collections import Counter

from ..tokenization.bpe import digest
from .documents import validate_documents


def blank_position(frame: str) -> str:
    if frame.count('___') != 1:
        raise ValueError('exactly one literal missing-text marker is required')
    left, right = frame.split('___')
    if not left.strip(): return 'beginning'
    if not right.strip(' .!?'): return 'end'
    return 'middle'


def verified_answer(row: dict) -> str:
    """A dataset verifier, never called by model generation."""
    mode = row['mode']
    replacement = row['replacement']
    if not replacement.strip() or '___' in replacement:
        raise ValueError('invalid supplied replacement')
    if mode == 'copy': return replacement
    position = blank_position(row['frame'])
    if row['position'] != position: raise ValueError('blank-position annotation mismatch')
    if mode == 'marker': return '___'
    if mode == 'position': return position
    if mode == 'missing': return replacement
    if mode == 'complete': return row['frame'].replace('___', replacement)
    raise ValueError('unknown teacher task mode')


def validate_rows(rows: list[dict], split: str) -> list[dict]:
    if not rows or len({r['id'] for r in rows}) != len(rows): raise ValueError('empty/duplicate blank tasks')
    if len({r['prompt'] for r in rows}) != len(rows): raise ValueError('duplicate task prompts')
    for row in rows:
        if row['split'] != split or row['license'] != 'owner-authorized' or not row['provenance']:
            raise ValueError('blank task split/rights invalid')
        if row['answer'] != verified_answer(row): raise ValueError('authored blank answer failed reconstruction check')
        if row['replacement'] not in row['prompt'] and row['mode'] not in {'marker', 'position'}:
            raise ValueError('replacement must be supplied explicitly; do not invent a grammar oracle')
        if row['mode'] != 'copy' and row['frame'] not in row['prompt']:
            raise ValueError('frame missing from authored question')
        if row['level'] not in {'B0', 'B1', 'B2', 'D0', 'D1'}: raise ValueError('unreleased task level')
        if row['approved_for_neural_training'] is not (split == 'train' and row['level'] in {'B0','B1','B2'}):
            raise ValueError('neural teaching approval or split mismatch')
    return rows


def diagnose_error(row: dict, output: dict) -> str:
    text = output['continuation'].strip()
    if not text: return 'empty_response'
    if text == row['answer'] and output['terminated']: return 'correct'
    if any(s in text.casefold() for s in ('answer:', 'question:', 'worked answer')): return 'repeated_heading'
    if not output['terminated']: return 'unterminated_response'
    if row['mode'] == 'complete' and text == row['replacement']: return 'missing_text_instead_of_complete'
    if row['mode'] == 'missing' and text == row['frame'].replace('___', row['replacement']):
        return 'complete_instead_of_missing_text'
    if row['mode'] == 'complete' and Counter(text.split()) == Counter(row['answer'].split()):
        return 'wrong_observed_word_order'
    if row['mode'] == 'complete':
        left, right = row['frame'].split('___')
        if text.startswith(left) and (not right or text.endswith(right)): return 'different_replacement'
    return 'mismatched_text'


def teacher_explanation(row: dict, observation: dict) -> str:
    kind = diagnose_error(row, observation)
    prefix = {'empty_response': 'You ended without writing an answer.',
              'repeated_heading': 'You repeated a heading instead of the requested answer.',
              'missing_text_instead_of_complete': 'You wrote only the supplied text, but this question asks for the whole sentence.',
              'complete_instead_of_missing_text': 'You wrote the whole sentence, but this question asks only for the supplied missing text.',
              'wrong_observed_word_order': 'The observed word order differs from the requested replacement position.',
              'different_replacement': 'The supplied replacement text was not copied at the marked place.',
              'unterminated_response': 'The response did not end within the answer budget.',
              'mismatched_text': 'The response does not match the requested written result.',
              'correct': 'The response matches this exercise.'}[kind]
    if row['mode'] == 'copy':
        return prefix + ' Copy the supplied text only, then stop. Correct response: ' + row['answer']
    if row['mode'] == 'missing':
        return prefix + ' The marker ___ shows missing text. Write only the supplied replacement, then stop. Correct response: ' + row['answer']
    return prefix + ' The marker ___ is a place for the supplied text. Keep the surrounding text in order and replace only that marker. Correct response: ' + row['answer']


def teaching_documents(rows: list[dict], observations: dict | None = None) -> list[dict]:
    """Explanations are context only; no examiner data can enter this adapter."""
    validate_rows(rows, 'train')
    docs = []
    for r in rows:
        if not r['approved_for_neural_training']: continue
        prompt = r['prompt']
        if observations is not None:
            observed = observations[r['id']]
            if observed['prompt'] != r['prompt']: raise ValueError('TRAIN mistake prompt identity changed')
            if diagnose_error(r, observed) != 'correct':
                prompt = ('Teacher feedback: ' + teacher_explanation(r, observed) + '\nTry again.\n' + prompt)
        text = prompt + ' ' + r['answer']
        docs.append({'id': 'blank/' + r['id'], 'text': text, 'response_prompt': prompt,
                     'response_target': r['answer'], 'lesson_level': r['level'], 'task_sha256': digest(r),
                     'sha256': hashlib.sha256(text.encode()).hexdigest(), 'split': 'train', 'stage': 'sentences',
                     'language': 'en', 'license': 'owner-authorized', 'approved': True,
                     'consent': 'Owner explicitly requested original verified E-BLANK-001 teaching; project internal',
                     'provenance': r['provenance'], 'family': 'blank/' + r['family'],
                     'template_family': 'blank/' + r['template_family'], 'version': '1',
                     'storage_location': 'preregistered blank experiment only'})
    return validate_documents(docs)


def audit_separation(training: list[dict], probes: list[dict]) -> dict:
    train = [r for r in training if r['approved_for_neural_training']]
    for field in ('prompt', 'answer', 'family', 'template_family'):
        if {r[field] for r in train} & {r[field] for r in probes}:
            raise ValueError('TRAIN/heldout overlap in ' + field)
    if {r['frame'] for r in train if r['frame']} & {r['frame'] for r in probes if r['frame']}:
        raise ValueError('TRAIN/heldout sentence-frame overlap')
    if {r['replacement'].casefold() for r in train} & {r['replacement'].casefold() for r in probes}:
        raise ValueError('TRAIN/heldout replacement overlap')
    return {'train_rows': len(train), 'heldout_rows': len(probes), 'full_prompt_answer_family_frame_replacement_overlap': 0,
            'scope': 'task dataset separation; literal replacement operation and ___ necessarily shared'}


def validate_unrelated_controls(records: list[dict], identities: list[str] | tuple[str, ...]) -> None:
    """Lexical guard, not a semantic certificate: blank teaching cannot be unrelated control."""
    import re
    found = [r for r in records if r['id'] in identities]
    if len(found) != len(identities) or len(set(identities)) != len(identities):
        raise ValueError('missing/duplicate unrelated control sources')
    for r in found:
        if r['split'] != 'train' or r['stage'] != 'sentences' or re.search(r'___|\bblank\b', r['text'], re.IGNORECASE):
            raise ValueError('control is not unrelated: requires TRAIN sentences without missing-text markers or blank teaching')
