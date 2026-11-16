"""Build the identity and turn-taking lesson for the accepted student."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mentra.data.documents import load_documents, validate_documents
from mentra.tokenization.bpe import ByteBPE

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'datasets/curricula/english/academy_native_v07_interaction_candidate/documents.jsonl'
TOKENIZER = ROOT / 'runs/fresh-academy-v2/tokenizer.json'
OUTPUT = ROOT / 'datasets/curricula/english/academy_native_v08_identity_dialogue'
NAME = 'Mentra'
CONSENT = 'Original in-project authored lesson for Mentra under the owner instruction; no third-party text.'

IDENTITY_CUES = (
    'Teacher: What is your name?',
    'Teacher: Tell me the name you answer to.',
    'Teacher: I am your teacher. What are you called?',
    'Teacher: Say the name that belongs to you.',
    'Teacher: When I ask who you are, what name do you give?',
    'Teacher: Your teacher is Amina. You are a different learner. What is your name?',
)
EMPHASIS_CUES = (
    'Teacher: Of {decoy} and {target}, repeat only the second word.',
    'Teacher: Forget {decoy}. The word to say now is {target}.',
    'Teacher: I say {decoy}, then stress {target}. Reply with the stressed word only.',
    'Teacher: Repeat {target}; the nearby word {decoy} is not your answer.',
    'Teacher: Marked item: {target}. The other item is {decoy}. Echo only the marked one.',
    'Teacher: Earlier we used {decoy}. Now choose {target}, and say just that.',
)
TRAIN_TARGETS = ('kite', 'lime', 'moth', 'nest', 'oval', 'pear', 'quill', 'reed',
                 'sail', 'tide', 'vine', 'wasp', 'yard', 'zinc', 'bolt', 'dawn')
DEV_TARGETS = ('heron', 'juniper', 'koala', 'lagoon')


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def doc(identity: str, split: str, family: str, text: str, concept: str) -> dict:
    return {
        'id': identity, 'text': text, 'license': 'owner-authorized', 'approved': True,
        'consent': CONSENT, 'provenance': 'mentra_original_authored', 'language': 'en',
        'stage': 'sentences', 'family': family, 'template_family': family + '-template',
        'version': '1.0.0', 'storage_location': str(OUTPUT.relative_to(ROOT) / 'documents.jsonl'),
        'split': split, 'concept_id': concept, 'prerequisites': [],
        'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
    }


def history(seed: int) -> list[str]:
    head = [f'Teacher: Begin practice exchange {seed:03d}.']
    if seed % 3 == 0:
        return head
    if seed % 3 == 1:
        return [*head, 'Teacher: Repeat only sun.', 'Student: sun',
                'Teacher: Correct; you repeated only that word.']
    return [*head, 'Teacher: Repeat only fig.', 'Student: fig',
            'Teacher: Correct; that matched the request.']


def dialogue(prior: list[str], cue: str, answer: str) -> str:
    return '\n'.join([*prior, cue, f'Student: {answer}'])


def probe(identity: str, kind: str, concept: str, category: str,
          prompt: str, answer: str, decoy: str, family: str) -> dict:
    return {
        'id': identity, 'prompt': prompt, 'answer': answer, 'choices': [answer, decoy],
        'split': 'examination', 'probe_type': kind, 'concept_id': concept,
        'category': category, 'family': family, 'template_family': family + '-template',
        'answer_prefix': '',
    }


def build_sources() -> tuple[list[dict], list[dict], list[dict]]:
    rows, seed = [], 0
    for index, cue in enumerate(IDENTITY_CUES):
        for variant in range(4):
            seed += 1
            rows.append(doc(f'identity-train-{index * 4 + variant + 1:03d}', 'train',
                            f'identity-train-family-{index + 1}',
                            dialogue(history(seed), cue, NAME), 'mentra_identity'))
    for index, target in enumerate(TRAIN_TARGETS):
        seed += 1
        decoy = TRAIN_TARGETS[(index + 5) % len(TRAIN_TARGETS)]
        cue = EMPHASIS_CUES[index % len(EMPHASIS_CUES)].format(decoy=decoy, target=target)
        rows.append(doc(f'emphasis-train-{index + 1:03d}', 'train',
                        f'emphasis-train-family-{index % len(EMPHASIS_CUES) + 1}',
                        dialogue(history(seed), cue, target), 'teacher_emphasis_interaction'))
    for index in range(8):
        seed += 1
        rows.append(doc(f'identity-dev-{index + 1:03d}', 'development',
                        f'identity-dev-family-{index + 1}',
                        dialogue(history(seed), IDENTITY_CUES[(index + 2) % len(IDENTITY_CUES)], NAME),
                        'mentra_identity'))
    for index, target in enumerate(DEV_TARGETS):
        seed += 1
        decoy = DEV_TARGETS[(index + 1) % len(DEV_TARGETS)]
        cue = EMPHASIS_CUES[(index + 2) % len(EMPHASIS_CUES)].format(decoy=decoy, target=target)
        rows.append(doc(f'emphasis-dev-{index + 1:03d}', 'development',
                        f'emphasis-dev-family-{index + 1}',
                        dialogue(history(seed), cue, target), 'teacher_emphasis_interaction'))

    transfer = []
    for index, prompt in enumerate((
        'Teacher: Please state your own name.', 'Teacher: What name should I use for you?',
        'Teacher: I need to know who you are. Say it.',
        'Teacher: A new learner would answer differently. What is yours?',
        'Teacher: Before we read, tell me the name you go by.',
        'Teacher: For the record, your name is what?',
    )):
        transfer.append(probe(f'transfer-identity-{index + 1:02d}', 'transfer', 'mentra_identity',
                              'identity', prompt + '\nStudent: ', NAME, 'Kip', f'sealed-identity-{index + 1}'))
    cues = (
        'Teacher: Between {decoy} and {target}, say the one I have marked with stress.',
        'Teacher: Do not say {decoy}; I want {target} and nothing else.',
        'Teacher: The answer is {target}, not {decoy}. Write it now.',
    )
    number = 0
    for category, targets in (('unseen_cue', ('birch', 'cove', 'drift')),
                              ('target_not_last', ('ember', 'grove', 'hollow')),
                              ('dialogue_history', ('island', 'juniper', 'kelp'))):
        for index, target in enumerate(targets):
            decoy = targets[(index + 1) % len(targets)]
            cue = cues[number % len(cues)].format(decoy=decoy, target=target)
            prior = f'Teacher: Repeat only {decoy}.\nStudent: {decoy}\nTeacher: Correct.\n' \
                if category == 'dialogue_history' else ''
            number += 1
            transfer.append(probe(f'transfer-emphasis-{number:02d}', 'transfer',
                                  'teacher_emphasis_interaction', category, prior + cue + '\nStudent: ',
                                  target, decoy, f'sealed-emphasis-{category}-{index + 1}'))

    retention = []
    for index, target in enumerate(('A', 'D', 'm', 'R', 'BC', 'FG', 'xy', 'NP')):
        retention.append(probe(f'retention-copy-{index + 1:02d}', 'retention', 'letters',
                               'single_letter' if index < 4 else 'short_sequence',
                               f'Copy this exactly and stop: {target}\nStudent: ', target,
                               'Z' if target != 'Z' else 'Q', f'sealed-copy-{index + 1}'))
    return rows, transfer, retention


def write_immutable(path: Path, raw: bytes) -> None:
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f'refusing to overwrite immutable artifact: {path}')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def jsonl(rows: list[dict]) -> bytes:
    return ''.join(json.dumps(r, ensure_ascii=True, sort_keys=True, separators=(',', ':')) + '\n'
                   for r in rows).encode('utf-8')


def main() -> None:
    if OUTPUT.exists():
        raise ValueError(f'refusing to overwrite existing corpus: {OUTPUT}')
    combined = [*load_documents(BASE), *build_sources()[0]]
    validate_documents(combined)
    tokenizer = ByteBPE.load(TOKENIZER)
    lesson = build_sources()
    for row in lesson[0]:
        if tokenizer.decode(tokenizer.encode(row['text'])) != row['text']:
            raise ValueError('frozen-tokenizer round-trip failed: ' + row['id'])
    for row in lesson[1] + lesson[2]:
        if row['answer'] == row['choices'][1]:
            raise ValueError('probe distractor matches the answer')
    documents_raw, transfer_raw, retention_raw = map(jsonl, (combined, lesson[1], lesson[2]))
    prereg = {
        'schema': 'mentra-v2-identity-dialogue-v1',
        'status': 'pre-registered development lesson; not trained or certified',
        'objective': 'answer naming questions with Mentra and select the emphasized target from the latest teacher turn, emitting only that reply and an end-of-turn marker',
        'scope': 'text-only turn behavior; prerequisite preparation, not curriculum mastery',
        'student_identity': NAME,
        'concepts': ['mentra_identity', 'teacher_emphasis_interaction'],
        'training_method': 'answer-masked native loss with declared prior-lesson replay',
        'corpus_sha256': sha(documents_raw),
        'train_ids': [r['id'] for r in lesson[0] if r['split'] == 'train'],
        'development_ids': [r['id'] for r in lesson[0] if r['split'] == 'development'],
        'frozen_tokenizer_sha256': tokenizer.sha256,
        'transfer_sha256': sha(transfer_raw), 'transfer_items': len(lesson[1]),
        'retention_sha256': sha(retention_raw), 'retention_items': len(lesson[2]),
        'acceptance': {
            'minimum_exact_and_terminated_accuracy_per_category': 0.75,
            'minimum_items_per_category': 3,
            'retention': 'parent-relative; unavailable parent evidence is not an implicit pass',
        },
        'limitations': [
            'written text only; no speech, hearing or social understanding',
            'a narrow behavioral pass is not curriculum readiness or general language ability',
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for name, raw in (('documents.jsonl', documents_raw),
                      ('transfer-examination.jsonl', transfer_raw),
                      ('retention-examination.jsonl', retention_raw),
                      ('PREREGISTRATION.json', (json.dumps(prereg, indent=2) + '\n').encode()),
                      ('README.md', b'# Identity and dialogue lesson\n\nPre-registered answer-masked lesson with separate hash-pinned catalogs. No result or mastery claim.\n')):
        write_immutable(OUTPUT / name, raw)
    print(json.dumps({
        'output': str(OUTPUT.relative_to(ROOT)), 'corpus_sha256': sha(documents_raw),
        'train': len(prereg['train_ids']), 'development': len(prereg['development_ids']),
        'transfer': len(lesson[1]), 'retention': len(lesson[2]), 'tokenizer_sha256': tokenizer.sha256,
    }, indent=2))


if __name__ == '__main__':
    main()
