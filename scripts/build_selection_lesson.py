"""Build a selection-only continuation lesson for the accepted student."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mentra.data.documents import load_documents, validate_documents
from mentra.tokenization.bpe import ByteBPE

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'datasets/curricula/english/academy_native_v08_identity_dialogue/documents.jsonl'
TOKENIZER = ROOT / 'runs/fresh-academy-v2/tokenizer.json'
OUTPUT = ROOT / 'datasets/curricula/english/academy_native_v09_selection'
CONSENT = 'Original in-project authored lesson for Mentra under the owner instruction; no third-party text.'

CUES = (
    'Teacher: Of {decoy} and {target}, repeat only the second word.',
    'Teacher: Forget {decoy}. The word to say now is {target}.',
    'Teacher: I say {decoy}, then stress {target}. Reply with the stressed word only.',
    'Teacher: Repeat {target}; the nearby word {decoy} is not your answer.',
    'Teacher: Marked item: {target}. The other item is {decoy}. Echo only the marked one.',
    'Teacher: Earlier we used {decoy}. Now choose {target}, and say just that.',
)
WORDS = ('anchor', 'beacon', 'candle', 'dolphin', 'engine', 'forest', 'garden', 'harbour',
         'island', 'jungle', 'kettle', 'lantern', 'meadow', 'nectar', 'orchard', 'pilgrim',
         'quartz', 'ribbon', 'shelter', 'tunnel', 'umbrella', 'valley', 'willow', 'zephyr')
DEV_WORDS = ('badger', 'cobweb', 'dungeon', 'feather', 'glacier', 'hedgehog')


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def jsonl(rows: list[dict]) -> bytes:
    return ''.join(json.dumps(r, ensure_ascii=True, sort_keys=True, separators=(',', ':')) + '\n'
                   for r in rows).encode('utf-8')


def doc(identity: str, split: str, family: str, text: str) -> dict:
    return {
        'id': identity, 'text': text, 'license': 'owner-authorized', 'approved': True,
        'consent': CONSENT, 'provenance': 'mentra_original_authored', 'language': 'en',
        'stage': 'sentences', 'family': family, 'template_family': family + '-template',
        'version': '1.0.0', 'storage_location': str(OUTPUT.relative_to(ROOT) / 'documents.jsonl'),
        'split': split, 'concept_id': 'selection', 'prerequisites': [],
        'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
    }


def probe(identity: str, category: str, prompt: str, answer: str, decoy: str, family: str) -> dict:
    return {
        'id': identity, 'prompt': prompt, 'answer': answer, 'choices': [answer, decoy],
        'split': 'examination', 'probe_type': 'transfer', 'concept_id': 'selection',
        'category': category, 'family': family, 'template_family': family + '-template',
        'answer_prefix': '',
    }


def build() -> tuple[list[dict], list[dict]]:
    rows, train = [], []
    for index in range(48):
        target = WORDS[index % len(WORDS)]
        decoy = WORDS[(index + 7) % len(WORDS)]
        cue = CUES[index % len(CUES)].format(target=target, decoy=decoy)
        prior = f'Teacher: Begin exchange {index:03d}.\n'
        text = prior + cue + f'\nStudent: {target}'
        row = doc(f'selection-train-{index + 1:03d}', 'train',
                  f'selection-train-family-{index % len(CUES) + 1}', text)
        rows.append(row)
        train.append(row)
    for index, target in enumerate(DEV_WORDS):
        decoy = DEV_WORDS[(index + 1) % len(DEV_WORDS)]
        cue = CUES[(index + 2) % len(CUES)].format(target=target, decoy=decoy)
        text = f'Teacher: Begin exchange {index + 100:03d}.\n' + cue + f'\nStudent: {target}'
        rows.append(doc(f'selection-dev-{index + 1:03d}', 'development',
                        f'selection-dev-family-{index + 1}', text))

    transfer = []
    cues = (
        'Teacher: Between {decoy} and {target}, say the one I have marked with stress.',
        'Teacher: Do not say {decoy}; I want {target} and nothing else.',
        'Teacher: The answer is {target}, not {decoy}. Write it now.',
    )
    n = 0
    for category, words in (('unseen_cue', ('blossom', 'cavern', 'dusk')),
                            ('target_not_last', ('echo', 'fjord', 'grotto')),
                            ('dialogue_history', ('hollow', 'ivy', 'juniper'))):
        for i, target in enumerate(words):
            decoy = words[(i + 1) % len(words)]
            cue = cues[n % len(cues)].format(target=target, decoy=decoy)
            prior = f'Teacher: Repeat only {decoy}.\nStudent: {decoy}\nTeacher: Correct.\n' \
                if category == 'dialogue_history' else ''
            n += 1
            transfer.append(probe(f'transfer-selection-{n:02d}', category,
                                  prior + cue + '\nStudent: ', target, decoy,
                                  f'sealed-selection-{category}-{i + 1}'))
    return rows, transfer


def write(path: Path, raw: bytes) -> None:
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f'refusing to overwrite immutable artifact: {path}')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def main() -> None:
    if OUTPUT.exists():
        raise ValueError(f'refusing to overwrite existing corpus: {OUTPUT}')
    lesson, transfer = build()
    combined = [*load_documents(BASE), *lesson]
    validate_documents(combined)
    tokenizer = ByteBPE.load(TOKENIZER)
    for row in lesson:
        if tokenizer.decode(tokenizer.encode(row['text'])) != row['text']:
            raise ValueError('frozen-tokenizer round-trip failed: ' + row['id'])
    documents_raw, transfer_raw = jsonl(combined), jsonl(transfer)
    prereg = {
        'schema': 'mentra-v2-selection-v1',
        'status': 'pre-registered development lesson; no mastery claim',
        'objective': 'emit only the target selected by the latest teacher instruction and terminate',
        'scope': 'text-only turn behavior; one bounded prerequisite, not curriculum mastery',
        'concept': 'selection',
        'training_method': 'answer-masked native loss with declared prior-lesson replay',
        'corpus_sha256': sha(documents_raw),
        'train_ids': [r['id'] for r in lesson if r['split'] == 'train'],
        'development_ids': [r['id'] for r in lesson if r['split'] == 'development'],
        'frozen_tokenizer_sha256': tokenizer.sha256,
        'transfer_sha256': sha(transfer_raw), 'transfer_items': len(transfer),
        'acceptance': {'minimum_exact_and_terminated_accuracy_per_category': 0.75,
                       'minimum_items_per_category': 3},
        'limitations': ['written text only', 'narrow behavior, no general language claim'],
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for name, raw in (('documents.jsonl', documents_raw),
                      ('transfer-examination.jsonl', transfer_raw),
                      ('PREREGISTRATION.json', (json.dumps(prereg, indent=2) + '\n').encode()),
                      ('README.md', b'# Selection lesson\n\nPre-registered answer-masked lesson with a separate hash-pinned catalog. No result or mastery claim.\n')):
        write(OUTPUT / name, raw)
    print(json.dumps({'output': str(OUTPUT.relative_to(ROOT)), 'corpus_sha256': sha(documents_raw),
                      'train': len(prereg['train_ids']), 'development': len(prereg['development_ids']),
                      'transfer': len(transfer), 'tokenizer_sha256': tokenizer.sha256}, indent=2))


if __name__ == '__main__':
    main()
