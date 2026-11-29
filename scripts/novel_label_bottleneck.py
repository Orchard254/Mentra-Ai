"""Held read-only diagnostic: novel-label comprehension vs emission.

Preregistered in research/NOVEL_LABEL_BOTTLENECK_PLAN.md. No training, no edit,
no promotion, no ledger write. Execution requires explicit owner authorization.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/novel-label-bottleneck'
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from category_relation_lesson import (DEV_NONCE, EXAM_SEED, TRAIN_FORMS, build_category_rows,
                                      detailed_exam, make_doc)
from three_hop_lesson import TRAIN_THIRD
import novel_label_lesson as nl

EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
SEED = 27182
NOVEL_SEED = 99001  # fixed held vocabulary seed from auxiliary_binding_trainer
COUNT = 120
TRAINED_BAR = 0.90


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def novel_vocab():
    return nl.FreshVocab(NOVEL_SEED)


def emission_rows(vocab, count: int) -> list[dict]:
    """Novel-label emission: the answer is the superfamily string itself."""
    rows = []
    for index in range(count):
        b, c, superfamily = vocab.triple('held')
        subject = DEV_NONCE[index % len(DEV_NONCE)]
        passage = (f'{subject} is a young {b}. The {b} is a {c}. '
                   f'The {c} is in the {superfamily} group.')
        text = f'{passage} What group is {subject} in?\n{superfamily}.'
        rows.append(make_doc(f'novel-emit-{index:04d}', text, 'development',
                             f'novel-emission:v1'))
    return rows


def shuffled(rows: list[dict]) -> list[dict]:
    """Swap the expected yes/no answer on every row; a pure response-bias control."""
    result = []
    for row in rows:
        lines = row['text'].splitlines()
        answer = 'no.' if lines[-1].strip() == 'yes.' else 'yes.'
        text = '\n'.join(lines[:-1]) + '\n' + answer
        result.append({**row, 'text': text, 'sha256': hashlib.sha256(text.encode()).hexdigest()})
    return result


def write_artifact(payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = OUT / f'{stamp}-{uuid.uuid4().hex[:12]}'
    out.mkdir(parents=True, exist_ok=False)
    temporary = out / 'result.json.tmp'
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    target = out / 'result.json'
    os.replace(temporary, target)
    return target


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    path = Path(ledger['checkpoint'])
    if not path.is_absolute():
        path = ROOT / path
    if ledger['weights_sha256'] != EXPECTED_WEIGHTS or file_sha256(path) != ledger['checkpoint_sha256']:
        raise AssertionError('accepted checkpoint mismatch')
    state = load(path, expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()

    vocab = novel_vocab()
    trained_rows = build_category_rows(DEV_NONCE, TRAIN_FORMS, 'development', EXAM_SEED, COUNT)
    novel_forced_rows = nl.build_fresh_rows(vocab, TRAIN_THIRD, 'held', COUNT // 2)
    novel_emission = emission_rows(vocab, COUNT // 2)
    conditions = {
        'trained_forced': detailed_exam(model, tok, trained_rows),
        'novel_forced': detailed_exam(model, tok, novel_forced_rows),
        'novel_shuffle': detailed_exam(model, tok, shuffled(novel_forced_rows)),
        'novel_emission': detailed_exam(model, tok, novel_emission),
    }
    for name, exam in conditions.items():
        print(f'{name} exact={exam["exact_accuracy"]} yes={exam["yes_recall"]} '
              f'no={exam["no_recall"]}', flush=True)
    trained_ok = conditions['trained_forced']['exact_accuracy'] >= TRAINED_BAR
    result = {
        'schema': 'novel-label-bottleneck-v1', 'accepted_weights': ledger['weights_sha256'],
        'checkpoint_file_sha256': file_sha256(path), 'tokenizer_sha256': tok.sha256,
        'trained_bar': TRAINED_BAR, 'counts': {name: len(rows) for name, rows in {
            'trained_forced': trained_rows, 'novel_forced': novel_forced_rows,
            'novel_emission': novel_emission}.items()},
        'conditions': conditions, 'exam_valid': trained_ok,
        'dependency_sha256': {name: file_sha256(ROOT / 'scripts' / (name + '.py')) for name in
                              ('novel_label_bottleneck', 'novel_label_lesson',
                               'category_relation_lesson', 'three_hop_lesson')},
    }
    target = write_artifact(result)
    print(f'result={target}', flush=True)
    print(f'exam_valid={trained_ok}', flush=True)
    print('training=NOT_AUTHORIZED_diagnostic_only', flush=True)


if __name__ == '__main__':
    main()
