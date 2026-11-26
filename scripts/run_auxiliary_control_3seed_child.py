from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state, weights_digest
import auxiliary_binding_trainer as trainer
import novel_label_lesson as n


def child(out: str, seed: int) -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(parent_state)
    records = n.build_binding_rows(
        n.FreshVocab(n.EXAM_SEED), n.COMPLETE_TRAIN_FORMS, 'train', 4, 27182)
    model, index = trainer.train_auxiliary(
        records, tokenizer, parent_state, Path(out), seed=seed, steps=900, lam=0.5, random_labels=True)
    print(f'seed={seed} saved={out} windows={len(index)}')
    print(f'weights_sha256={weights_digest(model)}')


if __name__ == '__main__':
    child(sys.argv[1], int(sys.argv[2]))
