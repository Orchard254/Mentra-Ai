"""Read-only baseline for the productive word-formation dataset.

Preregistered in research/PRODUCTIVE_WORD_FORMATION_PLAN.md. No training, no edit,
no checkpoint change and no promotion.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from category_relation_lesson import detailed_exam
from src.mentra.data.documents import load_documents

EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
DATA_DIR = ROOT / 'datasets/curricula/word_formation'


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_artifact(payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/word-formation-baseline' / f'{stamp}-{uuid.uuid4().hex[:12]}'
    out.mkdir(parents=True, exist_ok=False)
    temporary = out / 'result.json.tmp'
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    target = out / 'result.json'
    os.replace(temporary, target)
    return target


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    if ledger['weights_sha256'] != EXPECTED_WEIGHTS:
        raise AssertionError('ledger weights mismatch')
    path = Path(ledger['checkpoint'])
    if not path.is_absolute():
        path = ROOT / path
    if file_sha256(path) != ledger['checkpoint_sha256']:
        raise AssertionError('checkpoint file SHA mismatch')
    state = load(path, expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()

    result = {'schema': 'word-formation-baseline-v1',
              'accepted_weights': ledger['weights_sha256'],
              'checkpoint_file_sha256': file_sha256(path),
              'tokenizer_sha256': tokenizer.sha256, 'splits': {}}
    for name in ('train', 'development', 'sealed'):
        rows = load_documents(DATA_DIR / f'{name}.jsonl')
        comprehension = [row for row in rows if row['component'] != 'generation']
        generation = [row for row in rows if row['component'] == 'generation']
        result['splits'][name] = {
            'comprehension': detailed_exam(model, tokenizer, comprehension),
            'generation': detailed_exam(model, tokenizer, generation, max_new_tokens=20),
        }
        print(f'{name} comprehension exact={result["splits"][name]["comprehension"]["exact_accuracy"]} '
              f'generation exact={result["splits"][name]["generation"]["exact_accuracy"]}',
              flush=True)
    target = write_artifact(result)
    print(f'result={target}', flush=True)
    print('training=NOT_AUTHORIZED_baseline_only', flush=True)


if __name__ == '__main__':
    main()
