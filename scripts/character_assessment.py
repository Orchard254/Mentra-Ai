"""Read-only character-level assessment of the accepted checkpoint.

Preregistered in research/PRODUCTIVE_WORD_FORMATION_PLAN.md and the 2026-11-30
character assessment plan. No training, no edit, no checkpoint change.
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

import torch
from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.inference.language import sample

EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
LOWERCASE = 'abcdefghijklmnopqrstuvwxyz'
UPPERCASE = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
WORDS = ('teach', 'farm', 'paint', 'build', 'explore', 'design', 'zim', 'vok')


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_case(model, tok, prompt: str, expected: str, max_new: int = 20) -> dict:
    out = sample(model, tok, prompt, max_new_tokens=max_new, greedy=True)
    got = tok.decode(out['token_ids'], errors='replace').strip()
    return {'prompt': prompt, 'expected': expected, 'got': got, 'hit': got == expected}


def write_artifact(payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/character-assessment' / f'{stamp}-{uuid.uuid4().hex[:12]}'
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
    tok = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()

    results = {}

    # 1. Lowercase letter coverage (output competence)
    cases = []
    for ch in LOWERCASE:
        cases.append(run_case(model, tok, f'Write the letter {ch}.\n', ch + '.'))
    results['lowercase'] = {'cases': cases,
                             'accuracy': round(sum(c['hit'] for c in cases) / len(cases), 4)}

    # 2. Uppercase letter coverage
    cases = []
    for ch in UPPERCASE:
        cases.append(run_case(model, tok, f'Write the letter {ch}.\n', ch + '.'))
    results['uppercase'] = {'cases': cases,
                             'accuracy': round(sum(c['hit'] for c in cases) / len(cases), 4)}

    # 3. Letter copying (3-char, 5-char, unseen strings)
    test_strings = ['abc', 'hello', 'xqz', 'zim', 'qzx', 'mno', 'the', 'cat']
    cases = []
    for s in test_strings:
        cases.append(run_case(model, tok, f'Copy: {s}\n', s + '.'))
    results['copy'] = {'cases': cases,
                       'accuracy': round(sum(c['hit'] for c in cases) / len(cases), 4)}

    # 4. Root + suffix construction (generation, not comprehension)
    cases = []
    for root in WORDS:
        derived = root[:-1] + 'er' if root.endswith('e') else root + 'er'
        cases.append(run_case(model, tok, f'Root: {root}\nSuffix: -er\nConstruct the word.\n',
                              derived + '.'))
    results['morphology'] = {'cases': cases,
                             'accuracy': round(sum(c['hit'] for c in cases) / len(cases), 4)}

    # 5. Meaning-conditioned generation
    meanings = {
        'teach': 'a person who helps someone learn',
        'farm': 'a person who grows crops',
        'build': 'a person who makes something',
        'zim': 'a person who spins a wheel',
    }
    cases = []
    for root, meaning in meanings.items():
        derived = root[:-1] + 'er' if root.endswith('e') else root + 'er'
        cases.append(run_case(model, tok,
                              f'Word meaning: {meaning}\nConstruct the word.\n',
                              derived + '.'))
    results['meaning_conditioned'] = {'cases': cases,
                                      'accuracy': round(sum(c['hit'] for c in cases) / len(cases), 4)}

    # Summary
    summary = {k: v['accuracy'] for k, v in results.items()}
    summary['all_pass'] = all(v >= 0.90 for v in summary.values())

    payload = {
        'schema': 'character-assessment-v1', 'accepted_weights': ledger['weights_sha256'],
        'checkpoint_file_sha256': file_sha256(path), 'tokenizer_sha256': tok.sha256,
        'results': results, 'summary': summary,
        'dependency_sha256': {'character_assessment': file_sha256(Path(__file__))},
    }
    target = write_artifact(payload)
    print(f'result={target}', flush=True)
    for k, v in summary.items():
        print(f'{k}={v}', flush=True)
    print(f'all_pass={summary["all_pass"]}', flush=True)
    print('training=NOT_AUTHORIZED_assessment_only', flush=True)


if __name__ == '__main__':
    main()
