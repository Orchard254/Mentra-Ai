"""Read-only exposure audit for subject->superfamily pairings in the accepted V2 student.

The accepted checkpoint stores generated three-hop records by ID/SHA-256 in its receipts,
not as text files. This script regenerates them from the declared lesson generators, accepts
only rows whose SHA-256 matches a TRAIN receipt, and reconstructs the full relation with the
answer polarity actually presented. No training, no inference, no promotion.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load
from three_hop_lesson import TRAIN_NONCE, TRAIN_THIRD, build_3hop_rows, build_3hop_broken

# Verified against the accepted checkpoint's receipt SHA-256 values at runtime.
LESSON_SEED = 27182

_FIRST = re.compile(r'^(?P<a>[a-z]+) is a young (?P<b>[a-z]+)\.')
_SECOND = re.compile(r'The (?P<b>[a-z]+) is a (?P<c>[a-z]+)\.')
_THIRD = re.compile(r'The (?P<c>[a-z]+) (?:is in|belongs to|is a member of) the (?P<s>[a-z]+) group\.')
_QUERY = re.compile(r'Is (?P<a>[a-z]+) in the (?P<q>[a-z]+) group\?\s*\n(?P<ans>yes|no)\.')


def parse_triplet(text: str) -> tuple[str, str, str] | None:
    """Return (subject, QUERIED superfamily, answer) for a taught three-hop row, else None.

    The queried superfamily is the one whose polarity was presented: normal hard negatives
    query a different superfamily than the third fact, and broken-chain rows query the
    superfamily of the wrong category's third fact. Both are negative exposures.
    """
    first, second = _FIRST.search(text), _SECOND.search(text)
    third, query = _THIRD.search(text), _QUERY.search(text)
    if not (first and second and third and query):
        return None
    if first['b'] != second['b'] or first['a'] != query['a']:
        return None
    same_chain = third['c'] == second['c']
    if same_chain:
        if (query['ans'] == 'yes') != (query['q'] == third['s']):
            return None
    elif query['ans'] != 'no' or query['q'] != third['s']:
        return None
    return first['a'], query['q'], query['ans']


def build_exposure(seed: int = LESSON_SEED) -> dict:
    ledger_path = ROOT / 'output/academy/ledger/accepted.json'
    ledger = json.loads(ledger_path.read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    receipts = {ident: sha for ident, sha, split in state['sources']['receipts'] if split == 'train'}

    chain = build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', seed, 3000)
    broken = build_3hop_broken(TRAIN_NONCE, 'train', seed, 2000)
    generated = chain + broken
    resolved = [row for row in generated if receipts.get(row['id']) == row['sha256']]
    if len(resolved) < len(chain):
        raise AssertionError('three-hop train rows do not reproduce the accepted receipts')

    exposure: dict[tuple[str, str], set[str]] = defaultdict(set)
    unparsed = 0
    for row in resolved:
        parsed = parse_triplet(row['text'])
        if parsed is None:
            unparsed += 1
            continue
        subject, superfamily, answer = parsed
        exposure[(subject, superfamily)].add(answer)
    if unparsed:
        raise AssertionError(f'{unparsed} receipt-verified three-hop rows did not parse')

    payload = {
        'schema': 'mentra-subject-superfamily-exposure-v1',
        'accepted_weights_sha256': ledger['weights_sha256'],
        'accepted_checkpoint_sha256': ledger['checkpoint_sha256'],
        'lesson_seed': seed,
        'generated_rows': len(generated),
        'receipt_verified_rows': len(resolved),
        'train_receipts_total': len(receipts),
        'pairs': {f'{s}|{f}': sorted(v) for (s, f), v in sorted(exposure.items())},
        'receipts': {row['id']: row['sha256'] for row in resolved},
    }
    payload['exposure_sha256'] = hashlib.sha256(
        json.dumps(payload['pairs'], sort_keys=True).encode()).hexdigest()
    return payload


def main() -> None:
    payload = build_exposure()
    out = ROOT / 'output/binding-exposure-audit'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'exposure.json').write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    positives = sum('yes' in v for v in payload['pairs'].values())
    negatives = sum('no' in v for v in payload['pairs'].values())
    print(f"accepted_weights={payload['accepted_weights_sha256']}")
    print(f"lesson_seed={payload['lesson_seed']}")
    print(f"generated_rows={payload['generated_rows']} receipt_verified_rows={payload['receipt_verified_rows']}")
    print(f"pairs={len(payload['pairs'])} positive={positives} negative={negatives}")
    print(f"exposure_sha256={payload['exposure_sha256']}")
    sample = next(iter(payload['pairs'].items()))
    print(f"sample_pair={sample[0]} polarities={sample[1]}")


if __name__ == '__main__':
    main()
