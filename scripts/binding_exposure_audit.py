"""Read-only exposure audit for subject->label pairings in the accepted V2 student.

The accepted checkpoint stores generated training records by ID/SHA-256 in its receipts,
not as text files. This script regenerates the three-hop, two-hop, category and role
records from their declared generators with a seed proven to reproduce the receipts,
accepts only rows whose SHA-256 matches a TRAIN receipt, and reconstructs the full
relation with the answer polarity actually presented. No training, no promotion.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load
from three_hop_lesson import TRAIN_NONCE, TRAIN_THIRD, build_3hop_rows, build_3hop_broken
from two_hop_chaining_lesson import (TRAIN_NONCE as HOP_NONCE, TRAIN_CHAIN_FORMS,
                                     build_chain_rows)
from category_relation_lesson import (TRAIN_NONCE as CAT_NONCE, TRAIN_FORMS as CAT_FORMS,
                                      build_category_rows)
from semantic_roles import NOUNS, role_rows

LESSON_SEED = 27182  # reproduces every declared generator's TRAIN receipt SHAs

_FIRST = re.compile(r'^(?P<a>[a-z]+) is a young (?P<b>[a-z]+)\.')
_SECOND = re.compile(r'The (?P<b>[a-z]+) is a (?P<c>[a-z]+)\.')
_THIRD = re.compile(r'The (?P<c>[a-z]+) (?:is in|belongs to|is a member of) the (?P<s>[a-z]+) group\.')
_QUERY = re.compile(r'Is (?P<a>[a-z]+) in the (?P<q>[a-z]+) group\?\s*\n(?P<ans>yes|no)\.')
_SUBJECT = re.compile(r'^([a-z]+) (?:is|belongs) ')
_QUERY_ANY = re.compile(r'(?:Is|Does) (?P<a>[a-z]+) (?:an example of a (?P<ex>[a-z]+)|'
                        r'one of the (?P<one>[a-z]+)|a (?:young )?(?P<cat>[a-z]+)|'
                        r'in the (?P<sup>[a-z]+) group|belong to the (?P<own>[a-z]+) group)'
                        r'\?\s*\n(?P<ans>yes|no)\.')


def parse_triplet(text: str) -> tuple[str, str, str] | None:
    """(subject, QUERIED superfamily, answer) for a taught three-hop relation."""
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


def parse_direct(text: str) -> tuple[str, str, str] | None:
    """(subject, queried category/superfamily, answer) for two-hop/category rows."""
    subject = _SUBJECT.search(text)
    query = _QUERY_ANY.search(text)
    if not (subject and query) or subject.group(1) != query['a']:
        return None
    label = (query['ex'] or query['one'] or query['cat'] or query['sup'] or query['own'])
    return subject.group(1), label, query['ans']


def build_exposure(seed: int = LESSON_SEED) -> dict:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    receipts = {ident: sha for ident, sha, split in state['sources']['receipts'] if split == 'train'}

    threehop = (build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', seed, 3000)
                + build_3hop_broken(TRAIN_NONCE, 'train', seed, 2000))
    all_pairs = [(a, b) for a in NOUNS for b in NOUNS if a != b]
    random.Random(606).shuffle(all_pairs)
    sources = {
        'threehop': threehop,
        'twohop': build_chain_rows(HOP_NONCE, TRAIN_CHAIN_FORMS, 'train', seed, 3000),
        'category': build_category_rows(CAT_NONCE, CAT_FORMS, 'train', seed, 1200),
        'roles': role_rows(all_pairs[:300], 'train'),
    }
    # Broken-chain "yes" rows are text-identical to three-hop rows and were deduplicated
    # out of the accepted lesson, so their IDs never entered the receipts. Require every
    # three-hop chain row to match; for other sources require all generated rows to match.
    minimum = {'threehop': len(build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', seed, 3000)),
               'twohop': len(sources['twohop']), 'category': len(sources['category']),
               'roles': len(sources['roles'])}
    verified = {}
    for name, rows in sources.items():
        good = [row for row in rows if receipts.get(row['id']) == row['sha256']]
        if len(good) < minimum[name]:
            raise AssertionError(f'{name} rows do not reproduce the accepted receipts')
        verified[name] = good

    exposure: dict[tuple[str, str], set[str]] = defaultdict(set)
    subjects: set[str] = set()
    for row in verified['threehop']:
        parsed = parse_triplet(row['text'])
        if parsed is None:
            raise AssertionError(f'three-hop row {row["id"]} did not parse')
        subject, label, answer = parsed
        exposure[(subject, label)].add(answer)
        subjects.add(subject)
    for name in ('twohop', 'category'):
        for row in verified[name]:
            parsed = parse_direct(row['text'])
            if parsed is None:
                raise AssertionError(f'{name} row {row["id"]} did not parse')
            subject, label, answer = parsed
            exposure[(subject, label)].add(answer)
            subjects.add(subject)
    for row in verified['roles']:
        parts = row.get('provenance', '').split('|')
        if len(parts) == 3 and parts[0] == 'roles_v1':
            subjects.update(parts[1:])

    receipt_map = {row['id']: row['sha256'] for rows in verified.values() for row in rows}
    payload = {
        'schema': 'mentra-training-exposure-v2',
        'accepted_weights_sha256': ledger['weights_sha256'],
        'accepted_checkpoint_sha256': ledger['checkpoint_sha256'],
        'lesson_seed': seed,
        'sources': {name: len(rows) for name, rows in verified.items()},
        'train_receipts_total': len(receipts),
        'receipt_verified_rows': len(receipt_map),
        'subjects': sorted(subjects),
        'pairs': {f'{s}|{label}': sorted(v) for (s, label), v in sorted(exposure.items())},
        'receipts': receipt_map,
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
    print(f"sources={payload['sources']}")
    print(f"receipt_verified_rows={payload['receipt_verified_rows']} subjects={len(payload['subjects'])}")
    print(f"pairs={len(payload['pairs'])} positive={positives} negative={negatives}")
    print(f"exposure_sha256={payload['exposure_sha256']}")


if __name__ == '__main__':
    main()
