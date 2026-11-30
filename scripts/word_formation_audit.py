"""Read-only token-emission and linguistics audit for word-formation data.

No training, no checkpoint change. Reports which derived-word answer IDs were
ever targets in the accepted student's TRAIN receipts, using the exact sources
the accepted lineage declares.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
import word_formation_data as wf


def accepted_state():
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    return load(ROOT / ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])


def train_answer_ids(state, tokenizer) -> set[int]:
    """Token IDs that actually appeared as answer targets in accepted TRAIN rows."""
    needed = {ident for ident, _sha, split in state['sources']['receipts'] if split == 'train'}
    ids: set[int] = set()
    for base in (ROOT / 'output/academy/lessons', ROOT / 'output/academy/grades',
                 ROOT / 'output/g1-sentence', ROOT / 'output/g1-match',
                 ROOT / 'output/g2-paragraph', ROOT / 'output/g2-paragraph-data',
                 ROOT / 'output/g3-composition', ROOT / 'output/g4-purposeful',
                 ROOT / 'output/kicd-lineage', ROOT / 'output/sanitize/converted'):
        if not base.exists():
            continue
        for path in base.rglob('*.jsonl'):
            for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get('id') not in needed:
                    continue
                answer = row['text'].splitlines()[-1].strip()
                ids.update(tokenizer.encode(answer))
    return ids


def audit() -> dict:
    state = accepted_state()
    tokenizer = tokenizer_from_state(state)
    seen = train_answer_ids(state, tokenizer)
    words = {root: wf.derived(root) for root in
             wf.TRAIN_ROOTS + wf.DEV_ROOTS + wf.HELDOUT_ROOTS + wf.INVENTED_ROOTS}
    reported = {}
    for root, word in words.items():
        ids = tokenizer.encode(word + '.')
        reported[word] = {'ids': ids, 'all_seen': all(i in seen for i in ids)}
    return {'tokenizer_sha256': tokenizer.sha256, 'train_answer_ids': len(seen),
            'words': reported}


if __name__ == '__main__':
    print(json.dumps(audit(), sort_keys=True))
