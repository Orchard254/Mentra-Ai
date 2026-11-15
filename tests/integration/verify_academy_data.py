"""Offline PR-160 source integrity, native split and frozen-tokenizer audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path

from mentra.data.documents import load_documents, select
from mentra.tokenization.bpe import ByteBPE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--prior-corpus', type=Path, required=True)
    args = parser.parse_args()
    docs = load_documents(args.corpus)
    receipts = [json.loads(line) for line in args.corpus.with_name('source_manifest.jsonl').read_text().splitlines()]
    assert len(receipts) == len(docs) == 216
    by_id = {row['id']: row for row in receipts}
    cache = {}
    for doc in docs:
        key = (doc['source_branch_commit'], doc['source_file'])
        if key not in cache:
            raw = subprocess.check_output(['git', 'show', ':'.join(key)], text=True)
            cache[key] = [json.loads(line) for line in raw.splitlines()]
        original = cache[key][doc['source_line'] - 1]
        assert original['text'] == doc['text']
        assert hashlib.sha256(original['text'].encode()).hexdigest() == doc['sha256']
        receipt = by_id[doc['id']]
        assert (receipt['source_commit'], receipt['source_file'], receipt['source_line']) == (*key, doc['source_line'])
        assert (receipt['source_text_sha256'], receipt['stage'], receipt['split']) == (doc['sha256'], doc['stage'], doc['split'])
    def shingles(records):
        result = set()
        for doc in records:
            words = re.findall(r"[\w']+", doc['text'].casefold())
            result.update(tuple(words[i:i + 12]) for i in range(max(0, len(words) - 11)))
        return result
    train, dev = select(docs, 'train'), select(docs, 'development')
    prior = load_documents(args.prior_corpus)
    assert not shingles(train).intersection(shingles(dev))
    prior_overlap = len(shingles(select(prior, 'train')).intersection(shingles(dev)))
    tokenizer = ByteBPE.load(args.tokenizer)
    assert not {d['sha256'] for d in dev}.intersection(hash_ for _, hash_ in tokenizer.sources)
    lengths = []
    for doc in docs:
        ids = tokenizer.encode(doc['text'])
        assert tokenizer.decode(ids) == doc['text']
        lengths.append(len(ids))
    print(json.dumps({'status': 'pass', 'documents': len(docs), 'source_records_verified': len(docs),
                      'source_blobs': len(cache), 'train': len(train), 'development': len(dev),
                      'stage_counts': dict(Counter(d['split'] + ':' + d['stage'] for d in docs)),
                      'cross_split_12word_overlap': 0, 'prior_train_dev_12word_overlap': prior_overlap,
                      'tokenizer_sha256': tokenizer.sha256, 'vocab_size': tokenizer.vocab_size,
                      'utf8_bytes': sum(len(d['text'].encode()) for d in docs), 'tokens': sum(lengths),
                      'encoded_lengths': {'min': min(lengths), 'median': statistics.median(lengths), 'max': max(lengths),
                                          'over_128': sum(n > 128 for n in lengths),
                                          'over_1024': sum(n > 1024 for n in lengths)},
                      'tokenizer_statistics': tokenizer.statistics(),
                      'limitations': ['public development, not sealed examination',
                                      'family labels alone do not prove template independence',
                                      'semantic and independent educator validation are not certified',
                                      'native stages are coarse exposure tags, not KICD grade equivalence']}, indent=2))


if __name__ == '__main__':
    main()
