from copy import deepcopy
from pathlib import Path

import pytest
import torch

from mentra.data.documents import assigned_split, load_documents, sample_tokens, select, validate_documents, windows
from mentra.tokenization.bpe import ByteBPE

PATH = Path(__file__).resolve().parents[2] / 'tests/fixtures/legacy/language/authored.jsonl'


def test_corpus_rights_splits_and_training_only_tokenizer():
    docs = load_documents(PATH)
    assert len(docs) >= 25
    assert all(d['split'] == assigned_split(d['family']) for d in docs)
    train, dev = select(docs, 'train'), select(docs, 'development')
    assert train and dev
    assert {d['id'] for d in train}.isdisjoint(d['id'] for d in dev)
    tokenizer = ByteBPE.fit(train, vocab_size=270)
    assert {x[0] for x in tokenizer.sources} == {d['id'] for d in train}
    with pytest.raises(ValueError):
        ByteBPE.fit(dev, vocab_size=270)
    with pytest.raises(ValueError):
        select(docs, 'sealed')


def test_boundaries_correct_shift_padding_and_reproducible_sampling():
    docs = select(load_documents(PATH), 'train')[:2]
    tokenizer = ByteBPE.fit(docs, vocab_size=270)
    data = windows(docs, tokenizer, 32, split='train')
    for identity in {d['id'] for d in docs}:
        indices = [i for i, value in enumerate(data.document_ids) if value == identity]
        targets = [int(t) for i in indices for t in data.targets[i] if int(t)]
        original = tokenizer.encode(next(d['text'] for d in docs if d['id'] == identity), boundaries=True)
        assert targets == original[1:]
    a = sample_tokens(data, 101, torch.Generator().manual_seed(42))
    b = sample_tokens(data, 101, torch.Generator().manual_seed(42))
    assert (a[1] != 0).sum() == 101
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize('fault', ['hash', 'rights', 'duplicate', 'template'])
def test_invalid_sources_and_leakage_fail(fault):
    docs = deepcopy(load_documents(PATH))
    if fault == 'hash': docs[0]['sha256'] = 'bad'
    if fault == 'rights': docs[0]['approved'] = False
    if fault == 'duplicate': docs.append(dict(docs[0]))
    if fault == 'template':
        docs[1]['template_family'] = docs[0]['template_family']
        docs[1]['split'] = 'development' if docs[0]['split'] == 'train' else 'train'
    with pytest.raises(ValueError): validate_documents(docs)
