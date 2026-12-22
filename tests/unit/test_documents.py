from copy import deepcopy
from pathlib import Path

import pytest
import torch

from mentra.data.documents import (answer_windows, assigned_split, load_documents, sample_rows,
                                   sample_tokens, select, validate_documents, windows)
from mentra.tokenization.bpe import ByteBPE

PATH = Path(__file__).resolve().parents[1] / 'fixtures/authored.jsonl'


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


def test_answer_windows_supervise_only_student_reply_and_terminator():
    import hashlib
    base = dict(load_documents(PATH)[0])
    base['split'] = 'train'
    base['approved'] = True
    docs = []
    for index, answer in enumerate(('map', 'fig', 'Mentra')):
        row = dict(base)
        row.update({
            'id': f'answer-mask-{index}',
            'text': f'Teacher: Repeat only {answer}.\nStudent: {answer}',
            'family': f'answer-mask-family-{index}',
            'template_family': f'answer-mask-template-{index}',
        })
        row['sha256'] = hashlib.sha256(row['text'].encode()).hexdigest()
        docs.append(row)
    tokenizer = ByteBPE.fit(docs, vocab_size=270)
    data = answer_windows(docs, tokenizer, 32, split='train')
    assert len(data.inputs) == 3
    for row, doc in enumerate(docs):
        labels = [int(t) for t in data.targets[row] if int(t)]
        answer = doc['text'].splitlines()[-1].split(':', 1)[1].strip()
        assert labels == [*tokenizer.encode(answer), 2]
        assert int(data.inputs[row, 0]) == 1  # BOS retained after alignment
    a = sample_rows(data, 2, torch.Generator().manual_seed(42))
    b = sample_rows(data, 2, torch.Generator().manual_seed(42))
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_answer_windows_support_cue_free_rows_and_per_row_prefix():
    import hashlib
    base = dict(load_documents(PATH)[0])
    base['split'] = 'train'
    base['approved'] = True
    examples = (
        ('Make a sentence with cat and mat.\nStudent: The cat is on the mat.', 'Student: '),
        ('Make a sentence with dog and pen.\nThe dog is on the pen.', ''),
    )
    docs = []
    for index, (text, prefix) in enumerate(examples):
        row = dict(base)
        row.update({
            'id': f'cue-free-{index}', 'text': text, 'answer_prefix': prefix,
            'family': f'cue-free-family-{index}', 'template_family': f'cue-free-tpl-{index}',
        })
        row['sha256'] = hashlib.sha256(text.encode()).hexdigest()
        docs.append(row)
    tokenizer = ByteBPE.fit(docs, vocab_size=270)
    data = answer_windows(docs, tokenizer, 32, split='train')
    assert len(data.inputs) == len(docs)
    for row, doc in enumerate(docs):
        labels = [int(t) for t in data.targets[row] if int(t)]
        answer = (doc['text'].splitlines()[-1].split(':', 1)[1].strip()
                  if doc['answer_prefix'] else doc['text'].splitlines()[-1].strip())
        assert labels == [*tokenizer.encode(answer), 2]


@pytest.mark.parametrize('fault', ['hash', 'rights', 'duplicate', 'template'])
def test_invalid_sources_and_leakage_fail(fault):
    docs = deepcopy(load_documents(PATH))
    if fault == 'hash':
        docs[0]['sha256'] = 'bad'
    if fault == 'rights':
        docs[0]['approved'] = False
    if fault == 'duplicate':
        docs.append(dict(docs[0]))
    if fault == 'template':
        docs[1]['template_family'] = docs[0]['template_family']
        docs[1]['split'] = 'development' if docs[0]['split'] == 'train' else 'train'
    with pytest.raises(ValueError):
        validate_documents(docs)



def test_six_phase_documents_preserve_full_trajectory_spans_and_mix_with_replay():
    import hashlib

    from mentra.data.reasoning import PHASES, to_native_documents
    from mentra.data.documents import sample_complete_rows

    record = {
        "record_id": "reasoning-train-001",
        "source_document": "reasoning-workbook-a",
        "domain": "mathematics",
        "question": "A learner has 12 blocks and uses 5. How many remain?",
        "phases": {
            key: f"Phase {index + 1} reasons about the stated quantities and their relationship."
            for index, (key, _) in enumerate(PHASES)
        },
    }
    reasoning = to_native_documents(
        [record], split="train", storage_location="datasets/curricula/reasoning/train.jsonl"
    )[0]
    ordinary = dict(load_documents(PATH)[0])
    ordinary.update(
        id="ordinary-replay-001",
        stage="reasoning",
        split="train",
        family="train:ordinary-replay-family",
        template_family="train:ordinary-replay-template",
        text="The earlier lesson taught a reusable sentence pattern.",
    )
    ordinary["sha256"] = hashlib.sha256(ordinary["text"].encode()).hexdigest()
    tokenizer = ByteBPE.fit([reasoning, ordinary], vocab_size=300)
    data = windows([reasoning, ordinary], tokenizer, 8192, split="train")
    assert data.inputs.shape == data.targets.shape == data.phase_ids.shape == (2, 8192)
    phase_row = data.document_ids.index("reasoning-train-001")
    ordinary_row = data.document_ids.index("ordinary-replay-001")
    assert set(int(value) for value in data.phase_ids[phase_row].tolist()) == {-1, 0, 1, 2, 3, 4, 5}
    assert set(data.phase_ids[ordinary_row].tolist()) == {-1}
    x, y, labels = sample_complete_rows(data, 4, torch.Generator().manual_seed(5))
    assert x.shape == y.shape == labels.shape == (4, 8192)
    assert all(bool((labels[row] == phase).any()) for row in range(4) for phase in range(6)
               if bool((labels[row] >= 0).any()))
    with pytest.raises(ValueError, match="refusing truncation"):
        windows([reasoning], tokenizer, 16, split="train")


def test_six_phase_span_metadata_rejects_overlap_and_out_of_range():
    import hashlib

    from mentra.data.reasoning import PHASES, to_native_documents

    record = {
        "record_id": "reasoning-train-002",
        "source_document": "reasoning-workbook-b",
        "question": "Why do plants need light?",
        "phases": {
            key: f"Phase {index + 1} explains a relevant biological relationship."
            for index, (key, _) in enumerate(PHASES)
        },
    }
    document = to_native_documents(
        [record], split="train", storage_location="datasets/curricula/reasoning/train.jsonl"
    )[0]
    tokenizer = ByteBPE.fit([document], vocab_size=300)
    broken = dict(document)
    broken["phase_spans"] = [dict(span) for span in document["phase_spans"]]
    broken["phase_spans"][1]["start_byte"] = broken["phase_spans"][0]["start_byte"]
    with pytest.raises(ValueError, match="overlapping or out-of-range"):
        windows([broken], tokenizer, 8192, split="train")
    broken["phase_spans"] = [dict(span) for span in document["phase_spans"]]
    broken["phase_spans"][-1]["end_byte"] = len(document["text"].encode("utf-8")) + 1
    with pytest.raises(ValueError, match="overlapping or out-of-range"):
        windows([broken], tokenizer, 8192, split="train")


def test_reasoning_corpus_contract_is_importable_and_phase_adapter_is_native():
    from dataclasses import is_dataclass

    from mentra.data.reasoning import PHASES, ReasoningCorpus, to_native_documents

    assert is_dataclass(ReasoningCorpus)
    record = {
        "record_id": "reasoning-import-regression",
        "source_document": "reasoning-import-workbook",
        "domain": "logic",
        "question": "All squares are rectangles. Is every square a rectangle?",
        "phases": {
            key: f"Phase {index + 1} checks the relevant relationship and conclusion."
            for index, (key, _) in enumerate(PHASES)
        },
    }
    native = to_native_documents(
        [record],
        split="train",
        storage_location="datasets/curricula/reasoning/train.jsonl",
    )
    assert len(native) == 1
    assert native[0]["stage"] == "reasoning"
    assert [span["phase_id"] for span in native[0]["phase_spans"]] == list(range(6))
