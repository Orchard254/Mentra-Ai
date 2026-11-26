"""Focused gates for the opt-in auxiliary binding objective (research-only harness)."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.data.documents import answer_windows, sample_row_indices

import auxiliary_binding_trainer as ab
import novel_label_lesson as n


def _rows():
    ev = n.FreshVocab(n.EXAM_SEED)
    return n.build_binding_rows(ev, n.COMPLETE_TRAIN_FORMS, 'train', count=4, seed=27182)


def _tokenizer():
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    return tokenizer_from_state(state)


def _state():
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    return load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])


def test_aux_target_uses_subject_own_chain():
    tok = _tokenizer()
    rows = _rows()
    for row in rows:
        target = ab.aux_target(row, tok)
        assert target is not None
        subject, asked = ab.QRE.search(row['text'].splitlines()[0]).groups()
        families = ab.SFRE.findall(row['text'].splitlines()[0])
        subjects = __import__('re').findall(r'(\w+) is a young \w+\.', row['text'])
        assert tok.decode(list(target.subject_ids)) == subject
        assert tok.decode(list(target.superfamily_ids)) == families[subjects.index(subject)]
        assert target.question == f'Is {subject} in the {asked} group?'


def test_swapped_label_target_is_detected():
    tok = _tokenizer()
    for row in _rows():
        correct = ab.aux_target(row, tok)
        swapped = ab.aux_target(row, tok, random_labels=True)
        assert correct is not None and swapped is not None
        assert correct.subject_ids == swapped.subject_ids
        assert correct.superfamily_ids != swapped.superfamily_ids
        assert correct.question == swapped.question


def test_auxiliary_loss_uses_query_subject_position():
    tok = _tokenizer()
    rows = _rows()
    data = answer_windows(rows, tok, 64, split='train')
    idx = ab.build_aux_index(rows, data, tok)
    source_rows = sample_row_indices(data, 4, torch.Generator().manual_seed(0))
    x = data.inputs[source_rows]
    model = restore_model(_state())
    pos, family_ids = idx[int(source_rows[0])]
    assert len(family_ids) > 0
    logits, _ = model(x[0:1])
    expected = torch.nn.functional.cross_entropy(
        logits[0, pos].unsqueeze(0).expand(len(family_ids), -1),
        torch.tensor(family_ids, dtype=torch.long))
    actual = ab.auxiliary_loss(model, x[:1], source_rows[:1], idx)
    assert torch.allclose(actual, expected, rtol=1e-4, atol=1e-6)


def test_sampled_window_mapping_and_loss_dimensions():
    tok = _tokenizer()
    rows = _rows()
    data = answer_windows(rows, tok, 64, split='train')
    idx = ab.build_aux_index(rows, data, tok)
    assert len(idx) == len(data.inputs), 'all query windows must receive auxiliary supervision'
    source_rows = sample_row_indices(data, 8, torch.Generator().manual_seed(0))
    x = data.inputs[source_rows]
    assert all(int(source) in range(len(data.inputs)) for source in source_rows)
    rows_by_id = {row['id']: row for row in rows}
    for source, (pos, labels) in idx.items():
        target = ab.aux_target(rows_by_id[data.document_ids[source]], tok)
        prefix = ''.join(tok.decode([int(token)]) for token in data.inputs[source, :pos + 1]
                         if int(token) != 0)
        assert target.question in tok.decode([int(token) for token in data.inputs[source]
                                              if int(token) != 0])
        assert len(prefix) >= prefix.rfind(target.question) + target.subject_end_char
        assert len(labels) >= 1
    model = restore_model(_state())
    loss = ab.auxiliary_loss(model, x, source_rows, idx)
    assert loss.ndim == 0 and float(loss) >= 0
    loss.backward()
    assert model.head.weight.grad is not None
