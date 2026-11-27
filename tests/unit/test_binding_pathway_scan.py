"""Focused checks for the read-only causal pathway scan (no full scan is run)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import binding_pathway_scan as scan
from three_hop_lesson import TRAIN_NONCE, TRAIN_THIRD, build_3hop_rows
from mentra.tokenization.bpe import ByteBPE

FIXTURE = ROOT / 'tests/fixtures/mentra-frozen-tokenizer.json'


class CharTokenizer:
    vocab_size = 4096

    def encode(self, text):
        return list(text.encode('utf-8'))

    def decode(self, ids, errors='replace'):
        return bytes(ids).decode('utf-8', errors)


def real_pairs(limit=5):
    rows = build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', scan.SEED, 3000)
    receipts = {row['id']: row['sha256'] for row in rows}
    return scan.build_pairs(limit, receipts)


def test_pair_construction_enforces_answers_and_receipts():
    pairs = real_pairs(5)
    assert len(pairs) == 5
    for pair in pairs:
        donor, recipient = pair['donor'], pair['recipient']
        assert donor['passage'] == recipient['passage']
        assert donor['answer'] == 'yes' and recipient['answer'] == 'no'
        assert donor['qa'] == donor['a'] == recipient['qa'] == recipient['a']
        assert donor['q'] == donor['s'] and recipient['q'] != recipient['s']
    with pytest.raises(AssertionError):
        scan.build_pairs(5, {})


def test_role_occurrences_are_distinct_against_the_full_prompt():
    if not FIXTURE.is_file():
        pytest.skip('frozen tokenizer fixture missing')
    tok = ByteBPE.load(FIXTURE)
    item = real_pairs(1)[0]['donor']
    b1 = scan.role_span(tok, item, 'category_b_introduction')
    b2 = scan.role_span(tok, item, 'category_b_relation_subject')
    c1 = scan.role_span(tok, item, 'category_c_relation_object')
    c2 = scan.role_span(tok, item, 'category_c_third_fact_subject')
    assert b1 != b2 and c1 != c2
    text = scan.prompt(item)
    ids = [1, *tok.encode(text)]
    for role, target in (('category_b_introduction', item['b']),
                         ('category_b_relation_subject', item['b']),
                         ('category_c_relation_object', item['c']),
                         ('category_c_third_fact_subject', item['c']),
                         ('passage_subject', item['a']),
                         ('passage_superfamily', item['s']),
                         ('query_subject', item['qa']),
                         ('query_group', item['q'])):
        span = scan.role_span(tok, item, role)
        assert span is not None, role
        decoded = tok.decode(ids[span[0]:span[0] + span[1]], errors='replace')
        assert target in decoded, (role, target, decoded)


def test_final_token_span_uses_bos_prefixed_index():
    tok = CharTokenizer()
    item = real_pairs(1)[0]['donor']
    span = scan.role_span(tok, item, 'final_prompt_token')
    assert span == (len(tok.encode(scan.prompt(item))), 1)


def test_overlap_span_respects_occurrence_and_bos():
    tok = CharTokenizer()
    text = 'x and x and x'
    assert scan.overlap_span(tok, text, 'x', 0)[0] == 1
    assert scan.overlap_span(tok, text, 'x', 2)[0] == 13
    assert scan.overlap_span(tok, text, 'missing', 0) is None


def test_classify_rejects_undersized_controls():
    good = {'N_valid': 60, 'rate': 0.0}
    empty = {'N_valid': 1, 'rate': 0.0}
    assert scan.classify(good, empty, good) == 'insufficient_valid_pairs'
    assert scan.classify(good, good, empty) == 'insufficient_valid_pairs'
    bad = {'N_valid': 60, 'rate': 0.2}
    assert scan.classify(good, bad, good) == 'instrument_invalid'
    assert scan.classify({'N_valid': 60, 'rate': 0.21}, good, good) == 'candidate_causal_position'
    assert scan.classify({'N_valid': 60, 'rate': 0.15}, good, good) == 'inconclusive'


def test_measure_counts_malformed_patched_answers_and_skips_bad_alignment(monkeypatch):
    tok = CharTokenizer()
    pairs = real_pairs(2)
    monkeypatch.setattr(scan, 'role_span', lambda tok, item, role: (1, 1))
    monkeypatch.setattr(scan, '_capture', lambda *args, **kwargs: None)
    answers = iter(['no.', 'maybe.', 'no.', 'no.'])
    monkeypatch.setattr(scan, '_generate', lambda *args, **kwargs: next(answers))
    counts = scan.measure(object(), tok, pairs, 0, 'passage_subject', 'data', {})
    assert counts['N_valid'] == 2
    assert counts['malformed_patched'] == 1
    assert counts['flips'] == 0
    monkeypatch.setattr(scan, 'role_span', lambda tok, item, role: (
        (1, 1) if item['answer'] == 'yes' else (1, 2)))
    skipped = scan.measure(object(), tok, pairs, 0, 'query_group', 'data', {})
    assert skipped['skipped_alignment'] == 2


def test_baseline_is_cached_per_recipient_prompt(monkeypatch):
    tok = CharTokenizer()
    pairs = real_pairs(2)
    monkeypatch.setattr(scan, 'role_span', lambda tok, item, role: (1, 1))
    monkeypatch.setattr(scan, '_capture', lambda *args, **kwargs: None)
    baselines = []

    def fake_generate(model, tokenizer, prompt, patch=None):
        if patch is None:
            baselines.append(prompt)
        return 'no.'

    monkeypatch.setattr(scan, '_generate', fake_generate)
    scan.measure(object(), tok, pairs, 0, 'passage_subject', 'data', {})
    assert len(baselines) == len({scan.prompt(p['recipient']) for p in pairs})


def test_result_writing_is_unique_and_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(scan, 'ROOT', tmp_path)
    first = scan.write_result({'schema': 'test'})
    second = scan.write_result({'schema': 'test'})
    assert first != second and first.is_file() and second.is_file()


def test_checkpoint_mismatch_is_rejected(monkeypatch):
    if not (ROOT / 'output/academy/ledger/accepted.json').is_file():
        pytest.skip('protected ledger not provisioned')
    monkeypatch.setattr(scan, 'EXPECTED_WEIGHTS_SHA256', '0' * 64)
    with pytest.raises(AssertionError):
        scan.verify_provenance()
