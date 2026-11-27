"""Focused checks for the redesigned read-only causal pathway scan (no full scan)."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import binding_pathway_scan as scan
import binding_exposure_audit as audit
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
    tok = ByteBPE.load(FIXTURE)
    rows = build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', scan.SEED, 3000)
    receipts = {row['id']: row['sha256'] for row in rows}
    return tok, scan.build_pairs(limit, receipts, tok)


def test_pair_construction_enforces_causal_contrast_and_receipts():
    tok, pairs = real_pairs(5)
    assert len(pairs) == 5
    for pair in pairs:
        donor, recipient = pair['donor'], pair['recipient']
        assert donor['passage'] != recipient['passage'] and donor['a'] != recipient['a']
        assert donor['answer'] == 'yes' and recipient['answer'] == 'no'
        assert donor['qa'] == donor['a'] and recipient['qa'] == recipient['a']
        assert donor['q'] == donor['s'] and recipient['q'] != recipient['s']
        for role in scan.TRANSFER_ROLES:
            d_span, r_span = scan.role_span(tok, donor, role), scan.role_span(tok, recipient, role)
            assert d_span is not None and r_span is not None and d_span[1] == r_span[1]
    with pytest.raises(AssertionError):
        scan.build_pairs(5, {}, tok)


def test_role_occurrences_are_distinct_against_the_full_prompt():
    tok, pairs = real_pairs(1)
    item = pairs[0]['donor']
    assert scan.role_span(tok, item, 'category_b_introduction') != \
        scan.role_span(tok, item, 'category_b_relation_subject')
    assert scan.role_span(tok, item, 'category_c_relation_object') != \
        scan.role_span(tok, item, 'category_c_third_fact_subject')
    ids = [1, *tok.encode(scan.prompt(item))]
    for role, target in (('category_b_introduction', item['b']),
                         ('category_b_relation_subject', item['b']),
                         ('category_c_relation_object', item['c']),
                         ('category_c_third_fact_subject', item['c']),
                         ('passage_subject', item['a']),
                         ('passage_superfamily', item['s'])):
        span = scan.role_span(tok, item, role)
        assert span is not None, role
        assert target in tok.decode(ids[span[0]:span[0] + span[1]], errors='replace')


def test_final_token_span_uses_bos_prefixed_index():
    tok, pairs = real_pairs(1)
    prompt = scan.prompt(pairs[0]['donor'])
    assert scan.role_span(tok, pairs[0]['donor'], 'final_prompt_token') == \
        (len(tok.encode(prompt)), 1)


def test_overlap_span_requires_word_boundaries_and_honours_occurrence():
    tok = CharTokenizer()
    text = 'animal and a'
    start, _length = scan.overlap_span(tok, text, 'a', 0)
    assert tok.decode([1, *tok.encode(text)][start:start + 1]) == 'a'
    assert scan.overlap_span(tok, 'x and x and x', 'x', 2)[0] == 13


def test_classify_rejects_undersized_controls():
    good = {'N_valid': 60, 'rate': 0.0}
    empty = {'N_valid': 1, 'rate': 0.0}
    assert scan.classify(good, empty, good) == 'insufficient_valid_pairs'
    assert scan.classify(good, good, empty) == 'insufficient_valid_pairs'
    assert scan.classify(good, {'N_valid': 60, 'rate': 0.2}, good) == 'instrument_invalid'
    assert scan.classify({'N_valid': 60, 'rate': 0.21}, good, good) == 'candidate_causal_position'
    assert scan.classify({'N_valid': 60, 'rate': 0.15}, good, good) == 'inconclusive'


def test_measure_counts_malformed_patches_and_skips_no_contrast(monkeypatch):
    tok = CharTokenizer()
    _tok, pairs = real_pairs(2)
    monkeypatch.setattr(scan, 'role_span', lambda tok, item, role: (1, 1))
    captures = iter([torch.zeros(1, 1), torch.ones(1, 1)] * 2)
    monkeypatch.setattr(scan, '_capture', lambda *args, **kwargs: next(captures))
    answers = iter(['no.', 'maybe.', 'no.', 'no.'])
    monkeypatch.setattr(scan, '_generate', lambda *args, **kwargs: next(answers))
    counts = scan.measure(object(), tok, pairs, 0, 'passage_subject', 'data', {})
    assert counts['N_valid'] == 2 and counts['malformed_patched'] == 1 and counts['flips'] == 0
    monkeypatch.setattr(scan, '_capture', lambda *args, **kwargs: torch.zeros(1, 1))
    skipped = scan.measure(object(), tok, pairs, 0, 'passage_subject', 'data', {})
    assert skipped['no_contrast_skipped'] == 2 and skipped['N_valid'] == 0


def test_baseline_is_cached_per_recipient_prompt(monkeypatch):
    tok = CharTokenizer()
    _tok, pairs = real_pairs(2)
    monkeypatch.setattr(scan, 'role_span', lambda tok, item, role: (1, 1))
    monkeypatch.setattr(scan, '_capture', lambda *args, **kwargs: torch.zeros(1, 1))
    baselines = []

    def fake_generate(model, tokenizer, prompt, patch=None):
        if patch is None:
            baselines.append(prompt)
        return 'no.'

    monkeypatch.setattr(scan, '_generate', fake_generate)
    scan.measure(object(), tok, pairs, 0, 'passage_subject', 'sham', {})
    assert len(baselines) == len({scan.prompt(p['recipient']) for p in pairs})


def test_result_writing_is_unique_and_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(scan, 'ROOT', tmp_path)
    first = scan.write_result({'schema': 'test'})
    second = scan.write_result({'schema': 'test'})
    assert first != second and first.is_file() and second.is_file()


def passing_contrasts():
    report = {}
    for layer in scan.LAYERS:
        for role in scan.ROLES:
            required = role in scan.TRANSFER_ROLES
            report[f'L{layer}:{role}'] = {
                'samples': 5 if required else 0,
                'min_abs_diff': 1e-3 if required else None,
                'max_abs_diff': 1e-2 if required else None,
                'contrast_at_samples': required,
            }
    return report


def test_failed_preflight_contrast_prevents_scan_execution(monkeypatch):
    contrasts = passing_contrasts()
    contrasts['L0:passage_subject']['min_abs_diff'] = 0.0
    contrasts['L0:passage_subject']['contrast_at_samples'] = False
    calls = []

    def fake_measure(*args, **kwargs):
        calls.append(args)
        return {'N_valid': 60, 'rate': 0.0}

    monkeypatch.setattr(scan, 'measure', fake_measure)
    with pytest.raises(AssertionError, match='preflight contrast gate failed'):
        scan.execute_scan(object(), object(), [], contrasts, {'roles': {}})
    assert calls == []


def test_insufficient_preflight_samples_prevent_scan_execution(monkeypatch):
    contrasts = passing_contrasts()
    contrasts['L2:category_c_relation_object']['samples'] = 1
    monkeypatch.setattr(scan, 'measure', lambda *args, **kwargs: pytest.fail('scan started'))
    with pytest.raises(AssertionError, match='only 1 preflight samples'):
        scan.execute_scan(object(), object(), [], contrasts, {'roles': {}})


def test_passing_preflight_permits_scan_execution(monkeypatch):
    contrasts = passing_contrasts()
    assert scan.gate_contrast(contrasts) is True
    monkeypatch.setattr(scan, 'measure', lambda *args, **kwargs: {
        'N_valid': 60, 'rate': 0.0, 'flips': 0})
    monkeypatch.setattr(scan, 'classify', lambda *args: 'no_detectable_transfer')
    result = scan.execute_scan(object(), object(), [], contrasts, {'roles': {}})
    assert len(result['roles']) == len(scan.LAYERS) * len(scan.ROLES)
    assert result['candidates'] == []


def test_gate_failure_writes_unique_diagnostic_before_abort(tmp_path, monkeypatch):
    monkeypatch.setattr(scan, 'ROOT', tmp_path)
    contrasts = passing_contrasts()
    contrasts['L1:passage_superfamily']['min_abs_diff'] = 0.0
    contrasts['L1:passage_superfamily']['contrast_at_samples'] = False
    with pytest.raises(AssertionError, match='preflight contrast gate failed'):
        scan.abort_on_gate_failure(contrasts)
    artifacts = list((tmp_path / 'output/binding-pathway-scan').glob('*/preflight-gate.json'))
    assert len(artifacts) == 1
    payload = json.loads(artifacts[0].read_text())
    assert payload['verdict'] == 'ABORTED'
    assert 'L1:passage_superfamily' in payload['reason']
    assert payload['preflight_contrast'] == contrasts


def test_query_side_role_with_samples_and_no_contrast_aborts():
    contrasts = passing_contrasts()
    key = 'L0:query_group'
    contrasts[key]['samples'] = 5
    contrasts[key]['min_abs_diff'] = 0.0
    contrasts[key]['contrast_at_samples'] = False
    with pytest.raises(AssertionError, match=key):
        scan.gate_contrast(contrasts)


def test_checkpoint_mismatch_is_rejected(monkeypatch):
    if not (ROOT / 'output/academy/ledger/accepted.json').is_file():
        pytest.skip('protected ledger not provisioned')
    monkeypatch.setattr(scan, 'EXPECTED_WEIGHTS_SHA256', '0' * 64)
    with pytest.raises(AssertionError):
        scan.verify_provenance()
