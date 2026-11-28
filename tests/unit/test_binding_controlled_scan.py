"""Focused checks for the preregistered controlled subject-to-chain contrast."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import binding_controlled_scan as controlled
from binding_pathway_scan import ROLES, role_span
from mentra.tokenization.bpe import ByteBPE

FIXTURE = ROOT / 'tests/fixtures/mentra-frozen-tokenizer.json'


def test_controlled_pairs_share_query_and_oppose_answers():
    tok = ByteBPE.load(FIXTURE)
    pairs = controlled.build_controlled_pairs(tok, 5)
    assert len(pairs) == 5
    for pair in pairs:
        donor, recipient = pair['donor'], pair['recipient']
        assert donor['q'] == recipient['q'] == controlled.QUERY_GROUP
        assert donor['answer'] == 'yes' and recipient['answer'] == 'no'
        assert donor['a'] != recipient['a']
        assert donor['c'] != recipient['c'] and donor['s'] != recipient['s']
        assert donor['passage'].endswith(f'{controlled.QUERY_GROUP} group.')
        assert recipient['passage'].endswith(f'{controlled.OTHER_GROUP} group.')
        for role in ROLES:
            d_span, r_span = role_span(tok, donor, role), role_span(tok, recipient, role)
            assert d_span is not None and r_span is not None and d_span[1] == r_span[1], role


def test_pairs_enforce_unique_subjects_and_clear_failure(monkeypatch):
    tok = ByteBPE.load(FIXTURE)
    pairs = controlled.build_controlled_pairs(tok, 5)
    assert len({p['donor']['a'] for p in pairs}) == 5
    assert len({p['recipient']['a'] for p in pairs}) == 5
    monkeypatch.setattr(controlled, 'make_subjects', lambda tok, rng=None: ['alpha', 'beta'])
    try:
        controlled.build_controlled_pairs(tok, 5)
    except AssertionError as exc:
        assert 'unique aligned controlled pairs' in str(exc)
    else:
        raise AssertionError('insufficient unique pairs did not fail clearly')


def test_closed_scan_execution_is_disabled():
    try:
        controlled.main()
    except RuntimeError as exc:
        assert 'closed' in str(exc)
    else:
        raise AssertionError('closed activation-swap scan can still execute')


def test_deviation_is_recorded_in_preregistration():
    text = (ROOT / 'research/BINDING_CONTROLLED_SCAN_PLAN.md').read_text()
    assert 'not claimed as accepted TRAIN examples' in text
    assert 'Same query group, opposite correct answers' in text
