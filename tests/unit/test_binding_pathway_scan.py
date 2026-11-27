"""Artifact-free checks for the read-only causal pathway scan."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import binding_pathway_scan as scan
from mentra.tokenization.bpe import ByteBPE

FIXTURE = ROOT / 'tests/fixtures/mentra-frozen-tokenizer.json'


def test_minimal_pairs_expose_all_named_roles():
    pairs = scan.build_pairs(5)
    assert pairs
    for pair in pairs:
        donor, recipient = pair['donor'], pair['recipient']
        assert donor['answer'] == 'yes' and recipient['answer'] == 'no'
        assert donor['passage'] == recipient['passage']
        assert all(donor[field] for field in ('a', 'b', 'c', 's', 'q'))


def test_overlap_span_recovers_subject_under_real_merges():
    tok = ByteBPE.load(FIXTURE)
    pair = scan.build_pairs(1)[0]
    span = scan.overlap_span(tok, pair['donor']['passage'], pair['donor']['a'])
    assert span is not None
    start, length = span
    ids = [1, *tok.encode(pair['donor']['passage'])]
    assert pair['donor']['a'] in tok.decode(ids[start:start + length], errors='replace')
