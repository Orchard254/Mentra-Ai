"""Artifact-free checks for the read-only activation probe's span and answer logic."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import binding_activation_probe as probe


class CharTokenizer:
    """Byte-level stub with no merges, so span boundaries are unambiguous."""

    vocab_size = 4096

    def encode(self, text):
        return list(text.encode('utf-8'))

    def decode(self, ids, errors='replace'):
        return bytes(ids).decode('utf-8', errors=errors)


def test_query_span_finds_the_query_subject_not_the_passage_mention():
    tok = CharTokenizer()
    passage = 'alpha is a young beta. The beta is a gamma. The gamma is in the animal group.'
    span = probe.query_span(tok, passage, 'alpha', 'animal')
    assert span is not None
    start, length = span
    ids = [1, *tok.encode(f'{passage} Is alpha in the animal group?')]
    assert tok.decode(ids[start:start + length]).strip() == 'alpha'


def test_entity_span_finds_the_queried_entity():
    tok = CharTokenizer()
    prompt = 'The alpha chased the beta. Who chased the beta?'
    span = probe.entity_span(tok, prompt, 'beta')
    assert span is not None
    start, length = span
    assert tok.decode([1, *tok.encode(prompt)][start:start + length]).strip() == 'beta'


def test_answer_parsers_keep_yes_no_and_entity_answers_separate():
    assert probe.parse_yesno('yes.\n') == 'yes'
    assert probe.parse_yesno(' No. ') == 'no'
    assert probe.parse_yesno('maybe.') == 'malformed'
    assert probe.parse_entity('The brother.\n') == 'brother'
    assert probe.parse_entity('yes.') == 'malformed'


def test_measure_keeps_baseline_correct_pairs_in_the_denominator(monkeypatch):
    tok = CharTokenizer()
    passage = 'alpha is a young beta. The beta is a gamma. The gamma is in the animal group.'
    case = (passage, 'alpha', 'gamma', 'animal', 'plant')
    monkeypatch.setattr(probe, '_capture', lambda *args, **kwargs: None)
    answers = iter(['yes.', 'maybe.'])

    def fake_generate(model, tokenizer, prompt, patch=None):
        return next(answers)

    monkeypatch.setattr(probe, '_generate', fake_generate)
    flips, valid, correct, malformed_base, malformed_patched = probe._measure(
        object(), tok, [case], 0, 'data')
    assert (flips, valid, correct) == (0, 1, 0)
    assert malformed_patched == 1
