"""Unit checks for the probe, including a mandatory real-tokenizer check.

The frozen 4,096-token ByteBPE vocabulary is committed as a non-sensitive test fixture
(tokens only, no weights or private data). Its SHA-256 is pinned here so CI must run the
real-tokenizer path rather than silently skipping it when output/ or runs/ is absent.
"""
import hashlib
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
    counts = probe._measure(object(), tok, [case], 0, 'data')
    assert counts['flips'] == 0
    assert counts['N_valid'] == 1
    assert counts['baseline_correct'] == 1
    assert counts['baseline_incorrect'] == 0
    assert counts['patched_correct'] == 0
    assert counts['malformed_patched'] == 1


def test_pairs_reject_all_taught_pairings_and_category_labels(monkeypatch):
    monkeypatch.setattr(probe, 'TRAIN_NOUNS', ['alpha', 'beta', 'gamma', 'delta'])
    exposure = {('alpha', 'animal')}  # a taught positive that must be excluded
    cases = probe._pairs(exposure, set(probe.TRAIN_NOUNS),
                         {'animal', 'plant', 'artifact', 'bird'})
    assert cases
    for _passage, a1, a2, s1, s2 in cases:
        assert s1 in ('animal', 'plant', 'artifact') and s2 in ('animal', 'plant', 'artifact')
        assert all((a, s) not in exposure for a in (a1, a2) for s in (s1, s2))


class MergeTokenizer(CharTokenizer):
    """Stub whose tokenizer merges '. The ' into one token, as real ByteBPE does."""

    MERGED = 300

    def encode(self, text):
        ids = super().encode(text)
        needle = super().encode('. The ')
        out, i = [], 0
        while i < len(ids):
            if ids[i:i + len(needle)] == needle:
                out.append(self.MERGED)
                i += len(needle)
            else:
                out.append(ids[i])
                i += 1
        return out

    def decode(self, ids, errors='replace'):
        text = []
        for value in ids:
            text.append('. The ' if value == self.MERGED else bytes([value]).decode('utf-8', errors))
        return ''.join(text)


def test_filler_span_handles_merged_the_tokens():
    tok = MergeTokenizer()
    passage = 'alpha is a young beta. The beta is a gamma. The gamma is in the animal group.'
    span = probe.filler_span(tok, passage)
    assert span is not None
    _start, _length, token_ids, decoded = span
    assert token_ids == [MergeTokenizer.MERGED]
    assert decoded.strip().strip('.,;:!?').strip().casefold() == 'the'


def test_token_evidence_records_donor_ids_from_donor_prompt():
    tok = CharTokenizer()
    passage = 'alpha is a young beta. The beta is a gamma. The gamma is in the animal group.'
    evidence = probe.token_evidence(tok, (passage, 'alpha', 'gamma', 'animal', 'plant'))
    assert tok.decode(evidence['recipient_ids']).strip() == 'alpha'
    assert tok.decode(evidence['donor_ids']).strip() == 'gamma'


FROZEN_TOKENIZER_FIXTURE = ROOT / 'tests/fixtures/mentra-frozen-tokenizer.json'
FROZEN_TOKENIZER_SHA256 = 'fd7a416bbdeec0f48daf3fcd79182ee066c92808ff92535737dd078c3dd8c534'


def test_fast_query_span_matches_brute_force_reference():
    from mentra.tokenization.bpe import ByteBPE

    tok = ByteBPE.load(FROZEN_TOKENIZER_FIXTURE)

    def slow(tok, passage, subject, group):
        ids = tok.encode(f'{passage} Is {subject} in the {group} group?')
        suffix = f'in the {group} group?'
        for end in range(len(ids), 0, -1):
            if tok.decode(ids[end:], errors='replace').strip() != suffix:
                continue
            for start in range(max(0, end - 8), end):
                if tok.decode(ids[start:end], errors='replace').strip() == subject:
                    return start + 1, end - start
        return None

    cases = (
        ('alpha is a young hen. The hen is a bird. The bird is in the animal group.',
         'alpha', 'animal'),
        ('brother is a young sheep. The sheep is a mammal. The mammal is in the plant group.',
         'brother', 'plant'),
        ('fip is a young duck. The duck is a bird. The bird is in the artifact group.',
         'fip', 'artifact'),
    )
    for passage, subject, group in cases:
        assert probe.query_span(tok, passage, subject, group) == slow(tok, passage, subject, group)


def test_real_tokenizer_discovers_aligned_filler_spans():
    assert FROZEN_TOKENIZER_FIXTURE.is_file(), 'committed frozen tokenizer fixture is missing'
    digest = hashlib.sha256(FROZEN_TOKENIZER_FIXTURE.read_bytes()).hexdigest()
    assert digest == FROZEN_TOKENIZER_SHA256, 'frozen tokenizer fixture hash changed'
    live = ROOT / 'runs/fresh-academy-v2/tokenizer.json'
    if live.is_file():
        assert hashlib.sha256(live.read_bytes()).hexdigest() == digest, \
            'live tokenizer drifted from the pinned fixture'
    from mentra.tokenization.bpe import ByteBPE

    tok = ByteBPE.load(FROZEN_TOKENIZER_FIXTURE)
    passage1 = 'alpha is a young hen. The hen is a bird. The bird is in the animal group.'
    passage2 = 'beta is a young sheep. The sheep is a mammal. The mammal is in the plant group.'
    first = probe.filler_span(tok, passage1)
    second = probe.filler_span(tok, passage2)
    assert first is not None and second is not None
    assert probe.aligned_fillers(first, second)
    for span in (first, second):
        _start, _length, token_ids, decoded = span
        assert tok.decode(token_ids) == decoded
        assert all(0 < value < tok.vocab_size for value in token_ids)
        assert decoded.strip().strip('.,;:!?').strip().casefold() == 'the'


def test_aligned_fillers_requires_equal_lengths_and_the_normalisation():
    recipient = (5, 1, [336], '. The ')
    assert probe.aligned_fillers(recipient, (8, 1, [336], ' The '))
    assert not probe.aligned_fillers(recipient, (8, 2, [336, 1], '. The '))
    assert not probe.aligned_fillers(recipient, None)
    assert not probe.aligned_fillers(recipient, (8, 1, [336], '. That '))


def test_measure_counts_and_skips_misaligned_filler_pairs(monkeypatch):
    tok = CharTokenizer()
    passage1 = 'alpha is a young beta. The beta is a gamma. The gamma is in the animal group.'
    passage2 = 'delta is a young beta. The beta is a mango. The mango is in the plant group.'
    passage3 = 'piper is a young beta. The beta is a mango. The mango is in the artifact group.'
    case1 = (passage1, 'alpha', 'gamma', 'animal', 'plant')
    case2 = (passage2, 'delta', 'mango', 'plant', 'animal')
    case3 = (passage3, 'piper', 'mango', 'artifact', 'animal')
    monkeypatch.setattr(probe, 'filler_span', lambda _tok, text: (
        (5, 2, [1, 2], '. The ') if text == passage3 else (5, 1, [1], '. The ')))
    monkeypatch.setattr(probe, '_capture', lambda *args, **kwargs: None)
    monkeypatch.setattr(probe, '_generate', lambda *args, **kwargs: 'yes.')
    counts = probe._measure(object(), tok, [case1, case2, case3], 0, 'unrelated_position')
    assert counts['misaligned_filler'] == 1
    assert counts['N_valid'] == 2


def test_adjudicate_treats_zero_sham_flips_as_a_passing_control():
    layers = {'0': {'N_valid': 100, 'flip_rate': 0.25}}
    controls = {'0': {'sham': 0.0, 'unrelated_position': 0.0, 'shuffle': 0.0}}
    entity = {'0': {'rate': 1.0, 'total': 25}}
    decision = probe.adjudicate(layers, controls, entity)
    assert decision['controls_ok'] is True
    assert decision['verdict'] == 'SUPPORTS_COORDINATION_READOUT'


def test_adjudicate_distinguishes_negative_inconclusive_and_invalid():
    layers = {'0': {'N_valid': 100, 'flip_rate': 0.05}}
    controls = {'0': {'sham': 0.0, 'unrelated_position': 0.0, 'shuffle': 0.0}}
    entity = {'0': {'rate': 1.0, 'total': 25}}
    assert probe.adjudicate(layers, controls, entity)['verdict'] == 'NO_USABLE_RELATION_IN_TESTED_PATHWAY'
    layers['0']['flip_rate'] = 0.15
    assert probe.adjudicate(layers, controls, entity)['reason'] == 'between_bands'
    assert probe.adjudicate({}, controls, entity)['reason'] == 'insufficient_valid_pairs'
    controls['0']['sham'] = 0.20
    assert probe.adjudicate(layers, controls, entity)['verdict'] == 'INSTRUMENT_INVALID'


def test_entity_control_only_needs_one_valid_layer_but_a_real_denominator():
    layers = {'0': {'N_valid': 100, 'flip_rate': 0.25}, '1': {'N_valid': 100, 'flip_rate': 0.25}}
    controls = {k: {'sham': 0.0, 'unrelated_position': 0.0, 'shuffle': 0.0} for k in layers}
    entity = {'0': {'rate': 0.95, 'total': 25}, '1': {'rate': 0.0, 'total': 25}}
    assert probe.adjudicate(layers, controls, entity)['verdict'] == 'SUPPORTS_COORDINATION_READOUT'
    entity = {'0': {'rate': 1.0, 'total': 2}, '1': {'rate': 0.0, 'total': 25}}
    decision = probe.adjudicate(layers, controls, entity)
    assert decision['verdict'] == 'INSTRUMENT_INVALID'
    assert decision['reason'] == 'entity_control_failed'


def test_entity_control_uses_valid_matched_role_examples():
    recipient, donor = probe.entity_case('alpha', 'beta', 'gamma')
    assert recipient == 'The alpha chased the gamma. Who chased the gamma?\n'
    assert donor == 'The beta chased the gamma. Who chased the gamma?\n'
    assert probe.parse_entity('The alpha.') == 'alpha'
    assert probe.parse_entity('The beta.') == 'beta'
