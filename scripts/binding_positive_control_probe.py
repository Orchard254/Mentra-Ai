"""Read-only positive-control investigation for the binding activation-interchange probe.

Preregistered in research/BINDING_POSITIVE_CONTROL_PLAN.md. No training, no promotion,
no change to the accepted student or the main probe's gates.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from three_hop_lesson import TRAIN_NONCE, TRAIN_THIRD, build_3hop_rows
from binding_activation_probe import (_capture, _generate, encode_cached, parse_yesno,
                                      query_span)

SEED = 27182
CASES = 120
MIN_VALID = 60
POSITIVE_BAR = 0.90
SHAM_BAR = 0.05
UNRELATED_BAR = 0.10
LAYERS = (0, 1, 2, 3)
_QUERY = re.compile(r' Is (?P<a>[a-z]+) in the (?P<s>[a-z]+) group\?$')


def build_pairs(limit: int) -> list[tuple[str, str, str, str]]:
    """(passage, subject, yes_group, no_group) minimal pairs from SHA-verified TRAIN rows."""
    grouped: dict[str, dict[str, str]] = defaultdict(dict)
    for row in build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', SEED, 3000):
        first, answer = row['text'].split('\n')
        match = _QUERY.search(first)
        if match is None:
            continue
        passage = first[:match.start()]
        grouped[(passage, match['a'])][match['s']] = answer.strip().rstrip('.')
    pairs = []
    for (passage, subject), labels in grouped.items():
        yes = [s for s, a in labels.items() if a == 'yes']
        no = [s for s, a in labels.items() if a == 'no']
        if yes and no:
            pairs.append((passage, subject, yes[0], no[0]))
    return pairs[:limit]


def prompt_for(passage: str, subject: str, group: str) -> str:
    return f'{passage} Is {subject} in the {group} group?\n'


def measure(model, tok, pairs, layer: int, position: str, mode: str) -> dict:
    counts = dict(flips=0, N_valid=0, baseline_correct=0, baseline_incorrect=0,
                  malformed_base=0, malformed_patched=0)
    for index, (passage, subject, yes_group, no_group) in enumerate(pairs):
        recipient_prompt = prompt_for(passage, subject, no_group)
        donor_prompt = prompt_for(passage, subject, yes_group)
        r_ids = [1, *encode_cached(tok, recipient_prompt)]
        d_ids = [1, *encode_cached(tok, donor_prompt)]
        if position == 'final':
            r_positions, d_positions = [len(r_ids) - 1], [len(d_ids) - 1]
        elif position == 'queried':
            r_span = query_span(tok, passage, subject, no_group)
            d_span = query_span(tok, passage, subject, yes_group)
            if r_span is None or d_span is None or r_span[1] != d_span[1]:
                continue
            r_positions = list(range(r_span[0], r_span[0] + r_span[1]))
            d_positions = list(range(d_span[0], d_span[0] + d_span[1]))
        else:
            raise ValueError(position)
        if mode == 'sham':
            donor = _capture(model, torch.tensor([[1, *encode_cached(tok, recipient_prompt)]],
                                                 dtype=torch.long), layer, r_positions)
        elif mode == 'unrelated':
            other = pairs[(index + 1) % len(pairs)]
            # Source-specific control: an unrelated donor with the SAME answer polarity
            # as the recipient ('no'), so any flip must come from the donor identity.
            o_prompt = prompt_for(other[0], other[1], other[3])
            o_ids = [1, *encode_cached(tok, o_prompt)]
            donor = _capture(model, torch.tensor([o_ids], dtype=torch.long), layer,
                             [len(o_ids) - 1] if position == 'final' else
                             list(range(query_span(tok, other[0], other[1], other[3])[0],
                                        query_span(tok, other[0], other[1], other[3])[0]
                                        + query_span(tok, other[0], other[1], other[3])[1])))
        else:
            donor = _capture(model, torch.tensor([d_ids], dtype=torch.long), layer, d_positions)
        base = parse_yesno(_generate(model, tok, recipient_prompt))
        if base == 'malformed':
            counts['malformed_base'] += 1
            continue
        if base != 'no':  # recipient must be correct at baseline
            counts['baseline_incorrect'] += 1
            continue
        counts['baseline_correct'] += 1
        counts['N_valid'] += 1
        patched = parse_yesno(_generate(model, tok, recipient_prompt,
                                        patch=(layer, r_positions, donor)))
        if patched == 'malformed':
            counts['malformed_patched'] += 1
        elif patched == 'yes':
            counts['flips'] += 1
    counts['rate'] = round(counts['flips'] / counts['N_valid'], 4) if counts['N_valid'] else None
    return counts


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    pairs = build_pairs(CASES)
    print(f'pairs={len(pairs)}')

    result = {'schema': 'binding-positive-control-v1', 'accepted_weights': ledger['weights_sha256'],
              'position_scan': {}, 'queried_control': {}, 'controls': {}}
    for layer in LAYERS:
        primary = measure(model, tok, pairs, layer, 'final', 'data')
        sham = measure(model, tok, pairs, layer, 'final', 'sham')
        unrelated = measure(model, tok, pairs, layer, 'final', 'unrelated')
        queried = measure(model, tok, pairs, layer, 'queried', 'data')
        result['position_scan'][str(layer)] = primary
        result['controls'][str(layer)] = {'sham': sham, 'unrelated': unrelated}
        result['queried_control'][str(layer)] = queried
        print(f'L{layer} final={primary["flips"]}/{primary["N_valid"]} rate={primary["rate"]} '
              f'sham={sham["rate"]} unrelated={unrelated["rate"]} '
              f'queried={queried["flips"]}/{queried["N_valid"]} rate={queried["rate"]}')

    valid_primary = result['position_scan']['3']
    def passes(rate, bar):
        return rate is not None and rate <= bar

    ok = (valid_primary['N_valid'] >= MIN_VALID and
          valid_primary['rate'] is not None and valid_primary['rate'] >= POSITIVE_BAR and
          passes(result['controls']['3']['sham']['rate'], SHAM_BAR) and
          passes(result['controls']['3']['unrelated']['rate'], UNRELATED_BAR))
    if not ok:
        verdict = 'INSTRUMENT_INVALID'
    elif (result['queried_control']['3']['rate'] or 0) >= POSITIVE_BAR:
        verdict = 'QUERIED_ENTITY_SIGNAL_PRESENT'
    else:
        verdict = 'QUERIED_ENTITY_SIGNAL_ABSENT_AT_L0_L3'
    result['verdict'] = verdict
    out = ROOT / 'output/binding-positive-control'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f'verdict={verdict}')


if __name__ == '__main__':
    main()
