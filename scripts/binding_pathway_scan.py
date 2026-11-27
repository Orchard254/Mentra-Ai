"""Read-only causal pathway scan over token roles and layers.

Preregistered in research/BINDING_PATHWAY_SCAN_PLAN.md. No training, no promotion.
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
from binding_activation_probe import (_capture, _generate, _token_lengths, encode_cached,
                                      parse_yesno, query_span)

SEED = 27182
PAIRS = 60
MIN_VALID = 40
CANDIDATE_BAR = 0.20
NO_TRANSFER_BAR = 0.10
SHAM_BAR = 0.05
UNRELATED_BAR = 0.10
LAYERS = (0, 1, 2, 3)
ROLES = ('passage_subject', 'category_b', 'category_c', 'passage_superfamily',
         'query_subject', 'query_group', 'final_prompt_token')
_TRIPLE = re.compile(r'^(?P<a>[a-z]+) is a young (?P<b>[a-z]+)\. The (?P=b) is a (?P<c>[a-z]+)\. '
                     r'The (?P=c) (?:is in|belongs to|is a member of) the (?P<s>[a-z]+) group\.')
_QUERY = re.compile(r' Is (?P<qa>[a-z]+) in the (?P<q>[a-z]+) group\?$')


def build_pairs(limit: int) -> list[dict]:
    grouped: dict[tuple[str, str], dict] = defaultdict(dict)
    for row in build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', SEED, 3000):
        first, answer = row['text'].split('\n')
        query = _QUERY.search(first)
        triple = _TRIPLE.search(first)
        if query is None or triple is None:
            continue
        passage = first[:query.start()]
        key = (passage, triple['a'])
        grouped[key][query['q']] = {
            'passage': passage, 'a': triple['a'], 'b': triple['b'], 'c': triple['c'],
            's': triple['s'], 'q': query['q'], 'qa': query['qa'],
            'answer': answer.strip().rstrip('.'),
        }
    pairs = []
    for value in grouped.values():
        yes = [v for v in value.values() if v['answer'] == 'yes']
        no = [v for v in value.values() if v['answer'] == 'no']
        if yes and no:
            pairs.append({'donor': yes[0], 'recipient': no[0]})
    return pairs[:limit]


def prompt(item: dict) -> str:
    return f"{item['passage']} Is {item['qa']} in the {item['q']} group?\n"


def overlap_span(tok, text: str, target: str, last: bool = False) -> tuple[int, int] | None:
    """Token indices overlapping the target's byte range, without requiring an exact decode.

    ByteBPE merges neighbouring words into one token, so an exact-decode span can lose
    the passage subject. The patched span is still the exact overlapping token range.
    """
    ids = encode_cached(tok, text)
    text_bytes = text.encode('utf-8')
    target_bytes = target.encode('utf-8')
    offset = text_bytes.rfind(target_bytes) if last else text_bytes.find(target_bytes)
    if offset < 0:
        return None
    lengths = _token_lengths(tok, ids)
    token_lengths = [lengths[value] for value in ids]
    if sum(token_lengths) != len(text_bytes):
        return None
    position = 0
    start = end = None
    for index, length in enumerate(token_lengths):
        next_position = position + length
        if start is None and next_position > offset:
            start = index
        if next_position >= offset + len(target_bytes):
            end = index + 1
            break
        position = next_position
    if start is None or end is None or end <= start:
        return None
    return start + 1, end - start  # BOS offset


def role_span(tok, item: dict, role: str) -> tuple[int, int] | None:
    text = prompt(item)
    if role == 'passage_subject':
        return overlap_span(tok, item['passage'], item['a'], last=False)
    if role == 'category_b':
        return overlap_span(tok, item['passage'], item['b'], last=False)
    if role == 'category_c':
        return overlap_span(tok, item['passage'], item['c'], last=False)
    if role == 'passage_superfamily':
        return overlap_span(tok, item['passage'], item['s'], last=False)
    if role == 'query_subject':
        return query_span(tok, item['passage'], item['qa'], item['q'])
    if role == 'query_group':
        return overlap_span(tok, text, item['q'], last=True)
    if role == 'final_prompt_token':
        # Other spans carry a BOS offset; encode_cached excludes BOS, so the last
        # prompt token sits at index len(ids) in the BOS-prefixed generation sequence.
        return len(encode_cached(tok, text)), 1
    raise ValueError(role)


def positions(span: tuple[int, int]) -> list[int]:
    return list(range(span[0], span[0] + span[1]))


def measure(model, tok, pairs, layer: int, role: str, mode: str, unrelated_index: int = 1) -> dict:
    counts = dict(flips=0, N_valid=0, baseline_correct=0, baseline_incorrect=0,
                  malformed_base=0, malformed_patched=0, skipped_alignment=0)
    for index, pair in enumerate(pairs):
        d, r = pair['donor'], pair['recipient']
        d_span, r_span = role_span(tok, d, role), role_span(tok, r, role)
        if d_span is None or r_span is None or d_span[1] != r_span[1]:
            counts['skipped_alignment'] += 1
            continue
        d_prompt, r_prompt = prompt(d), prompt(r)
        if mode == 'unrelated':
            # Source-specific control: a 'no'-answer donor from a different passage,
            # matching the validated positive-control investigation.
            other = pairs[(index + unrelated_index) % len(pairs)]['recipient']
            source, source_span = other, role_span(tok, other, role)
        else:
            source, source_span = d, d_span
        if source_span is None or source_span[1] != r_span[1]:
            counts['skipped_alignment'] += 1
            continue
        donor = _capture(model, torch.tensor([[1, *encode_cached(tok, prompt(source))]],
                                             dtype=torch.long), layer, positions(source_span))
        if mode == 'sham':
            donor = _capture(model, torch.tensor([[1, *encode_cached(tok, r_prompt)]],
                                                 dtype=torch.long), layer, positions(r_span))
        base = parse_yesno(_generate(model, tok, r_prompt))
        if base == 'malformed':
            counts['malformed_base'] += 1
            continue
        if base != 'no':
            counts['baseline_incorrect'] += 1
            continue
        counts['baseline_correct'] += 1
        counts['N_valid'] += 1
        patched = parse_yesno(_generate(model, tok, r_prompt,
                                        patch=(layer, positions(r_span), donor)))
        if patched == 'malformed':
            counts['malformed_patched'] += 1
        elif patched == 'yes':
            counts['flips'] += 1
    counts['rate'] = round(counts['flips'] / counts['N_valid'], 4) if counts['N_valid'] else None
    return counts


def classify(primary: dict, sham: dict, unrelated: dict) -> str:
    if primary['N_valid'] < MIN_VALID or primary['rate'] is None:
        return 'insufficient_valid_pairs'
    if sham['rate'] is None or sham['rate'] > SHAM_BAR:
        return 'instrument_invalid'
    if unrelated['rate'] is None or unrelated['rate'] > UNRELATED_BAR:
        return 'instrument_invalid'
    if primary['rate'] >= CANDIDATE_BAR:
        return 'candidate_causal_position'
    if primary['rate'] <= NO_TRANSFER_BAR:
        return 'no_detectable_transfer'
    return 'inconclusive'


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    # The query-group superfamilies tokenize to different lengths in this generator, so
    # that role is expected to be insufficient under the preregistered equal-length rule;
    # all other roles use the same 60 pairs.
    pairs = build_pairs(PAIRS)
    print(f'pairs={len(pairs)}')

    result = {'schema': 'binding-pathway-scan-v1', 'accepted_weights': ledger['weights_sha256'],
              'roles': {}}
    for layer in LAYERS:
        for role in ROLES:
            primary = measure(model, tok, pairs, layer, role, 'data')
            sham = measure(model, tok, pairs, layer, role, 'sham')
            unrelated = measure(model, tok, pairs, layer, role, 'unrelated')
            verdict = classify(primary, sham, unrelated)
            result['roles'][f'L{layer}:{role}'] = {
                'primary': primary, 'sham_rate': sham['rate'],
                'unrelated_rate': unrelated['rate'], 'verdict': verdict}
            print(f'L{layer} {role:20s} flips={primary["flips"]}/{primary["N_valid"]} '
                  f'rate={primary["rate"]} sham={sham["rate"]} unrelated={unrelated["rate"]} '
                  f'{verdict}')
    candidates = [k for k, v in result['roles'].items()
                  if v['verdict'] == 'candidate_causal_position']
    result['candidates'] = candidates
    out = ROOT / 'output/binding-pathway-scan'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f'candidates={candidates}')


if __name__ == '__main__':
    main()
