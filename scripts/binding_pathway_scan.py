"""Read-only causal pathway scan over token roles and layers.

Preregistered in research/BINDING_PATHWAY_SCAN_PLAN.md (with Amendment 1 recorded there).
No training, no promotion, no change to the accepted student. The full scan is NOT run here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from mentra.modeling.language import LanguageConfig, LanguageModel
from three_hop_lesson import TRAIN_NONCE, TRAIN_THIRD, build_3hop_rows
import binding_exposure_audit as audit
from binding_activation_probe import (_capture, _generate, _token_lengths, encode_cached,
                                      parse_yesno)

EXPECTED_WEIGHTS_SHA256 = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
SEED = 27182
PAIRS = 60
MIN_VALID = 40
MIN_CONTROL_VALID = 40
CANDIDATE_BAR = 0.20
NO_TRANSFER_BAR = 0.10
SHAM_BAR = 0.05
UNRELATED_BAR = 0.10
CONTRAST_TOLERANCE = 1e-6  # max-abs activation difference required at an intervention position
MIN_PREFLIGHT_SAMPLES = 3  # of the 5 sampled pairs per role/layer
LAYERS = (0, 1, 2, 3)

# (role, target field, occurrence index). Occurrence 0 = first in the full prompt,
# -1 = last. Roles distinguish repeated category mentions explicitly.
ROLE_TARGETS = (
    ('passage_subject', 'a', 0),
    ('category_b_introduction', 'b', 0),
    ('category_b_relation_subject', 'b', 1),
    ('category_c_relation_object', 'c', 0),
    ('category_c_third_fact_subject', 'c', 1),
    ('passage_superfamily', 's', 0),
    ('query_subject', 'a', -1),
    ('query_group', 'q', -1),
)
ROLES = tuple(name for name, _field, _occ in ROLE_TARGETS) + ('final_prompt_token',)
# Pair construction requires equal spans only at passage roles; query-side roles are
# answer-side controls and are reported unavailable when their spans cannot be aligned.
TRANSFER_ROLES = ('passage_subject', 'category_b_introduction', 'category_b_relation_subject',
                  'category_c_relation_object', 'category_c_third_fact_subject',
                  'passage_superfamily')
_TRIPLE = re.compile(r'^(?P<a>[a-z]+) is a young (?P<b>[a-z]+)\. The (?P=b) is a (?P<c>[a-z]+)\. '
                     r'The (?P=c) (?:is in|belongs to|is a member of) the (?P<s>[a-z]+) group\.')
_QUERY = re.compile(r' Is (?P<qa>[a-z]+) in the (?P<q>[a-z]+) group\?$')


def verify_provenance() -> dict:
    """Abort unless the pinned accepted checkpoint and exposure receipts agree."""
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    if ledger['weights_sha256'] != EXPECTED_WEIGHTS_SHA256:
        raise AssertionError('ledger weights do not match the preregistered accepted student')
    path = Path(ledger['checkpoint'])
    if not path.is_absolute():
        path = ROOT / path
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if file_sha != ledger['checkpoint_sha256']:
        raise AssertionError('checkpoint file SHA does not match the ledger')
    state = load(path, expected_sha256=ledger['checkpoint_sha256'])
    loaded_sha = weights_digest(restore_model(state))
    if loaded_sha != EXPECTED_WEIGHTS_SHA256:
        raise AssertionError('loaded weights do not match the preregistered accepted student')
    exposure = audit.build_exposure()
    return {'ledger': ledger, 'state': state, 'file_sha256': file_sha,
            'loaded_weights_sha256': loaded_sha, 'exposure': exposure,
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def build_pairs(limit: int, receipts: dict[str, str], tok) -> list[dict]:
    """Receipt-verified pairs with DIFFERENT subject/chain contexts and opposite answers.

    Donor: a true chain to superfamily S, queried about S -> 'yes'.
    Recipient: a DIFFERENT subject/chain (also leading to S in this generator), queried
    about a DIFFERENT superfamily -> 'no'. Both query groups are never equal (`build_pairs`
    rejects equal query groups), and no receipt-verified three-hop `yes` row queries anything
    but `animal`, so `S` is `animal` in practice. The causal contrast lies in the passage
    roles; query-side roles are answer-side controls (Amendment 2 in the preregistration).
    """
    yes_rows, no_rows = [], []
    for row in build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', SEED, 3000):
        if receipts.get(row['id']) != row['sha256']:
            continue  # not part of the accepted student's verified TRAIN exposure
        first, answer = row['text'].split('\n')
        query, triple = _QUERY.search(first), _TRIPLE.search(first)
        if query is None or triple is None or query['qa'] != triple['a']:
            continue
        yes = answer.strip().rstrip('.') == 'yes'
        if yes != (query['q'] == triple['s']):
            continue
        item = {'passage': first[:query.start()], 'a': triple['a'], 'b': triple['b'],
                'c': triple['c'], 's': triple['s'], 'q': query['q'], 'qa': query['qa'],
                'answer': 'yes' if yes else 'no', 'id': row['id'], 'sha256': row['sha256']}
        (yes_rows if yes else no_rows).append(item)

    def key(item):
        # Query superfamilies necessarily differ between yes/no rows, so bucket by
        # subject/category lengths only; the answer contrast comes from the answer field.
        return (len(tok.encode(item['a'])), len(tok.encode(item['b'])),
                len(tok.encode(item['c'])))

    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for item in no_rows:
        buckets[key(item)].append(item)

    pairs = []
    for donor in yes_rows:
        tried = 0
        for recipient in buckets.get(key(donor), ()):
            if tried >= 12:
                break
            if recipient['passage'] == donor['passage'] or recipient['a'] == donor['a']:
                continue
            if recipient['q'] == donor['q'] or recipient['answer'] != 'no':
                continue
            if len(tok.encode(recipient['q'])) != len(tok.encode(donor['q'])):
                continue
            tried += 1
            aligned = True
            for role in TRANSFER_ROLES:
                d_span = role_span(tok, donor, role)
                r_span = role_span(tok, recipient, role)
                if d_span is None or r_span is None or d_span[1] != r_span[1]:
                    aligned = False
                    break
            if not aligned:
                continue
            pairs.append({'donor': donor, 'recipient': recipient})
            if len(pairs) >= limit:
                return pairs
    raise AssertionError(f'need at least {limit} contrasting receipt-verified pairs')


def prompt(item: dict) -> str:
    return f"{item['passage']} Is {item['qa']} in the {item['q']} group?\n"


def overlap_span(tok, text: str, target: str, occurrence: int = 0) -> tuple[int, int] | None:
    """Token span overlapping one occurrence of `target` in the EXACT model input."""
    ids = encode_cached(tok, text)
    text_bytes = text.encode('utf-8')
    needle = target.encode('utf-8')
    offsets, cursor = [], 0
    while True:
        offset = text_bytes.find(needle, cursor)
        if offset < 0:
            break
        before = text_bytes[offset - 1] if offset > 0 else 32
        after = text_bytes[offset + len(needle)] if offset + len(needle) < len(text_bytes) else 32
        if not (chr(before).isalnum() or chr(after).isalnum()):  # whole lexical token only
            offsets.append(offset)
        cursor = offset + 1
    if not offsets:
        return None
    offset = offsets[occurrence]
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
        if next_position >= offset + len(needle):
            end = index + 1
            break
        position = next_position
    if start is None or end is None or end <= start:
        return None
    return start + 1, end - start  # BOS offset, as in generation input


def role_span(tok, item: dict, role: str) -> tuple[int, int] | None:
    """All spans are computed against the exact prompt passed to _generate()."""
    text = prompt(item)
    if role == 'final_prompt_token':
        return len(encode_cached(tok, text)), 1  # BOS-prefixed index of trailing newline
    for name, field, occurrence in ROLE_TARGETS:
        if role == name:
            return overlap_span(tok, text, item[field], occurrence)
    raise ValueError(role)


def positions(span: tuple[int, int]) -> list[int]:
    return list(range(span[0], span[0] + span[1]))


def classify(primary: dict, sham: dict, unrelated: dict) -> str:
    """Undersized controls can never classify a role/layer."""
    for counter in (primary, sham, unrelated):
        if counter['N_valid'] < MIN_CONTROL_VALID or counter['rate'] is None:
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


def measure(model, tok, pairs, layer: int, role: str, mode: str,
            baseline_cache: dict[str, str]) -> dict:
    counts = dict(flips=0, N_valid=0, baseline_correct=0, baseline_incorrect=0,
                  malformed_base=0, malformed_patched=0, skipped_alignment=0,
                  no_contrast_skipped=0)
    for index, pair in enumerate(pairs):
        d, r = pair['donor'], pair['recipient']
        d_span, r_span = role_span(tok, d, role), role_span(tok, r, role)
        if d_span is None or r_span is None or d_span[1] != r_span[1]:
            counts['skipped_alignment'] += 1
            continue
        r_prompt = prompt(r)
        if mode == 'unrelated':
            other = pairs[(index + 1) % len(pairs)]['recipient']
            if other['passage'] == r['passage']:
                counts['skipped_alignment'] += 1
                continue
            source_span = role_span(tok, other, role)
            if source_span is None or source_span[1] != r_span[1]:
                counts['skipped_alignment'] += 1
                continue
            donor = _capture(model, torch.tensor([[1, *encode_cached(tok, prompt(other))]],
                                                 dtype=torch.long), layer, positions(source_span))
        elif mode == 'sham':
            # No donor capture: patch the recipient's own activation at its own positions.
            donor = _capture(model, torch.tensor([[1, *encode_cached(tok, r_prompt)]],
                                                 dtype=torch.long), layer, positions(r_span))
        else:
            donor = _capture(model, torch.tensor([[1, *encode_cached(tok, prompt(d))]],
                                                 dtype=torch.long), layer, positions(d_span))
        if mode != 'sham':
            recipient_activation = _capture(
                model, torch.tensor([[1, *encode_cached(tok, r_prompt)]], dtype=torch.long),
                layer, positions(r_span))
            if float((donor - recipient_activation).abs().max()) <= CONTRAST_TOLERANCE:
                counts['no_contrast_skipped'] += 1
                continue
        if r_prompt not in baseline_cache:
            baseline_cache[r_prompt] = parse_yesno(_generate(model, tok, r_prompt))
        base = baseline_cache[r_prompt]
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


def write_artifact(result: dict, name: str = 'result.json') -> Path:
    """Unique, immutable, atomic result directory; refuses to overwrite evidence."""
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/binding-pathway-scan' / f'{stamp}-{uuid.uuid4().hex[:12]}'
    out.mkdir(parents=True, exist_ok=False)
    target = out / name
    temporary = out / f'{name}.tmp'
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, target)
    return target


def write_result(result: dict) -> Path:
    return write_artifact(result, 'result.json')


def gate_contrast(contrasts: dict) -> bool:
    """Enforced pre-execution gate; abort on insufficient or absent contrast."""
    failures = []
    for layer in LAYERS:
        for role in ROLES:
            key = f'L{layer}:{role}'
            entry = contrasts[key]
            required = role in TRANSFER_ROLES
            insufficient = entry['samples'] < MIN_PREFLIGHT_SAMPLES
            if insufficient and required:
                failures.append(f'{key}: only {entry["samples"]} preflight samples '
                                f'(need {MIN_PREFLIGHT_SAMPLES})')
            elif not entry['contrast_at_samples'] and entry['samples'] >= MIN_PREFLIGHT_SAMPLES:
                failures.append(f'{key}: min_abs_diff={entry["min_abs_diff"]} '
                                f'<= tolerance {CONTRAST_TOLERANCE}')
    if failures:
        raise AssertionError('preflight contrast gate failed: ' + '; '.join(failures))
    return True


def abort_on_gate_failure(contrasts: dict) -> bool:
    """Run the gate; on failure write a unique diagnostic before aborting."""
    try:
        gate_contrast(contrasts)
    except AssertionError as exc:
        diagnostic = {'schema': 'binding-pathway-preflight-gate-v1', 'verdict': 'ABORTED',
                      'reason': str(exc), 'contrast_tolerance': CONTRAST_TOLERANCE,
                      'min_preflight_samples': MIN_PREFLIGHT_SAMPLES,
                      'preflight_contrast': contrasts}
        path = write_artifact(diagnostic, 'preflight-gate.json')
        print(f'preflight gate failed; diagnostic={path}', flush=True)
        raise
    return True


def execute_scan(model, tok, pairs, contrasts, result: dict) -> dict:
    """Gated scan loop; no model evaluation happens if the preflight gate fails."""
    gate_contrast(contrasts)
    baseline_cache: dict[str, str] = {}
    total = len(LAYERS) * len(ROLES)
    done = 0
    for layer in LAYERS:
        for role in ROLES:
            primary = measure(model, tok, pairs, layer, role, 'data', baseline_cache)
            sham = measure(model, tok, pairs, layer, role, 'sham', baseline_cache)
            unrelated = measure(model, tok, pairs, layer, role, 'unrelated', baseline_cache)
            verdict = classify(primary, sham, unrelated)
            result['roles'][f'L{layer}:{role}'] = {
                'primary': primary, 'sham': sham, 'unrelated': unrelated, 'verdict': verdict}
            done += 1
            print(f'[{done}/{total}] L{layer} {role} flips={primary["flips"]}/'
                  f'{primary["N_valid"]} rate={primary["rate"]} sham_n={sham["N_valid"]} '
                  f'unrelated_n={unrelated["N_valid"]} {verdict}', flush=True)
    result['candidates'] = [k for k, v in result['roles'].items()
                            if v['verdict'] == 'candidate_causal_position']
    return result


def preflight_contrast(model, tok, pairs, samples: int = 5) -> dict:
    """Compare actual donor/recipient activations at every proposed role and layer."""
    report = {}
    for layer in LAYERS:
        for role in ROLES:
            differences = []
            for pair in pairs[:samples]:
                d_span, r_span = role_span(tok, pair['donor'], role), role_span(tok, pair['recipient'], role)
                if d_span is None or r_span is None or d_span[1] != r_span[1]:
                    continue
                donor = _capture(model, torch.tensor([[1, *encode_cached(tok, prompt(pair['donor']))]],
                                                     dtype=torch.long), layer, positions(d_span))
                recipient = _capture(model, torch.tensor([[1, *encode_cached(tok, prompt(pair['recipient']))]],
                                                         dtype=torch.long), layer, positions(r_span))
                differences.append(float((donor - recipient).abs().max()))
            report[f'L{layer}:{role}'] = {
                'samples': len(differences),
                'min_abs_diff': min(differences) if differences else None,
                'max_abs_diff': max(differences) if differences else None,
                'contrast_at_samples': bool(differences) and min(differences) > CONTRAST_TOLERANCE,
            }
            print(f'preflight L{layer} {role} n={len(differences)} '
                  f'min_diff={report[f"L{layer}:{role}"]["min_abs_diff"]}', flush=True)
    return report


def benchmark_seconds_per_generation(model, tok, pairs, samples: int = 5) -> float:
    started = time.time()
    for pair in pairs[:samples]:
        _generate(model, tok, prompt(pair['recipient']))
    return (time.time() - started) / max(1, min(samples, len(pairs)))


def main() -> None:
    provenance = verify_provenance()
    tok = tokenizer_from_state(provenance['state'])
    model = LanguageModel(LanguageConfig(**provenance['state']['config']))
    model.load_state_dict(provenance['state']['model'], strict=True)
    model.eval()
    pairs = build_pairs(PAIRS, provenance['exposure']['receipts'], tok)
    print(f'pairs={len(pairs)} weights={provenance["loaded_weights_sha256"]}', flush=True)
    seconds = benchmark_seconds_per_generation(model, tok, pairs)
    estimate = len(LAYERS) * len(ROLES) * 3 * PAIRS * 2 * seconds
    print(f'preflight roles={len(ROLES)} layers={len(LAYERS)} modes=3 pairs={PAIRS} '
          f'measured_seconds_per_generation={round(seconds, 4)} '
          f'estimated_seconds={round(estimate)}', flush=True)
    contrasts = preflight_contrast(model, tok, pairs)
    result = {
        'schema': 'binding-pathway-scan-v1',
        'provenance': {k: v for k, v in provenance.items() if k not in ('state', 'exposure')},
        'exposure_sha256': provenance['exposure']['exposure_sha256'],
        'seed': SEED, 'contrast_tolerance': CONTRAST_TOLERANCE,
        'min_preflight_samples': MIN_PREFLIGHT_SAMPLES,
        'preflight_contrast': contrasts, 'roles': {},
    }
    abort_on_gate_failure(contrasts)
    result = execute_scan(model, tok, pairs, contrasts, result)
    print(f'result={write_result(result)} candidates={result["candidates"]}', flush=True)


if __name__ == '__main__':
    main()
