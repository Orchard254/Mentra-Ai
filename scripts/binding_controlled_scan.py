"""Controlled same-query subject-to-chain activation scan (read-only).

Preregistered in research/BINDING_CONTROLLED_SCAN_PLAN.md. Reuses the gated measurement
machinery of binding_pathway_scan.py with a new, preregistered causal contrast.
No training, no promotion, no checkpoint modification.
"""
from __future__ import annotations

import hashlib
import json
import random
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from binding_pathway_scan import (ROLES, LAYERS, PAIRS, execute_scan,
                                  preflight_contrast, benchmark_seconds_per_generation,
                                  role_span, prompt, write_result,
                                  abort_on_gate_failure, verify_provenance, CONTRAST_TOLERANCE,
                                  MIN_PREFLIGHT_SAMPLES)

SEED = 27182
EXECUTION_DISABLED = True  # preregistered closure: no scan result may be produced
QUERY_GROUP = 'animal'
OTHER_GROUP = 'tool'  # contextual span length matches 'animal' under the frozen ByteBPE
DONOR_CATEGORY = 'bird'
RECIPIENT_CATEGORY = 'tree'
DONOR_PARENT = 'dog'
RECIPIENT_PARENT = 'dog'


def make_subjects(tok, rng, count: int | None = None) -> list[str]:
    """One-token lowercase nonce strings taken directly from the frozen vocabulary."""
    reserved = {'dog', 'fir', 'bird', 'tree', 'animal', 'plant', 'young', 'the',
                'is', 'in', 'group', 'with'}
    candidates = [value.decode() for value in tok.vocabulary[4:]
                  if value and all(97 <= byte <= 122 for byte in value)
                  and 4 <= len(value) <= 7 and value.decode() not in reserved]
    rng.shuffle(candidates)
    if count is not None and len(candidates) < count:
        raise AssertionError('not enough one-token nonce subjects in the frozen vocabulary')
    return candidates if count is None else candidates[:count]


def build_controlled_pairs(tok, limit: int) -> list[dict]:
    rng = random.Random(SEED)

    def subject_key(subject: str) -> tuple[int, int]:
        item = {'passage': f'{subject} is a young {DONOR_PARENT}. The {DONOR_PARENT} is a '
                           f'{DONOR_CATEGORY}. The {DONOR_CATEGORY} is in the {QUERY_GROUP} group.',
                'a': subject, 'b': DONOR_PARENT, 'c': DONOR_CATEGORY, 's': QUERY_GROUP,
                'q': QUERY_GROUP, 'qa': subject, 'answer': 'yes'}
        return (role_span(tok, item, 'passage_subject')[1],
                role_span(tok, item, 'query_subject')[1])

    groups: dict[tuple[int, int], list[str]] = {}
    for subject in make_subjects(tok, rng):
        groups.setdefault(subject_key(subject), []).append(subject)
    available = [group for group in groups.values() if len(group) >= 2]
    if not available:
        raise AssertionError('no equal-span subject pairs in the frozen vocabulary')

    pairs = []
    used_donors: set[str] = set()
    used_recipients: set[str] = set()
    for group in available:
        for offset in range(len(group) - 1):
            if len(pairs) >= limit:
                break
            a1, a2 = group[offset], group[offset + 1]
            if a1 in used_donors or a2 in used_recipients or a1 == a2:
                continue  # both roles must be unique across the panel
            donor = {'passage': f'{a1} is a young {DONOR_PARENT}. The {DONOR_PARENT} is a '
                                f'{DONOR_CATEGORY}. The {DONOR_CATEGORY} is in the {QUERY_GROUP} group.',
                     'a': a1, 'b': DONOR_PARENT, 'c': DONOR_CATEGORY, 's': QUERY_GROUP,
                     'q': QUERY_GROUP, 'qa': a1, 'answer': 'yes'}
            recipient = {'passage': f'{a2} is a young {RECIPIENT_PARENT}. The {RECIPIENT_PARENT} is a '
                                    f'{RECIPIENT_CATEGORY}. The {RECIPIENT_CATEGORY} is in the '
                                    f'{OTHER_GROUP} group.',
                         'a': a2, 'b': RECIPIENT_PARENT, 'c': RECIPIENT_CATEGORY, 's': OTHER_GROUP,
                         'q': QUERY_GROUP, 'qa': a2, 'answer': 'no'}
            for item in (donor, recipient):
                item['sha256'] = hashlib.sha256(prompt(item).encode()).hexdigest()
                item['id'] = item['sha256'][:16]
            if any(role_span(tok, donor, role) is None or role_span(tok, recipient, role) is None or
                   role_span(tok, donor, role)[1] != role_span(tok, recipient, role)[1]
                   for role in ROLES):
                continue
            used_donors.add(a1)
            used_recipients.add(a2)
            pairs.append({'donor': donor, 'recipient': recipient})
    if len(pairs) != limit:
        raise AssertionError(f'need {limit} unique aligned controlled pairs, got {len(pairs)}')
    return pairs


def main() -> None:
    if EXECUTION_DISABLED:
        raise RuntimeError('activation-swap line is closed; execution is disabled by preregistration')
    provenance = verify_provenance()
    tok = tokenizer_from_state(provenance['state'])
    pairs = build_controlled_pairs(tok, PAIRS)
    print(f'pairs={len(pairs)} weights={provenance["loaded_weights_sha256"]}', flush=True)
    model = LanguageModel(LanguageConfig(**provenance['state']['config']))
    model.load_state_dict(provenance['state']['model'], strict=True)
    model.eval()
    seconds = benchmark_seconds_per_generation(model, tok, pairs)
    estimate = len(LAYERS) * len(ROLES) * 3 * PAIRS * 2 * seconds
    print(f'preflight measured_seconds_per_generation={round(seconds, 4)} '
          f'estimated_seconds={round(estimate)}', flush=True)
    contrasts = preflight_contrast(model, tok, pairs)
    result = {
        'schema': 'binding-controlled-scan-v1',
        'provenance': {k: v for k, v in provenance.items() if k not in ('state', 'exposure')},
        'exposure_sha256': provenance['exposure']['exposure_sha256'],
        'deviation': 'template-matched novel subjects; not accepted TRAIN examples',
        'query_group': QUERY_GROUP, 'other_group': OTHER_GROUP,
        'contrast_tolerance': CONTRAST_TOLERANCE,
        'min_preflight_samples': MIN_PREFLIGHT_SAMPLES,
        'preflight_contrast': contrasts, 'roles': {},
    }
    abort_on_gate_failure(contrasts)
    result = execute_scan(model, tok, pairs, contrasts, result)
    print(f'result={write_result(result)} candidates={result["candidates"]}', flush=True)


if __name__ == '__main__':
    main()
