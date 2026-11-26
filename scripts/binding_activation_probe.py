"""Read-only activation-interchange probe on the accepted c91a3c2d... student.

Preregistered in research/BINDING_BOTTLENECK_DIAGNOSIS.md. No training, no promotion,
no new module at inference: the accepted weights are loaded unchanged and native greedy
sample() logic is reproduced with an optional activation hook.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from semantic_roles import TRAIN_NOUNS
from category_relation_lesson import PARENT_CATEGORY_MAP, SUPERFAMILY
import binding_exposure_audit as audit

SEED = 606
MAX_NEW_TOKENS = 10
LAYERS = (0, 1, 2, 3)
MIN_VALID = 60
SUPPORT = 0.20
NEGATIVE = 0.10
MARGIN = 0.10
SHAM_BAR = 0.05
NEG_CONTROL_BAR = 0.10
ENTITY_CONTROL_BAR = 0.90


def parse_yesno(text: str) -> str:
    token = text.strip().lower().rstrip('.').strip()
    return token if token in ('yes', 'no') else 'malformed'


def parse_entity(text: str) -> str:
    token = text.strip().lower().rstrip('.').strip()
    return token[4:].strip() if token.startswith('the ') else 'malformed'


def query_span(tok, passage: str, subject: str, group: str) -> tuple[int, int] | None:
    """Query-subject token span in the actual prompt token IDs, including BOS."""
    # ByteBPE merges across the "Is <subject>" boundary, so a prefix comparison is
    # unreliable. Locate the span by decoding backwards from the fixed query suffix.
    ids = tok.encode(f'{passage} Is {subject} in the {group} group?')
    suffix = f'in the {group} group?'  # leading space is merged into the subject token
    for end in range(len(ids), 0, -1):
        if tok.decode(ids[end:], errors='replace').strip() != suffix:
            continue
        for start in range(max(0, end - 8), end):
            if tok.decode(ids[start:end], errors='replace').strip() == subject:
                return start + 1, end - start  # generation ids prepend BOS
    return None


@torch.no_grad()
def _capture(model, tokens: torch.Tensor, layer: int, positions: list[int]) -> torch.Tensor:
    captured = {}

    def hook(module, inputs, output):
        captured['value'] = output[0, positions, :].detach().clone()

    handle = model.blocks[layer].register_forward_hook(hook)
    try:
        model.eval()
        model(tokens)
    finally:
        handle.remove()
    return captured['value']


@torch.no_grad()
def _generate(model, tok, prompt: str, *, patch: tuple[int, list[int], torch.Tensor] | None = None) -> str:
    ids = [1, *tok.encode(prompt)]
    generated = []
    handle = None
    was_training = model.training
    model.eval()
    if patch is not None:
        layer, positions, values = patch

        def hook(module, inputs, output):
            out = output.clone()
            for pos, value in zip(positions, values):
                out[0, pos, :] = value
            return out

        handle = model.blocks[layer].register_forward_hook(hook)
    try:
        for _ in range(MAX_NEW_TOKENS):
            tokens = torch.tensor([ids[-model.cfg.context_size:]], dtype=torch.long)
            logits = model(tokens)[0][0, -1].clone()
            logits[[0, 1, 3]] = -torch.inf
            logits[tok.vocab_size:] = -torch.inf
            next_id = int(logits.argmax())
            generated.append(next_id)
            ids.append(next_id)
            if next_id == 2:
                break
    finally:
        if handle is not None:
            handle.remove()
        model.train(was_training)
    return tok.decode(generated, errors='replace')


def _pairs(exposure: set[str], seen_subjects: set[str], seen_labels: set[str]):
    """Primary condition: seen subject, seen label, unseen pairing; equal token spans."""
    # Role nouns are declared TRAIN nouns; the three-hop exposure map contains nonce
    # subjects, so these subjects are seen in TRAIN while their superfamily pair is unseen.
    subjects = sorted(s for s in set(TRAIN_NOUNS) if s.isalpha())
    chains = sorted(PARENT_CATEGORY_MAP.items())
    labels = sorted(seen_labels)
    rng = random.Random(SEED)
    out = []
    for a1 in subjects:
        for a2 in subjects:
            if a1 == a2:
                continue
            for (b1, c1), (b2, c2) in rng.sample([(x, y) for x in chains for y in chains], 40):
                if b1 == b2:
                    continue
                for s1 in labels:
                    s2 = rng.choice([x for x in labels if x != s1])
                    if (a1, s1) in exposure or (a2, s2) in exposure:
                        continue
                    passage = (f'{a1} is a young {b1}. The {b1} is a {c1}. The {c1} is in the {s1} group. '
                               f'{a2} is a young {b2}. The {b2} is a {c2}. The {c2} is in the {s2} group.')
                    out.append((passage, a1, a2, s1, s2))
    rng.shuffle(out)
    return out


def _measure(model, tok, cases, layer, mode):
    """Return (flips, valid, baseline_correct, malformed_base, malformed_patched)."""
    flips = valid = correct = malformed = malformed_patched = 0
    for passage, a1, a2, s1, _s2 in cases:
        recipient_span = query_span(tok, passage, a1, s1)
        donor_span = query_span(tok, passage, a2, s1)
        if recipient_span is None or donor_span is None or recipient_span[1] != donor_span[1]:
            continue
        rp = f'{passage} Is {a1} in the {s1} group?'
        dp = f'{passage} Is {a2} in the {s1} group?'
        r_ids = torch.tensor([[1, *tok.encode(rp)]], dtype=torch.long)
        d_ids = torch.tensor([[1, *tok.encode(dp)]], dtype=torch.long)
        if mode == 'shuffle':
            other = next(c for c in cases if c[0] != passage)
            d_ids = torch.tensor([[1, *tok.encode(f'{other[0]} Is {other[2]} in the {other[3]} group?')]],
                                 dtype=torch.long)
            d_span = query_span(tok, other[0], other[2], other[3])
            donor = _capture(model, d_ids, layer, list(range(d_span[0], d_span[0] + d_span[1])))
        elif mode == 'unrelated_position':
            donor = _capture(model, r_ids, layer, [1])
        else:
            donor = _capture(model, d_ids, layer, list(range(donor_span[0], donor_span[0] + donor_span[1])))
        positions = [1] if mode == 'unrelated_position' else list(range(recipient_span[0], recipient_span[0] + recipient_span[1]))
        if mode == 'sham':
            donor = _capture(model, r_ids, layer, positions)
        # Denominator is fixed by baseline correctness BEFORE the intervention.
        base = parse_yesno(_generate(model, tok, rp))
        if base == 'malformed':
            malformed += 1
            continue
        if base == 'yes':
            valid += 1
            patched = parse_yesno(_generate(model, tok, rp, patch=(layer, positions, donor)))
            # A malformed patched answer is a FAILED intervention, not a discarded pair.
            if patched == 'malformed':
                malformed_patched += 1
            elif patched == 'no':
                flips += 1
    return flips, valid, correct, malformed, malformed_patched


def entity_span(tok, prompt: str, entity: str) -> tuple[int, int] | None:
    ids = tok.encode(prompt)
    suffix = tok.encode('?')
    if ids[-len(suffix):] != suffix:
        return None
    end = len(ids) - len(suffix)
    for start in range(max(0, end - 8), end):
        if tok.decode(ids[start:end], errors='replace').strip() == entity:
            return start + 1, end - start
    return None


def _entity_control(model, tok, layer, limit=100):
    """Queried-entity control: role task, patch the queried entity span."""
    flips = total = 0
    nouns = [w for w in TRAIN_NOUNS if w.isalpha()]
    candidates = [(a, b) for a in nouns for b in nouns
                  if a != b and len(tok.encode(a)) == len(tok.encode(b))]
    random.Random(SEED + layer).shuffle(candidates)
    for a, b in candidates[:limit]:
            sentence = f'The {a} chased the {b}.'
            rp = f'{sentence} Who chased the {b}?'
            dp = f'{sentence} Who chased the {a}?'
            r_span, d_span = entity_span(tok, rp, b), entity_span(tok, dp, a)
            if r_span is None or d_span is None or r_span[1] != d_span[1]:
                continue
            donor = _capture(model, torch.tensor([[1, *tok.encode(dp)]], dtype=torch.long), layer,
                             list(range(d_span[0], d_span[0] + d_span[1])))
            base_entity = parse_entity(_generate(model, tok, rp))
            patched_entity = parse_entity(_generate(
                model, tok, rp, patch=(layer, list(range(r_span[0], r_span[0] + r_span[1])), donor)))
            if base_entity != b:  # baseline must answer the queried entity correctly
                continue
            total += 1
            if patched_entity == a:  # patch made the answer follow the donor's queried entity
                flips += 1
    return flips, total


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()

    exposure_payload = audit.build_exposure()
    exposure = {tuple(k.split('|')) for k in exposure_payload['pairs']}
    seen_subjects = set(exposure_payload['subjects'])
    seen_labels = {label for _, label in exposure}

    def aligned(case):
        passage, a1, a2, s1, _s2 = case
        x, y = query_span(tok, passage, a1, s1), query_span(tok, passage, a2, s1)
        return x is not None and y is not None and x[1] == y[1]

    cases = [c for c in _pairs(exposure, seen_subjects, seen_labels) if aligned(c)][:600]
    used_subjects = {s for c in cases for s in (c[1], c[2])}
    assert used_subjects <= seen_subjects, 'a primary subject has no TRAIN exposure evidence'
    print(f'primary_cases={len(cases)} exposure_pairs={len(exposure)} subjects_verified={len(used_subjects)}')

    evidence = []
    for passage, a1, a2, s1, _s2 in cases[:8]:
        r_span, d_span = query_span(tok, passage, a1, s1), query_span(tok, passage, a2, s1)
        ids = [1, *tok.encode(f'{passage} Is {a1} in the {s1} group?')]
        evidence.append({'recipient_span': r_span, 'donor_span': d_span,
                         'recipient_ids': ids[r_span[0]:r_span[0] + r_span[1]],
                         'donor_ids': ids[d_span[0]:d_span[0] + d_span[1]]})
    result = {'schema': 'binding-activation-interchange-v1', 'accepted_weights': ledger['weights_sha256'],
              'exposure_sha256': exposure_payload['exposure_sha256'], 'token_evidence': evidence,
              'layers': {}, 'controls': {}, 'entity_control': {}}
    for layer in LAYERS:
        f, n, c, m, mp = _measure(model, tok, cases, layer, 'data')
        fs, ns, _, _, _ = _measure(model, tok, cases[:60], layer, 'sham')
        fu, nu, _, _, _ = _measure(model, tok, cases[:60], layer, 'unrelated_position')
        fh, nh, _, _, _ = _measure(model, tok, cases[:60], layer, 'shuffle')
        ef, et = _entity_control(model, tok, layer, limit=20)
        result['layers'][str(layer)] = {'flips': f, 'N_valid': n, 'baseline_correct': c,
                                        'malformed_base': m, 'malformed_patched': mp,
                                        'flip_rate': round(f / n, 4) if n else None}
        result['controls'][str(layer)] = {'sham': round(fs / ns, 4) if ns else None,
                                          'unrelated_position': round(fu / nu, 4) if nu else None,
                                          'shuffle': round(fh / nh, 4) if nh else None}
        result['entity_control'][str(layer)] = {'flips': ef, 'total': et,
                                                'rate': round(ef / et, 4) if et else None}
        print(f'layer={layer} flips={f}/{n} baseline_correct={c} sham={fs}/{ns} '
              f'unrelated={fu}/{nu} shuffle={fh}/{nh} entity={ef}/{et}')

    valid_layers = [k for k, v in result['layers'].items() if (v['N_valid'] or 0) >= MIN_VALID]
    controls_ok = all(
        (result['controls'][k]['sham'] or 1) <= SHAM_BAR and
        (result['controls'][k]['unrelated_position'] or 1) <= NEG_CONTROL_BAR and
        (result['controls'][k]['shuffle'] or 1) <= NEG_CONTROL_BAR and
        (result['entity_control'][k]['rate'] or 0) >= ENTITY_CONTROL_BAR
        for k in valid_layers)
    M = max((result['layers'][k]['flip_rate'] or 0) for k in valid_layers) if valid_layers else 0.0
    M_neg = max((max(v for v in result['controls'][k].values() if v is not None)
                 for k in valid_layers), default=0.0)
    if not controls_ok or not valid_layers:
        verdict = 'INSTRUMENT_INVALID_OR_INSUFFICIENT'
    elif M >= SUPPORT and M - M_neg >= MARGIN:
        verdict = 'SUPPORTS_COORDINATION_READOUT'
    elif M <= NEGATIVE:
        verdict = 'NO_USABLE_RELATION_IN_TESTED_PATHWAY'
    else:
        verdict = 'INCONCLUSIVE'
    result.update({'M': round(M, 4), 'M_neg': round(M_neg, 4), 'controls_ok': controls_ok,
                   'verdict': verdict})
    out = ROOT / 'output/binding-activation-probe'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f'M={M:.4f} M_neg={M_neg:.4f} controls_ok={controls_ok} verdict={verdict}')


if __name__ == '__main__':
    main()
