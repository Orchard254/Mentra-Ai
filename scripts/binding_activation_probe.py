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
from functools import lru_cache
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
MIN_ENTITY_VALID = 20


@lru_cache(maxsize=50000)
def encode_cached(tok, text: str):
    """Cache frozen-tokenizer encodings; prompts repeat across layers and control modes."""
    return tok.encode(text)


def parse_yesno(text: str) -> str:
    token = text.strip().lower().rstrip('.').strip()
    return token if token in ('yes', 'no') else 'malformed'


def parse_entity(text: str) -> str:
    token = text.strip().lower().rstrip('.').strip()
    return token[4:].strip() if token.startswith('the ') else 'malformed'


@lru_cache(maxsize=50000)
def query_span(tok, passage: str, subject: str, group: str) -> tuple[int, int] | None:
    """Query-subject token span in the actual prompt token IDs, including BOS.

    Linear in prompt length: map the query subject's UTF-8 byte offsets to token
    positions using cached token byte lengths. The former backwards-decode search was
    O(n^2) and made a 168k-case pre-filter take ~11 hours before measurement began.
    """
    prompt = f'{passage} Is {subject} in the {group} group?'
    ids = encode_cached(tok, prompt)
    suffix = f' in the {group} group?'
    prompt_bytes = prompt.encode('utf-8')
    suffix_bytes = suffix.encode('utf-8')
    end_byte = prompt_bytes.rfind(suffix_bytes)
    subject_bytes = subject.encode('utf-8')
    start_byte = prompt_bytes.rfind(subject_bytes, 0, end_byte)
    if start_byte < 0 or start_byte + len(subject_bytes) != end_byte:
        return None
    lengths = getattr(tok, '_probe_token_byte_lengths', None)
    if lengths is None:
        vocabulary = getattr(tok, 'vocabulary', None)
        if vocabulary is not None:
            lengths = {index: len(token) for index, token in enumerate(vocabulary)}
            try:
                setattr(tok, '_probe_token_byte_lengths', lengths)
            except AttributeError:
                pass
        else:  # test stubs without a full byte vocabulary: derive, do not cache
            lengths = {value: len(tok.decode([value], errors='replace')) for value in set(ids)}
    token_lengths = [lengths[value] for value in ids]
    if sum(token_lengths) != len(prompt_bytes):
        return None
    position = 0
    start_token = end_token = None
    for index, length in enumerate(token_lengths):
        next_position = position + length
        if start_token is None and next_position > start_byte:
            start_token = index
        if next_position > end_byte:
            end_token = index + 1
            break
        position = next_position
    if start_token is None or end_token is None or end_token <= start_token:
        return None
    if tok.decode(ids[start_token:end_token], errors='replace').strip() != subject:
        return None
    return start_token + 1, end_token - start_token  # generation ids prepend BOS


@torch.no_grad()
def _capture(model, tokens: torch.Tensor, layer: int, positions: list[int]) -> torch.Tensor:
    captured = {}

    def hook(module, inputs, output):
        captured['value'] = output[0, positions, :].detach().clone()

    handle = model.blocks[layer].register_forward_hook(hook)
    was_training = model.training
    try:
        model.eval()
        model(tokens)
    finally:
        handle.remove()
        model.train(was_training)
    return captured['value']


@torch.no_grad()
def _generate(model, tok, prompt: str, *, patch: tuple[int, list[int], torch.Tensor] | None = None) -> str:
    ids = [1, *encode_cached(tok, prompt)]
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
    # The primary task concerns the closed superfamily vocabulary, not category labels.
    labels = sorted(set(SUPERFAMILY.values()) & seen_labels)
    if len(labels) < 2:
        raise AssertionError('superfamily labels lack TRAIN exposure evidence')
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
                    # Every relevant pairing must be unseen, including the queried
                    # negative pairings, so no taught positive OR negative leaks in.
                    if any((a, s) in exposure for a in (a1, a2) for s in (s1, s2)):
                        continue
                    passage = (f'{a1} is a young {b1}. The {b1} is a {c1}. The {c1} is in the {s1} group. '
                               f'{a2} is a young {b2}. The {b2} is a {c2}. The {c2} is in the {s2} group.')
                    out.append((passage, a1, a2, s1, s2))
    rng.shuffle(out)
    return out


def _measure(model, tok, cases, layer, mode):
    """Full accounting: baseline/patched accuracy plus the preregistered flip denominator."""
    counts = dict(flips=0, N_valid=0, baseline_correct=0, baseline_incorrect=0,
                  malformed_base=0, patched_correct=0, malformed_patched=0,
                  misaligned_filler=0)
    for passage, a1, a2, s1, _s2 in cases:
        recipient_span = query_span(tok, passage, a1, s1)
        donor_span = query_span(tok, passage, a2, s1)
        if recipient_span is None or donor_span is None or recipient_span[1] != donor_span[1]:
            continue
        rp = f'{passage} Is {a1} in the {s1} group?'
        dp = f'{passage} Is {a2} in the {s1} group?'
        r_ids = torch.tensor([[1, *encode_cached(tok, rp)]], dtype=torch.long)
        d_ids = torch.tensor([[1, *encode_cached(tok, dp)]], dtype=torch.long)
        positions = list(range(recipient_span[0], recipient_span[0] + recipient_span[1]))
        if mode in ('shuffle', 'unrelated_position'):
            other = next(c for c in cases if c[0] != passage)
            other_text = f'{other[0]} Is {other[2]} in the {other[3]} group?'
            o_ids = torch.tensor([[1, *encode_cached(tok, other_text)]], dtype=torch.long)
            o_span = query_span(tok, other[0], other[2], other[3])
            if mode == 'shuffle':
                if o_span is None or o_span[1] != recipient_span[1]:
                    continue
                donor = _capture(model, o_ids, layer,
                                 list(range(o_span[0], o_span[0] + o_span[1])))
            else:
                # Genuine filler control: a decoded "the" token in the passage, taken
                # from an unrelated passage; both token identities are recorded.
                filler = filler_span(tok, passage)
                other_filler = filler_span(tok, other[0])
                if not aligned_fillers(filler, other_filler):
                    counts['misaligned_filler'] += 1
                    continue
                donor = _capture(model, o_ids, layer,
                                 list(range(other_filler[0], other_filler[0] + other_filler[1])))
                positions = list(range(filler[0], filler[0] + filler[1]))
        elif mode == 'passage_subject':
            # Genuine no-op: donor is the RECIPIENT's own early passage-subject activation.
            r_subject = first_token_span(tok, passage, a1)
            if r_subject is None:
                continue
            positions = list(range(r_subject[0], r_subject[0] + r_subject[1]))
            donor = _capture(model, r_ids, layer, positions)
        elif mode == 'sham':
            donor = _capture(model, r_ids, layer, positions)
        else:
            donor = _capture(model, d_ids, layer,
                             list(range(donor_span[0], donor_span[0] + donor_span[1])))
        # Both answers are measured for every aligned pair. The flip denominator is
        # fixed by baseline correctness BEFORE the intervention.
        base = parse_yesno(_generate(model, tok, rp))
        patched = parse_yesno(_generate(model, tok, rp, patch=(layer, positions, donor)))
        if base == 'malformed':
            counts['malformed_base'] += 1
        elif base == 'yes':
            counts['baseline_correct'] += 1
            counts['N_valid'] += 1
        else:
            counts['baseline_incorrect'] += 1
        if patched == 'malformed':
            counts['malformed_patched'] += 1
        elif patched == 'yes':
            counts['patched_correct'] += 1
        if base == 'yes' and patched == 'no':
            counts['flips'] += 1
    return counts


def first_token_span(tok, text: str, target: str) -> tuple[int, int] | None:
    """First token span in `text` whose decoded text equals `target` (BOS offset applied)."""
    ids = encode_cached(tok, text)
    for start in range(0, min(len(ids) - 1, 40)):
        for length in range(1, 5):
            if tok.decode(ids[start:start + length], errors='replace').strip().casefold() == target.casefold():
                return start + 1, length
    return None


def filler_span(tok, text: str) -> tuple[int, int, list[int], str] | None:
    """Find a token span decoding to the filler word 'the' under the real merged vocabulary.

    ByteBPE merges '. The ' and 'in the ' into single tokens, so an exact-token test
    fails. Strip surrounding punctuation and compare case-insensitively instead.
    """
    ids = encode_cached(tok, text)
    for start in range(0, min(len(ids) - 1, 40)):
        for length in (1, 2, 3):
            raw = tok.decode(ids[start:start + length], errors='replace')
            cleaned = raw.strip().strip('.,;:!?').strip().casefold()
            if cleaned == 'the':
                return start + 1, length, ids[start:start + length], raw
    return None


def aligned_fillers(filler, other_filler) -> bool:
    """Both filler spans must be the same length and both must normalise to 'the'."""
    def normal(span):
        return span is not None and span[3].strip().strip('.,;:!?').strip().casefold() == 'the'
    return (filler is not None and other_filler is not None and
            filler[1] == other_filler[1] and normal(filler) and normal(other_filler))


def entity_span(tok, prompt: str, entity: str) -> tuple[int, int] | None:
    ids = encode_cached(tok, prompt)
    suffix = encode_cached(tok, '?')
    if ids[-len(suffix):] != suffix:
        return None
    end = len(ids) - len(suffix)
    for start in range(max(0, end - 8), end):
        if tok.decode(ids[start:end], errors='replace').strip() == entity:
            return start + 1, end - start
    return None


def entity_case(agent: str, donor_agent: str, patient: str) -> tuple[str, str]:
    """Two genuinely valid matched role examples with the same queried patient.

    Recipient 'The agent chased the patient. Who chased the patient?' is answered by
    `agent`; donor 'The donor_agent chased the patient. Who chased the patient?' is
    answered by `donor_agent`. Only the agent changes, so both questions are valid and
    a donor-following answer is unambiguous.
    """
    return (f'The {agent} chased the {patient}. Who chased the {patient}?',
            f'The {donor_agent} chased the {patient}. Who chased the {patient}?')


def _entity_control(model, tok, layer, limit=100):
    """Positive control: patch the queried patient activation from a valid donor example."""
    flips = total = 0
    nouns = [w for w in TRAIN_NOUNS if w.isalpha()]
    candidates = [(a, b, x) for a in nouns for b in nouns for x in nouns
                  if a != b and x not in (a, b)]
    random.Random(SEED + layer).shuffle(candidates)
    for agent, donor_agent, patient in candidates[:limit]:
        rp, dp = entity_case(agent, donor_agent, patient)
        r_span, d_span = entity_span(tok, rp, patient), entity_span(tok, dp, patient)
        if r_span is None or d_span is None or r_span[1] != d_span[1]:
            continue
        donor = _capture(model, torch.tensor([[1, *encode_cached(tok, dp)]], dtype=torch.long), layer,
                         list(range(d_span[0], d_span[0] + d_span[1])))
        base_entity = parse_entity(_generate(model, tok, rp))
        if base_entity != agent:  # recipient must be answered correctly at baseline
            continue
        patched_entity = parse_entity(_generate(
            model, tok, rp, patch=(layer, list(range(r_span[0], r_span[0] + r_span[1])), donor)))
        total += 1
        if patched_entity == donor_agent:
            flips += 1
    return flips, total


def token_evidence(tok, case) -> dict:
    """Record donor and recipient token IDs from their OWN prompts."""
    passage, a1, a2, s1, _s2 = case
    r_span = query_span(tok, passage, a1, s1)
    d_span = query_span(tok, passage, a2, s1)
    r_ids = [1, *encode_cached(tok, f'{passage} Is {a1} in the {s1} group?')]
    d_ids = [1, *encode_cached(tok, f'{passage} Is {a2} in the {s1} group?')]
    return {'recipient_span': r_span, 'donor_span': d_span,
            'recipient_ids': r_ids[r_span[0]:r_span[0] + r_span[1]],
            'donor_ids': d_ids[d_span[0]:d_span[0] + d_span[1]]}


def adjudicate(layers: dict, controls: dict, entity_control: dict) -> dict:
    """Pure preregistered decision rule. A 0.0 control rate is a PASS, not a missing value."""
    valid = [k for k, v in layers.items() if (v.get('N_valid') or 0) >= MIN_VALID]
    if not valid:
        return {'verdict': 'INCONCLUSIVE', 'reason': 'insufficient_valid_pairs',
                'M': 0.0, 'M_neg': 0.0, 'controls_ok': False}
    bad = lambda rate, bar: rate is None or rate > bar
    negative_controls_ok = all(
        not bad(controls[k].get('sham'), SHAM_BAR) and
        not bad(controls[k].get('unrelated_position'), NEG_CONTROL_BAR) and
        not bad(controls[k].get('shuffle'), NEG_CONTROL_BAR)
        for k in valid)
    # The positive control is preregistered to pass at SOME layer, with a real denominator.
    entity_ok = any(
        entity_control.get(k, {}).get('rate') is not None and
        entity_control[k]['rate'] >= ENTITY_CONTROL_BAR and
        entity_control[k].get('total', 0) >= MIN_ENTITY_VALID
        for k in valid)
    controls_ok = negative_controls_ok and entity_ok
    M = max((layers[k].get('flip_rate') if layers[k].get('flip_rate') is not None else 0.0)
            for k in valid)
    neg_rates = [controls[k][name] for k in valid
                 for name in ('sham', 'unrelated_position', 'shuffle')
                 if controls[k].get(name) is not None]
    M_neg = max(neg_rates) if neg_rates else 0.0
    if not negative_controls_ok:
        verdict, reason = 'INSTRUMENT_INVALID', 'control_failed'
    elif not entity_ok:
        verdict, reason = 'INSTRUMENT_INVALID', 'entity_control_failed'
    elif M >= SUPPORT and M - M_neg >= MARGIN:
        verdict, reason = 'SUPPORTS_COORDINATION_READOUT', 'positive'
    elif M <= NEGATIVE:
        verdict, reason = 'NO_USABLE_RELATION_IN_TESTED_PATHWAY', 'negative'
    else:
        verdict, reason = 'INCONCLUSIVE', 'between_bands'
    return {'verdict': verdict, 'reason': reason, 'M': round(M, 4), 'M_neg': round(M_neg, 4),
            'controls_ok': controls_ok}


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

    cases = []
    for candidate in _pairs(exposure, seen_subjects, seen_labels):
        if aligned(candidate):
            cases.append(candidate)
            if len(cases) >= 600:  # stop filtering once the preregistered panel is full
                break
    used_subjects = {s for c in cases for s in (c[1], c[2])}
    assert used_subjects <= seen_subjects, 'a primary subject has no TRAIN exposure evidence'
    print(f'primary_cases={len(cases)} exposure_pairs={len(exposure)} subjects_verified={len(used_subjects)}')

    evidence = [token_evidence(tok, case) for case in cases[:8]]
    filler_evidence = []
    for i, case in enumerate(cases[:8]):
        # Match the runtime control's donor-selection rule exactly.
        other = next(c for c in cases if c[0] != case[0])
        filler_evidence.append({
            'recipient': filler_span(tok, case[0]),
            'donor_unrelated': filler_span(tok, other[0]),
        })
    result = {'schema': 'binding-activation-interchange-v1', 'accepted_weights': ledger['weights_sha256'],
              'exposure_sha256': exposure_payload['exposure_sha256'], 'token_evidence': evidence,
              'filler_evidence': filler_evidence,
              'layers': {}, 'controls': {}, 'control_counts': {}, 'entity_control': {}}
    for layer in LAYERS:
        data = _measure(model, tok, cases, layer, 'data')
        sham = _measure(model, tok, cases[:60], layer, 'sham')
        unrelated = _measure(model, tok, cases[:60], layer, 'unrelated_position')
        shuffle = _measure(model, tok, cases[:60], layer, 'shuffle')
        passage_subject = _measure(model, tok, cases[:60], layer, 'passage_subject')
        ef, et = _entity_control(model, tok, layer, limit=80)
        n, f = data['N_valid'], data['flips']
        total = data['baseline_correct'] + data['baseline_incorrect'] + data['malformed_base']
        base_acc = data['baseline_correct'] / total if total else None
        patched_acc = data['patched_correct'] / total if total else None
        result['layers'][str(layer)] = {
            **data,
            'baseline_accuracy': round(base_acc, 4) if base_acc is not None else None,
            'patched_accuracy': round(patched_acc, 4) if patched_acc is not None else None,
            'paired_change': round(patched_acc - base_acc, 4)
                             if base_acc is not None else None,
            'flip_rate': round(f / n, 4) if n else None,
        }
        control_items = (('sham', sham), ('unrelated_position', unrelated),
                         ('shuffle', shuffle), ('passage_subject', passage_subject))
        result['control_counts'][str(layer)] = {name: counter for name, counter in control_items}
        result['controls'][str(layer)] = {
            name: round(counter['flips'] / counter['N_valid'], 4) if counter['N_valid'] else None
            for name, counter in control_items
        }
        result['entity_control'][str(layer)] = {'flips': ef, 'total': et,
                                                'rate': round(ef / et, 4) if et else None}
        print(f'layer={layer} flips={f}/{n} baseline_correct={data["baseline_correct"]} '
              f'baseline_incorrect={data["baseline_incorrect"]} '
              f'patched_correct={data["patched_correct"]} '
              f'sham={result["controls"][str(layer)]["sham"]} '
              f'unrelated={result["controls"][str(layer)]["unrelated_position"]} '
              f'shuffle={result["controls"][str(layer)]["shuffle"]} entity={ef}/{et}')

    decision = adjudicate(result['layers'], result['controls'], result['entity_control'])
    result.update(decision)
    out = ROOT / 'output/binding-activation-probe'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f'M={decision["M"]:.4f} M_neg={decision["M_neg"]:.4f} '
          f'controls_ok={decision["controls_ok"]} verdict={decision["verdict"]} '
          f'reason={decision["reason"]}')


if __name__ == '__main__':
    main()
