"""Compositional copy eval: per-phrasing table sums to headline + min gating.

NOT training. Read-only evaluation.
- no .strip() on expected; got = rstrip EOS/null/newline only (memory:1446 style)
- per-phrasing table MUST sum to headline (asserted)
- gate on MINIMUM per-phrasing accuracy >=0.90 on held-out families, not average
- error split: exactly one wrong character vs more; error position
- held-out structure families; leakage assertion
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.tokenization.byte_level import sample_bytes  # noqa: E402
from compositional_phrasing import (  # noqa: E402
    AMBIGUOUS_FAMILIES, StringPosition, all_families, assert_no_leakage, generate_all_templates,
)

GATE_MIN_PER_PHRASING = 0.90
ALL_FAMILIES = [
    'as_is', 'exactly', 'please', 'verbatim', 'exact_copy', 'unchanged',
    'arrow', 'duplicated', 'quoted', 'colon', 'before_verb', 'no_trailing',
]
LETTERS = 'abcdefghijklmnopqrstuvwxyz'


def build_heldout_eval(
    eval_families: list[str],
    *,
    strings_per_phrasing: int = 1,
    min_per_family: int = 4,
    min_phrasings: int = 40,
    seed: int = 42,
    string_len: tuple[int, int] = (1, 8),
    training_template_strings: list[str] | None = None,
    held_out_families: set[str] | None = None,
    exclude_ambiguous: bool = True,
    duplicated_output_defined: bool = False,
) -> list[dict]:
    """Build a held-out eval set: whole families, >=min_phrasings, leakage-checked.

    `duplicated` (string appears twice) is ambiguous; only kept if
    `duplicated_output_defined` and expected output is `w` (single copy).
    Excludes ANY template whose ANY family is ambiguous, not just family label.
    Enforces `min_phrasings`, `min_per_family`, `held_out_families`.
    """
    rng = random.Random(seed)
    templates = generate_all_templates()
    out_rows: list[dict] = []
    seen_keys: set[str] = set()  # each template scored once; no double counting
    held_out = set(held_out_families) if held_out_families else set()
    if held_out:
        not_held = [f for f in eval_families if f not in held_out]
        if not_held:
            raise ValueError(f"eval families not in held_out_families: {not_held}")

    def rand_str(n: int) -> str:
        return ''.join(rng.choice(LETTERS) for _ in range(n))

    for family in eval_families:
        if exclude_ambiguous and family in AMBIGUOUS_FAMILIES and not duplicated_output_defined:
            continue
        fam_templates = [
            t for t in templates
            if family in all_families(t)
            and not (exclude_ambiguous and not duplicated_output_defined and 'duplicated' in all_families(t))
        ]
        for t in fam_templates:
            key = t.format('{w}')
            if key in seen_keys:
                continue  # template already added under another eval family
            seen_keys.add(key)
            w_seen: set[str] = set()
            made = 0
            while made < strings_per_phrasing:
                w = rand_str(rng.randint(*string_len))
                if w in w_seen:
                    continue
                w_seen.add(w)
                out_rows.append({
                    'template_key': key,
                    'phrasing': t.format(w),
                    'string': w,
                    'family': family,
                    'families': sorted(all_families(t)),
                })
                made += 1

    # leakage: no eval template string may appear in training
    if training_template_strings is not None:
        train_set = {s.strip() for s in training_template_strings}
        for r in out_rows:
            if r['template_key'].strip() in train_set:
                raise AssertionError(f"eval template leaked into training: {r['template_key']!r}")

    # enforce coverage (no-op on empty result; not trusting caller args)
    distinct_keys = {r['template_key'] for r in out_rows}
    if out_rows and min_phrasings and len(distinct_keys) < min_phrasings:
        raise ValueError(f"only {len(distinct_keys)} distinct phrasings; need min_phrasings={min_phrasings}")
    if out_rows and min_per_family:
        per_fam: dict[str, set[str]] = defaultdict(set)
        for r in out_rows:
            per_fam[r['family']].add(r['template_key'])
        short = {f: len(k) for f, k in per_fam.items() if len(k) < min_per_family}
        if short:
            raise ValueError(f"families below min_per_family={min_per_family}: {short}")
    return out_rows


def evaluate_compositional(model, tokenizer, eval_rows: list[dict], *, max_new_tokens: int = 12) -> dict:
    """Score eval_rows; per-phrasing table sums to headline; error split + position."""
    per_phrasing: dict[str, dict] = defaultdict(lambda: {'hits': 0, 'total': 0, 'family': ''})
    per_family: dict[str, dict] = defaultdict(lambda: {'hits': 0, 'total': 0})
    total = hits = 0
    single_char = multi_char = 0
    positions: dict[int, int] = defaultdict(int)
    failed: list[dict] = []

    for r in eval_rows:
        prompt = r['phrasing'] + '\n'
        expected = r['string']
        out = sample_bytes(model, tokenizer, prompt, max_new_tokens=max_new_tokens, greedy=True)
        got = tokenizer.decode(out['token_ids'], errors='replace').rstrip('\x00').rstrip('\n').rstrip('\r')
        hit = got == expected  # no .strip() on expected or got
        key = r['template_key']
        fam = r.get('family', '')
        per_phrasing[key]['hits'] += int(hit)
        per_phrasing[key]['total'] += 1
        if not per_phrasing[key]['family']:
            per_phrasing[key]['family'] = fam  # no order-dependent last-win
        per_family[fam]['hits'] += int(hit)
        per_family[fam]['total'] += 1
        hits += int(hit)
        total += 1
        if not hit:
            failed.append({'template_key': key, 'family': fam, 'prompt': prompt.strip(),
                           'expected': expected, 'got': got})
            if len(got) == len(expected) and sum(1 for a, b in zip(got, expected) if a != b) == 1:
                single_char += 1
                for i, (a, b) in enumerate(zip(got, expected)):
                    if a != b:
                        positions[i] += 1
                        break
            else:
                multi_char += 1

    phrasing_table = sorted(
        ({'template_key': k, 'family': v['family'], 'hits': v['hits'], 'total': v['total'],
          'accuracy': round(v['hits'] / max(v['total'], 1), 4)} for k, v in per_phrasing.items()),
        key=lambda d: d['template_key'],
    )
    family_table = sorted(
        ({'family': k, 'hits': v['hits'], 'total': v['total'],
          'accuracy': round(v['hits'] / max(v['total'], 1), 4)} for k, v in per_family.items()),
        key=lambda d: d['family'],
    )
    sum_hits = sum(p['hits'] for p in phrasing_table)
    sum_total = sum(p['total'] for p in phrasing_table)
    raw_min_per_phrasing = min((v['hits'] / max(v['total'], 1) for v in per_phrasing.values()), default=0.0)
    raw_min_per_family = min((v['hits'] / max(v['total'], 1) for v in per_family.values()), default=0.0)
    accuracy = round(hits / max(total, 1), 4)
    sums_ok = (sum_hits == hits and sum_total == total)
    assert sums_ok, f"per-phrasing table does not sum to headline: {sum_hits}/{sum_total} vs {hits}/{total}"
    return {
        'accuracy': accuracy, 'hits': hits, 'total': total,
        'per_phrasing': phrasing_table, 'per_family': family_table,
        'sum_hits': sum_hits, 'sum_total': sum_total, 'sums_to_headline': sums_ok,
        'min_per_phrasing': round(raw_min_per_phrasing, 4),  # raw value gates, not rounded
        'min_per_family': round(raw_min_per_family, 4),
        'gate_min_per_phrasing': GATE_MIN_PER_PHRASING,
        'gate_pass_min_per_phrasing': bool(phrasing_table) and raw_min_per_phrasing >= GATE_MIN_PER_PHRASING,
        'gate_min_per_family': GATE_MIN_PER_PHRASING,
        'gate_pass_min_per_family': bool(family_table) and raw_min_per_family >= GATE_MIN_PER_PHRASING,
        'error_split': {'single_char': single_char, 'multi_char': multi_char},
        'error_positions': dict(sorted(positions.items())),
        'failed': failed,
    }


def print_table(result: dict) -> None:
    print(f"accuracy={result['accuracy']} ({result['hits']}/{result['total']})  "
          f"sums_to_headline={result['sums_to_headline']} "
          f"({result['sum_hits']}/{result['sum_total']})")
    print(f"min_per_phrasing={result['min_per_phrasing']}  min_per_family={result['min_per_family']}  "
          f"gate(min_per_phrasing>={result['gate_min_per_phrasing']})={result['gate_pass_min_per_phrasing']}  "
          f"gate(min_per_family>={result['gate_min_per_family']})={result['gate_pass_min_per_family']}")
    print(f"error_split={result['error_split']}  error_positions={result['error_positions']}")
    print(f"n_phrasings={len(result['per_phrasing'])}  n_families={len(result['per_family'])}")
    print("\nper-phrasing table (must sum to headline):")
    for p in result['per_phrasing']:
        print(f"  {p['hits']:>4}/{p['total']:<4} {p['accuracy']:.4f}  [{p['family']}]  {p['template_key']!r}")
    print("  " + "-" * 40)
    print(f"  {result['sum_hits']:>4}/{result['sum_total']:<4} "
          f"{result['sum_hits']/max(result['sum_total'],1):.4f}  SUM vs headline "
          f"{result['hits']}/{result['total']}  ok={result['sums_to_headline']}")
    print("\nper-family table:")
    for f in result['per_family']:
        print(f"  {f['hits']:>4}/{f['total']:<4} {f['accuracy']:.4f}  {f['family']}")


def main():
    """Leakage self-test + (optional) table on a checkpoint. No training."""
    from mentra.artifacts.language import load, restore_model, tokenizer_from_state
    from mentra.tokenization.byte_level import ByteLevelTokenizer

    sys.path.insert(0, str(ROOT / 'scripts'))
    from compositional_phrasing import generate_training_phrasings

    held_out = {'as_is', 'exactly', 'please', 'verbatim'}
    training = generate_training_phrasings(n=120, seed=42, held_out_families=held_out)
    assert len(training) >= 100, 'need 100+ compositional training phrasings'
    # leakage assertion: no training template in any held-out family
    train_templates = [t for t in generate_all_templates() if not (all_families(t) & held_out)]
    assert_no_leakage(train_templates, held_out, training_template_strings=training)
    print(f'training phrasings: {len(training)} (100+); held_out_families={sorted(held_out)}')

    # eval on HELD-OUT families (excluded from training); `duplicated` excluded.
    eval_families = sorted(f for f in held_out if f not in AMBIGUOUS_FAMILIES)
    rows = build_heldout_eval(eval_families, strings_per_phrasing=8, min_phrasings=40,
                              training_template_strings=training, held_out_families=held_out)
    # NOT circular + NOT printed before check: assert on actual training + eval templates.
    assert_no_leakage(train_templates, held_out, eval_templates=[r['template_key'] for r in rows],
                      training_template_strings=training)
    print(f'held-out eval phrasings rows={len(rows)}; distinct templates='
          f'{len({r["template_key"] for r in rows})}; families={len({r["family"] for r in rows})}')
    print('leakage assertion: PASS (no training template in any held-out family; no eval string in training)')

    if len(sys.argv) > 1:
        state = load(Path(sys.argv[1]))
        tok = ByteLevelTokenizer(tokenizer_from_state(state))
        model = restore_model(state)
        result = evaluate_compositional(model, tok, rows)
        print_table(result)
        out_dir = ROOT / 'output'  # gitignored artifacts dir
        out_dir.mkdir(exist_ok=True)
        (out_dir / 'compositional_eval_out.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
