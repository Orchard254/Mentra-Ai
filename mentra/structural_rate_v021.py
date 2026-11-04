"""V0.21: frozen, matched-rate novel-structure transfer and old-role retention.

No released benchmark, including V0.19 sealed final, is used for selection.
Independent V0.21 final is scored once *only* after a candidate satisfies
fresh-validation cross-format and old-skill retention gates.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .format_transfer_v019 import (
    PAIRS, TRAIN_FORMS, VAL_PAIRS, FINAL_PAIRS, _new_batch_specs,
    _render_new_batch, _replay_batches, _old_metrics, _passes, _semantics,
    pair_cases, check_data, BATCH_SIZE, CLIP, SOURCE,
)
from .recombination_v018 import CROSS_PAIRS, NEW_FORMATS
from .order_curriculum import NEW_SKILLS
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .transfer_curriculum import score_families
from .workflow import digest

VERSION = 'mentra-v0.21-fresh-structure-matched-learning-rate-v1'
SEEDS = (2120, 2121)
RATES = {'original': 0.00035, 'reduced': 0.00010}
STEPS = 120
CHECKS = (40, 80, 120)
# These are deliberate held-out *compositions* of training punctuation/cues.
# Their exact templates have not appeared in historical train/validation/final.
VAL_FORMS = (
    '{a1}:{b1} > {a2}:{b2}.',
    'A:{a1}/{b1}; B:{a2}/{b2}.',
)
FINAL_FORMS = (
    '{a1}/{b1}; next {a2}/{b2}.',
    'A:{a1}:{b1}; B:{a2}:{b2}.',
)
VAL_GROUPS, FINAL_GROUPS = 4, 4


def sha_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _known_all_formats():
    from .structure_benchmark import FAMILIES as V11_FORMS
    from .transfer_curriculum import TRAIN_FORMATS as V12_TRAIN, VALIDATION as V12_VAL, FINAL as V12_FINAL
    from .contrastive_curriculum import VALIDATION_FORMATS as V10_VAL, FINAL_FORMATS as V10_FINAL
    from .order_curriculum import (TRAIN_FORMATS as V09_TRAIN, VALIDATION_FORMATS as V09_VAL,
                                   TEST_FORMATS as V09_FINAL)
    from .format_transfer_v019 import VALIDATION_FORMS as V19_VAL, FINAL_FORMS as V19_FINAL
    historical = set(TRAIN_FORMS) | set(V09_TRAIN) | set(V09_VAL) | set(V09_FINAL)
    historical.update(V10_VAL); historical.update(V10_FINAL)
    historical.update(v for fm in V11_FORMS.values() for v in fm.values())
    historical.update(V12_TRAIN); historical.update(V12_VAL.values()); historical.update(V12_FINAL.values())
    historical.update(NEW_FORMATS); historical.update(V19_VAL); historical.update(V19_FINAL)
    return historical


def heldout_pairs():
    """Freeze formerly unexposed known-word combinations, excluding all previous pairs."""
    actors = sorted({w for p in PAIRS for w in p[:2]})
    actions = sorted({w for p in PAIRS for w in p[2:]})
    already = _semantics((*PAIRS, *CROSS_PAIRS, *VAL_PAIRS, *FINAL_PAIRS))
    possible = [(a, b, x, y) for a in actors for b in actors if a != b
                for x in actions for y in actions if x != y]
    fresh = [p for p in possible if p not in already]
    random.Random(2121021).shuffle(fresh)
    chosen = []
    for p in fresh:
        if p in _semantics(chosen):
            continue
        chosen.append(p)
        if len(chosen) == VAL_GROUPS + FINAL_GROUPS:
            break
    if len(chosen) != VAL_GROUPS + FINAL_GROUPS:
        raise ValueError('Insufficient unused known-word semantic combinations')
    return tuple(chosen[:VAL_GROUPS]), tuple(chosen[VAL_GROUPS:])


def _sentences(pairs, forms):
    return {r.sentence for group in pair_cases(pairs, forms).values()
            for r in group['first_who']}


def check_splits():
    check_data()
    forms = VAL_FORMS + FINAL_FORMS
    old = _known_all_formats()
    if len(set(forms)) != 4 or set(forms) & old:
        raise ValueError('Historical or repeated format in V0.21')
    for fmt in forms:
        for role in ('a1', 'a2', 'b1', 'b2'):
            if fmt.count('{' + role + '}') != 1:
                raise ValueError('Malformed role template')
    val, final = heldout_pairs()
    if (_semantics(val) & _semantics(final)) or (
        (_semantics(val) | _semantics(final)) & _semantics((*PAIRS, *CROSS_PAIRS, *VAL_PAIRS, *FINAL_PAIRS))
    ):
        raise ValueError('Heldout semantic overlap')
    train = _sentences(PAIRS, TRAIN_FORMS)
    # The same known training pairs in novel structures are diagnostics only.
    val_sent = _sentences(PAIRS, VAL_FORMS) | _sentences(val, VAL_FORMS)
    final_sent = _sentences(PAIRS, FINAL_FORMS) | _sentences(final, FINAL_FORMS)
    if train & val_sent or train & final_sent or val_sent & final_sent:
        raise ValueError('Sentence leakage')
    if (len(train), len(val_sent), len(final_sent)) != (16, 24, 24):
        raise ValueError('Wrong sentence count')
    return val, final


def validation_sets():
    val, _ = heldout_pairs()
    return {
        'recombined_familiar': pair_cases(val, (TRAIN_FORMS[0],)),
        'seen_novel': pair_cases(PAIRS, VAL_FORMS),
        'recombined_novel': pair_cases(val, VAL_FORMS),
        'training': pair_cases(PAIRS, TRAIN_FORMS),
    }


def final_sets():
    # Called only after both models/seeds finish checkpoint selection and a
    # strict validation improvement is established.
    _, final = heldout_pairs()
    return {
        'recombined_familiar': pair_cases(final, (TRAIN_FORMS[0],)),
        'seen_novel': pair_cases(PAIRS, FINAL_FORMS),
        'recombined_novel': pair_cases(final, FINAL_FORMS),
    }


def manifest(seed):
    schedule = _new_batch_specs(seed)[:STEPS]
    compact = [None if rows is None else [(list(v), skill, idx) for v, skill, idx in rows]
               for rows in schedule]
    if len(schedule) != STEPS or sum(x is not None for x in schedule) != 72:
        raise ValueError('Unexpected training replay coverage')
    return {'new': 72, 'replay': 48, 'sha256': sha_json(compact)}


def protocol():
    val, final = check_splits()
    spec = {
        'version': VERSION,
        'code_sha256': digest(Path(__file__)),
        'training_module_sha256': digest(Path(__file__).with_name('format_transfer_v019.py')),
        'source_checkpoint': SOURCE,
        'source_sha256': digest(Path(SOURCE)),
        'seeds': list(SEEDS), 'learning_rates': RATES,
        'training_formats': list(TRAIN_FORMS),
        'validation_formats': list(VAL_FORMS), 'independent_final_formats': list(FINAL_FORMS),
        'train_semantic_pairs': [list(x) for x in PAIRS],
        'validation_semantic_pairs': [list(x) for x in val],
        'independent_final_semantic_pairs': [list(x) for x in final],
        'training_sentences': 16, 'validation_novel_sentences': 24,
        'independent_final_novel_sentences': 24,
        'optimizer': 'AdamW', 'gradient_clip': CLIP, 'batch_size': BATCH_SIZE,
        'steps': STEPS, 'checkpoints': list(CHECKS), 'cpu_threads': 2,
        'matched_semantic_and_replay_schedule': {str(s): manifest(s) for s in SEEDS},
        'comparison': 'Identical initial model, exact QA minibatches, old-skill rehearsal, step count, RNG, optimizer and clip; change learning rate only.',
        'old_skill_criteria': {'qa_max_drop': 0.10, 'grammar_max_drop': 0.20,
                               'order_max_drop': 0.15, 'copy_max_drop': 0.10,
                               'language_loss_max_increase': 0.15},
        'selection': 'Retention gates first; require >=2/16 recombined novel complete and >=1 per each novel validation form; rank by novel complete, weakest form, seen-novel complete, recombined-familiar. Keep step0 if gate fails.',
        'final_rule': 'Score independent final only once, after every arm/seed selection, if any candidate satisfies all selection gates; otherwise do not evaluate final. Never use it for tuning.',
        'release_rule': 'Even if final is opened, do not promote V0.3 or save weights: require independently replicated new-format final improvement plus role retention in a subsequent preregistered study.',
        'historical_data': 'V0.19 final left sealed; previous V0.18/V0.19 validation formats excluded.',
        'no_weights_saved': True, 'no_official_promotion': True,
        'limitations': ['Synthetic known five-letter words and four correlated training sentences.',
                        'One V0.10 starting checkpoint across two optimizer seeds.',
                        'Training/final format differ in length and punctuation.']
    }
    spec['protocol_sha256'] = sha_json(spec)
    return spec


def verify(frozen):
    if frozen != protocol():
        raise ValueError('Frozen protocol, source weights or code changed')
    if frozen['protocol_sha256'] != sha_json({k: v for k, v in frozen.items() if k != 'protocol_sha256'}):
        raise ValueError('Corrupt protocol self-hash')


def _condense(scores):
    return {'complete': scores['aggregate']['complete_sentences'],
            'roles': scores['aggregate']['roles'],
            'worst_family': scores['aggregate']['worst_family_complete'],
            'per_format': {name: family['complete_sentences'] for name, family in scores['families'].items()}}


def _score(model, tok, data):
    return {key: _condense(score_families(model, cases, tok)) for key, cases in data.items()}


def qualifies(val, old_ok):
    if not old_ok:
        return False
    novel = val['recombined_novel']
    return (novel['complete']['correct'] >= 2
            and all(group['correct'] >= 1 for group in novel['per_format'].values()))


def rank(val):
    return (val['recombined_novel']['complete']['correct'],
            min(x['correct'] for x in val['recombined_novel']['per_format'].values()),
            val['seen_novel']['complete']['correct'],
            val['recombined_familiar']['complete']['correct'])


def run(frozen, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    verify(frozen)
    torch.set_num_threads(2)
    token = ByteTokenizer()
    val_data = validation_sets()  # independent final not instantiated here
    results, selected_models = {}, {}
    start = time.monotonic()
    for seed in SEEDS:
        specs = _new_batch_specs(seed)[:STEPS]
        old_batches, retention_data = _replay_batches(seed)
        results[str(seed)] = {}
        selected_models[str(seed)] = {}
        random.seed(seed)
        torch.manual_seed(seed)
        base = load_model(SOURCE, 'cpu')
        old0 = _old_metrics(base, token, retention_data)
        val0 = _score(base, token, val_data)
        for arm, rate in RATES.items():
            random.seed(seed)
            torch.manual_seed(seed)
            model = load_model(SOURCE, 'cpu')
            optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
            best = {'step': 0, 'validation': val0, 'retention': old0,
                    'rank': rank(val0), 'eligible': True}
            best_state = copy.deepcopy(model.state_dict())
            history = [{'step': 0, 'validation': val0, 'retention': old0,
                        'retention_pass': True, 'selected': False, 'role_failures': {}}]
            for step in range(1, STEPS + 1):
                if specs[step - 1] is None:
                    x, y = old_batches[step - 1]
                else:
                    x, y = qa_batch(_render_new_batch(specs[step - 1], 'varied'), token, 'cpu')
                model.train()
                _, loss = model(x, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                optimizer.step()
                if step in CHECKS:
                    val = _score(model, token, val_data)
                    old = _old_metrics(model, token, retention_data)
                    ok, failures = _passes(old0, old)
                    eligible = qualifies(val, ok)
                    score_rank = rank(val)
                    chosen = eligible and score_rank > best['rank']
                    if chosen:
                        best = {'step': step, 'validation': val, 'retention': old,
                                'rank': score_rank, 'eligible': True}
                        best_state = copy.deepcopy(model.state_dict())
                    history.append({'step': step, 'validation': val,
                                    'retention': old, 'retention_pass': ok,
                                    'validation_qualifies': eligible,
                                    'role_failures': failures,
                                    'selected': chosen,
                                    'last_train_loss': round(float(loss.item()), 6)})
                    print('V0.21', seed, arm, 'step', step,
                          'train', val['training']['complete']['correct'], '/16',
                          'novel', val['recombined_novel']['complete']['correct'], '/16',
                          'old', ok, 'selected', chosen, flush=True)
            model.load_state_dict(best_state)
            selected_models[str(seed)][arm] = model
            results[str(seed)][arm] = {'learning_rate': rate, 'selected_step': best['step'],
                                      'selected_validation': best['validation'],
                                      'selected_retention': best['retention'],
                                      'history': history}
    qualified = any(v['selected_step'] > 0 for per_seed in results.values() for v in per_seed.values())
    final_examined = False
    if qualified:
        # A single one-time independent final-read after all selection decisions.
        final_data = final_sets()
        for seed in SEEDS:
            for arm in RATES:
                model = selected_models[str(seed)][arm]
                results[str(seed)][arm]['independent_final'] = _score(model, token, final_data)
        final_examined = True
    if digest(Path(SOURCE)) != frozen['source_sha256']:
        raise RuntimeError('Source checkpoint changed during diagnostic')
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {'version': VERSION, 'frozen_protocol_sha256': frozen['protocol_sha256'],
               'source_sha256': frozen['source_sha256'], 'results': results,
               'independent_final_examined': final_examined,
               'elapsed_seconds': round(time.monotonic() - start, 3),
               'no_new_weights': True, 'no_official_promotion': True}
    output.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze', type=Path)
    group.add_argument('--protocol', type=Path)
    parser.add_argument('--output', type=Path, default=Path('benchmarks/v0.21_structural_rate.json'))
    args = parser.parse_args()
    if args.freeze:
        if args.freeze.exists():
            raise FileExistsError('Refuse protocol overwrite')
        args.freeze.write_text(json.dumps(protocol(), indent=2) + '\n', encoding='utf-8')
        print('FROZEN', protocol()['protocol_sha256'])
    else:
        out = run(json.loads(args.protocol.read_text(encoding='utf-8')), args.output)
        print('DONE; independent final examined:', out['independent_final_examined'],
              'time:', out['elapsed_seconds'])


if __name__ == '__main__':
    main()
