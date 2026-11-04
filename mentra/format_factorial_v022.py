"""V0.22: post-hoc diagnostic of the V0.21 structure split, *not* model selection.

Reproduce V0.21's reduced-rate training on its original training minibatches.
After training only, measure the effect of three orthogonal surface substitutions
on the same V0.17 training semantic pairs. The V0.21 observed validation
conditions are EXPOSED; no held-out semantic or final set is scored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .format_transfer_v019 import (
    PAIRS, TRAIN_FORMS, SOURCE, BATCH_SIZE, CLIP, _new_batch_specs,
    _replay_batches, _render_new_batch, pair_cases,
)
from .order_curriculum import NEW_SKILLS
from .structural_rate_v021 import _old_metrics, _passes
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .transfer_curriculum import score_families
from .workflow import digest

VERSION = 'mentra-v0.22-training-semantics-format-factorial-diagnostic-v1'
SEEDS = (2120, 2121)
STEPS = 120
LR = 0.00010
FEATURES = ('labels', 'slash_pairs', 'semicolon_join')


def sha_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def variants():
    """Eight exact, frozen 2x2x2 variants of the two exposed V0.21 formats."""
    result = {}
    for labels in (False, True):
        for slash in (False, True):
            for semi in (False, True):
                event = '; ' if semi else ' > '
                pair = '/' if slash else ':'
                start = 'A:' if labels else ''
                middle = 'B:' if labels else ''
                key = f'L{int(labels)}_S{int(slash)}_J{int(semi)}'
                result[key] = start + '{a1}' + pair + '{b1}' + event + middle + '{a2}' + pair + '{b2}.'
    return result


def features_for(key):
    parts = key.split('_')
    if len(parts) != 3 or any(len(x) != 2 or x[1] not in '01' for x in parts):
        raise ValueError('Unknown condition key')
    return dict(zip(FEATURES, (bool(int(x[1])) for x in parts)))


def diagnostic_cases():
    output = {}
    for key, fmt in variants().items():
        output[key] = pair_cases(PAIRS, (fmt,))['form_0']
    # These original training templates are positive comparators, not held-outs.
    for idx, fmt in enumerate(TRAIN_FORMS):
        output[f'train_{idx}'] = pair_cases(PAIRS, (fmt,))['form_0']
    return output


def validate_design():
    forms = variants()
    if len(forms) != 8 or len(set(forms.values())) != 8:
        raise ValueError('Incomplete factorial')
    assert forms['L0_S0_J0'] == '{a1}:{b1} > {a2}:{b2}.'
    assert forms['L1_S1_J1'] == 'A:{a1}/{b1}; B:{a2}/{b2}.'
    conditions = diagnostic_cases()
    assert len(conditions) == 8 + len(TRAIN_FORMS)
    original_sentences = set()
    for key, rows in conditions.items():
        assert set(rows) == set(NEW_SKILLS)
        assert len(rows['first_who']) == 4
        for i in range(4):
            item = [rows[role][i] for role in NEW_SKILLS]
            assert len({r.sentence for r in item}) == 1
            assert len({r.answer for r in item}) == 4
            if any(len((r.prompt + r.answer + '\n').encode()) > 65 for r in item):
                raise ValueError(f'Context overflow: {key}')
            if key.startswith('train_'):
                original_sentences.add(item[0].sentence)
    if len(original_sentences) != 16:
        raise ValueError('Incorrect training sentence coverage')
    return conditions


def protocol():
    validate_design()
    forms = variants()
    specs = {
        str(seed): sha_json([
            None if rows is None else [(list(pair), role, fmt) for pair, role, fmt in rows]
            for rows in _new_batch_specs(seed)[:STEPS]
        ]) for seed in SEEDS
    }
    value = {
        'version': VERSION,
        'source_checkpoint': SOURCE,
        'source_sha256': digest(Path(SOURCE)),
        'code_sha256': digest(Path(__file__)),
        'prior_training_sha256': digest(Path(__file__).with_name('format_transfer_v019.py')),
        'seeds': list(SEEDS),
        'train_minibatch_manifest_sha256': specs,
        'training': {'steps': STEPS, 'lr': LR, 'batch_size': BATCH_SIZE,
                     'optimizer': 'AdamW', 'global_clip': CLIP,
                     'new_task_form_policy': 'varied training forms only',
                     'old_rehearsal': 'identical to V0.21'},
        'source_semantic_pairs': [list(v) for v in PAIRS],
        'factor_names': list(FEATURES),
        'factorial_conditions': forms,
        'positive_training_controls': list(TRAIN_FORMS),
        'measurement': 'step 0 vs step 120: all-four greedy accuracy and per-role accuracy on TRAINED semantic pairs ONLY; no validation/final semantic pairs scored.',
        'contrasts': 'pairwise toggles of each factor while holding the other two fixed; pooled differences descriptive, not independent causal effects.',
        'no_validation_or_final_scored': True,
        'exposed': 'Both endpoint formats were V0.21 validation and are no longer eligible for independent model selection. Factorial probes also become exposed.',
        'no_model_weights_saved': True,
        'no_promotion': True,
        'limits': [
            'Post-hoc explanatory test selected after viewing V0.21 format failures.',
            'All semantic pairs were previously trained, so these are not held-out generalization metrics.',
            'Formatting factors confound character content, sequence length and absolute token positions.',
            'Only two optimizer seeds share the same original V0.10 checkpoint.',
        ],
    }
    value['protocol_sha256'] = sha_json(value)
    return value


def verify(frozen):
    if frozen != protocol():
        raise ValueError('Frozen V0.22 protocol/source/code mismatch')
    assert frozen['protocol_sha256'] == sha_json({k: v for k, v in frozen.items() if k != 'protocol_sha256'})


def _scores(model, cases, tok):
    output = score_families(model, cases, tok)
    result = {}
    for name, fam in output['families'].items():
        result[name] = {
            'complete': fam['complete_sentences'],
            'roles': {skill: fam[skill] for skill in NEW_SKILLS},
        }
    return result


def differences(scores):
    """Average exact-complete difference on matched paired ablation contexts."""
    result = {}
    for feature, field in [('labels', 0), ('slash_pairs', 1), ('semicolon_join', 2)]:
        diffs = []
        for a in (0, 1):
            for b in (0, 1):
                bits = [0, 0, 0]
                slots = [x for x in range(3) if x != field]
                bits[slots[0]] = a
                bits[slots[1]] = b
                bits[field] = 0
                k0 = f'L{bits[0]}_S{bits[1]}_J{bits[2]}'
                bits[field] = 1
                k1 = f'L{bits[0]}_S{bits[1]}_J{bits[2]}'
                diffs.append({'without': k0, 'with': k1,
                              'complete_count_delta': scores[k1]['complete']['correct'] - scores[k0]['complete']['correct']})
        result[feature] = {'matched_deltas': diffs,
                           'mean_count_delta_of_four': sum(v['complete_count_delta'] for v in diffs) / 4}
    return result


def run(frozen, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Refuse diagnostic output overwrite')
    verify(frozen)
    torch.set_num_threads(2)
    tok = ByteTokenizer()
    cases = validate_design()
    results = {}
    begin = time.monotonic()
    for seed in SEEDS:
        specs = _new_batch_specs(seed)[:STEPS]
        old_batches, retention_data = _replay_batches(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        model = load_model(SOURCE, 'cpu')
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        before = _scores(model, cases, tok)
        old0 = _old_metrics(model, tok, retention_data)
        for step in range(1, STEPS+1):
            if specs[step-1] is None:
                x, y = old_batches[step-1]
            else:
                x, y = qa_batch(_render_new_batch(specs[step-1], 'varied'), tok, 'cpu')
            model.train()
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()
        after = _scores(model, cases, tok)
        old = _old_metrics(model, tok, retention_data)
        retention_ok, retention_failures = _passes(old0, old)
        results[str(seed)] = {
            'before': before,
            'after': after,
            'matched_contrasts': differences(after),
            'retention_ok': retention_ok,
            'retention_failures': retention_failures,
            'last_training_loss': round(float(loss.item()), 7),
        }
        print('V0.22', seed,
              'format1=', after['L0_S0_J0']['complete']['correct'], '/4',
              'format2=', after['L1_S1_J1']['complete']['correct'], '/4',
              'retention=', retention_ok, flush=True)
    if digest(Path(SOURCE)) != frozen['source_sha256']:
        raise RuntimeError('Source weights changed')
    payload = {
        'version': VERSION, 'protocol_sha256': frozen['protocol_sha256'],
        'source_sha256': frozen['source_sha256'],
        'results': results,
        'elapsed_seconds': round(time.monotonic() - begin, 3),
        'independent_validation_or_final_scored': False,
        'new_weights_saved': False, 'official_model_unchanged': True,
        'interpretation': 'Post-hoc diagnostic; correlates of trained-format performance, not proven model mechanism or held-out transfer.'
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze', type=Path)
    g.add_argument('--protocol', type=Path)
    p.add_argument('--output', type=Path, default=Path('benchmarks/v0.22_factorial_diagnostic.json'))
    a = p.parse_args()
    if a.freeze:
        if a.freeze.exists():
            raise FileExistsError(a.freeze)
        frozen = protocol()
        a.freeze.write_text(json.dumps(frozen, indent=2) + '\n', encoding='utf-8')
        print('FROZEN', frozen['protocol_sha256'])
    else:
        result = run(json.loads(a.protocol.read_text(encoding='utf-8')), a.output)
        print('DONE', result['elapsed_seconds'], 'seconds; independent final untouched')


if __name__ == '__main__':
    main()
