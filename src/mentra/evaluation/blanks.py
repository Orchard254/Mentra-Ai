"""Unedited blank-task generation, strict authored-answer and category measurements."""
from __future__ import annotations

import torch

from ..data.blanks import diagnose_error
from ..inference.language import sample


def evaluate(model, tokenizer, rows: list[dict], max_new_tokens: int) -> dict:
    items = []
    for row in rows:
        output = sample(model, tokenizer, row['prompt'], max_new_tokens=max_new_tokens)
        text = output['continuation'].strip()
        error = diagnose_error(row, output)
        formatted = (bool(text) and output['terminated'] and
                     len(text.split()) == len(row['answer'].split()) and
                     not any(s in text.casefold() for s in ('answer:', 'question:', 'teacher feedback:')))
        items.append({**row, 'output': output, 'exact_correct': error == 'correct',
                      'format_correct': formatted, 'error_type': error})
    groups = summarize(items)
    return {'items': items, 'groups': groups,
            'scope': 'exact supplied-text operation, outer whitespace ignored; no answer repair or grammar oracle'}


def summarize(items):
    def aggregate(subset):
        if not subset: raise ValueError('empty scored task category')
        return {'count': len(subset), 'exact_accuracy': sum(x['exact_correct'] for x in subset)/len(subset),
                'format_accuracy': sum(x['format_correct'] for x in subset)/len(subset),
                'errors': {kind: sum(x['error_type'] == kind for x in subset)
                           for kind in sorted({x['error_type'] for x in subset})}}
    groups = {'all': aggregate(items)}
    for field in ('level', 'mode', 'position', 'replacement_words', 'instruction_family'):
        for value in sorted({str(r[field]) for r in items}):
            groups[field + ':' + value] = aggregate([r for r in items if str(r[field]) == value])
    core = [r for r in items if r['level'] in {'B1', 'B2'}]
    if core:
        groups['replacement'] = aggregate(core)
        for position in ('beginning', 'middle', 'end'):
            for mode in ('missing', 'complete'):
                for width in (1, 2):
                    subset = [r for r in core if r['position'] == position and r['mode'] == mode
                              and r['replacement_words'] == width]
                    if subset: groups[f'core:{position}:{mode}:{width}'] = aggregate(subset)
    return groups


def readiness(report: dict, level: str, minimum: float) -> bool:
    groups = report['groups']
    key = 'level:' + level
    if key not in groups: raise ValueError('missing TRAIN prerequisite category')
    return groups[key]['exact_accuracy'] >= minimum and groups[key]['format_accuracy'] >= minimum


def mastery_reasons(plan: dict, baseline: dict, candidate: dict, control: dict) -> list[str]:
    """Recompute from raw items so corrupted/nonfinite reported averages cannot promote."""
    baseline = {**baseline, 'groups': summarize(baseline['items'])}
    candidate = {**candidate, 'groups': summarize(candidate['items'])}
    control = {**control, 'groups': summarize(control['items'])}
    required = ['replacement', 'mode:missing', 'mode:complete', 'position:beginning',
                'position:middle', 'position:end', 'replacement_words:1', 'replacement_words:2']
    required += sorted(k for k in candidate['groups'] if k.startswith(('core:', 'instruction_family:')))
    reasons = []
    for report in (baseline, candidate, control):
        items = report['items']
        if not items or any(type(x['exact_correct']) is not bool or type(x['format_correct']) is not bool for x in items):
            raise ValueError('invalid raw task score')
        if [r['id'] for r in items] != [r['id'] for r in baseline['items']]:
            raise ValueError('heldout items differ between controls')
        for g in report['groups'].values():
            for metric in ('exact_accuracy', 'format_accuracy'):
                value = g[metric]
                import math
                if not math.isfinite(value) or not 0 <= value <= 1: raise ValueError('nonfinite/invalid task metric')
    for key in required:
        if key not in candidate['groups']: raise ValueError('missing mastery category: ' + key)
        group = candidate['groups'][key]
        if group['exact_accuracy'] < plan['mastery_min']: reasons.append('unseen_exact_failed:' + key)
        if group['format_accuracy'] < plan['format_min']: reasons.append('unseen_format_failed:' + key)
    score = candidate['groups']['replacement']['exact_accuracy']
    if score - baseline['groups']['replacement']['exact_accuracy'] < plan['gain_min']:
        reasons.append('insufficient_gain_over_parent')
    if score - control['groups']['replacement']['exact_accuracy'] < plan['control_margin_min']:
        reasons.append('insufficient_margin_over_unrelated_control')
    return reasons


@torch.no_grad()
def old_behavior(model, tokenizer, records: list[dict], lengths: list[int]) -> dict:
    """Actual old DEV next-token correctness; not invented prior mastery certification."""
    items = []
    device = next(model.parameters()).device
    was_training = model.training; model.eval()
    try:
        for r in records:
            if r['split'] != 'development':
                raise ValueError('old behavior requires heldout previous development sources')
            ids = tokenizer.encode(r['text'], boundaries=True)
            for length in lengths:
                if len(ids) <= length: continue
                prefix = ids[:length]
                logits = model(torch.tensor([prefix], device=device))[0]
                prediction = int(logits[0, -1].argmax())
                items.append({'source_id': r['id'], 'source_sha256': r['sha256'], 'prefix_token_ids': prefix,
                              'expected_token_id': ids[length], 'predicted_token_id': prediction,
                              'correct': prediction == ids[length],
                              'output': sample(model, tokenizer, tokenizer.decode(prefix), max_new_tokens=8)})
    finally:
        model.train(was_training)
    if not items: raise ValueError('missing behavioral retention coverage')
    return {'items': items, 'token_accuracy': sum(r['correct'] for r in items)/len(items),
            'scope': 'public old-DEV token behavior, no accepted grammatical mastery claim'}
