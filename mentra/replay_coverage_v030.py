"""V0.30 fixed-budget rehearsal coverage ablation for historical role forgetting.

Compare V0.28b's narrow first-12 replay to broad full-train-pool old-order
replay; match exact new-task updates, old-order role choices, old-QA/copy
replay, optimizer and source weights. All evaluation splits here have been
exposed previously and are *diagnostic only*. No independent final read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .copy_curriculum import make_splits
from .mastery_stage_v028 import (
    BATCH, CHECKS, LR, MAX_STEPS, SEEDS, SOURCE, SOURCE_SHA, digest,
    example, old_sentinels, retained, score, sha_json, spec_for, splits,
    validate_data,
)
from .order_curriculum import NEW_SKILLS, build_dataset
from .qa_data import examples as qa_examples
from .semantic_factors_v025 import replay_batch
from .syntax_curriculum import batched_answers
from .teach import qa_batch
from .tokenizer import ByteTokenizer

VERSION = 'mentra-v0.30-order-replay-coverage-ablation-v1'
ARMS = ('first12', 'full840')
REPORT_STEPS = (80, 160, 240)
SENTINEL_SPAN = tuple(range(0, 96, 3))  # 32 / role; a diagnostic, not fresh validation.


def order_draws(seed: int, step: int, arm: str, pool_size: int = 840):
    """Match every old-order role choice; change example index coverage only."""
    if arm not in ARMS or (step - 1) % 20 not in (15, 16):
        raise ValueError('Expected an old-order replay step and known arm')
    if pool_size != 840:
        raise ValueError('Expected frozen V0.9 order training pool of 840 per role')
    control_rng = random.Random(seed * 104729 + step)
    wide_rng = random.Random(seed * 1000003 + step * 101)
    result = []
    for _ in range(BATCH):
        role = control_rng.randrange(4)
        narrow_i = control_rng.randrange(12)
        wide_i = wide_rng.randrange(pool_size)
        result.append((role, narrow_i if arm == 'first12' else wide_i))
    return tuple(result)


def report_coverage(seed: int, arm: str) -> dict:
    samples = [pair for step in range(1, MAX_STEPS + 1)
               if (step - 1) % 20 in (15, 16)
               for pair in order_draws(seed, step, arm)]
    by_role = {}
    for r, skill in enumerate(NEW_SKILLS):
        idx = [i for role, i in samples if role == r]
        by_role[skill] = dict(samples=len(idx), unique_examples=len(set(idx)),
                              min_index=min(idx), max_index=max(idx))
    return by_role


def old_extended(model, token, old_order_val: dict) -> dict:
    result = {}
    for skill in NEW_SKILLS:
        sample = [old_order_val[skill][j] for j in SENTINEL_SPAN]
        guesses = batched_answers(model, [ex.prompt for ex in sample], token,
                                  limit=9, batch_size=32)
        result[skill] = {'correct': sum(p == ex.answer for p, ex in zip(guesses, sample)),
                         'total': len(sample)}
    return result


def make_pools():
    qa = qa_examples(1327)
    copy = make_splits(202605)
    order, _ = build_dataset(910)
    pools = dict(order=order['train'], order_val=order['val'],
                 qa=qa['train'], qa_val=qa['val'],
                 copy=copy['train'], copy_val=copy['val'])
    if not all(len(pools['order'][skill]) == 840 and
               len(pools['order_val'][skill]) == 96 for skill in NEW_SKILLS):
        raise ValueError('Unexpected old order dataset sizes')
    return pools


def batch_for(seed, step, arm, pools, tok, train):
    spec = spec_for(seed, step)
    if spec['type'] == 'new':
        return qa_batch([example(train[i]) for i in spec['indices']], tok, 'cpu')
    if (step - 1) % 20 in (15, 16):
        samples = [pools['order'][NEW_SKILLS[role]][index]
                   for role, index in order_draws(seed, step, arm)]
        return qa_batch(samples, tok, 'cpu')
    return replay_batch(seed, step, pools, tok)


def validate_data():
    from .mastery_stage_v028 import validate_data as validate_v28
    validate_v28()
    assert len(SENTINEL_SPAN) == 32
    assert len(set(SENTINEL_SPAN)) == 32
    assert max(SENTINEL_SPAN) < 96
    assert CHECKS == REPORT_STEPS and MAX_STEPS == 240
    assert len(SEEDS) == 2
    for seed in SEEDS:
        old_steps = [s for s in range(1, MAX_STEPS+1) if (s-1)%20 in (15,16)]
        assert len(old_steps) == 24
        for step in old_steps:
            a = order_draws(seed, step, 'first12')
            b = order_draws(seed, step, 'full840')
            assert [v[0] for v in a] == [v[0] for v in b]
            assert max(i for _,i in a) < 12
            assert max(i for _,i in b) < 840
        narrow = report_coverage(seed, 'first12')
        full = report_coverage(seed, 'full840')
        assert all(full[s]['unique_examples'] > narrow[s]['unique_examples'] for s in NEW_SKILLS)
        assert all(narrow[s]['samples'] == full[s]['samples'] for s in NEW_SKILLS)
    return True


def protocol():
    validate_data()
    obj = {
        'version': VERSION,
        'code_sha256': digest(__file__),
        'v028_code_sha256': digest(Path(__file__).with_name('mastery_stage_v028.py')),
        'replay_module_sha256': digest(Path(__file__).with_name('semantic_factors_v025.py')),
        'source_checkpoint': SOURCE,
        'source_sha256': SOURCE_SHA,
        'seeds': SEEDS, 'arms': ARMS, 'steps': MAX_STEPS, 'checks': REPORT_STEPS,
        'batch_size': BATCH, 'lr': LR, 'optimizer': 'AdamW',
        'clip_norm': 1.0, 'cpu_threads': 2,
        'step_composition': '15 new, 2 order, 2 old QA, 1 copy per 20 updates',
        'only_difference': 'At order replay steps: first12 uses indices [0,12); full840 draws uniformly from [0,840). Old-order role sequence exactly matched, other minibatches exactly matched.',
        'rehearsal_bug': 'V0.28/V0.29 order replay drew rng.randrange(12) despite 840 historical train examples per old-order role.',
        'new_schedule': {str(s): sha_json([spec_for(s, t) for t in range(1, MAX_STEPS+1)]) for s in SEEDS},
        'replay_schedule': {str(s): {arm: sha_json([
            order_draws(s, step, arm) for step in range(1, MAX_STEPS+1)
            if (step-1)%20 in (15,16)]) for arm in ARMS} for s in SEEDS},
        'coverage': {str(s): {arm:report_coverage(s,arm) for arm in ARMS} for s in SEEDS},
        'diagnostic_old_order_indices': SENTINEL_SPAN,
        'selection': 'No selection, test or weights; score fixed updates 0,80,160,240, include all 8-item historical sentinels and 32/role expanded old-order diagnostic. Both arms train to 240.',
        'interpretation': 'Exploratory repeat of already-exposed V0.28b validation and historical role sets, not independent generalization. Even a retention pass does not authorize stage graduation.',
        'limitations': [
            'Same V0.10 source checkpoint in two optimizer seeds.',
            'Only tests a replay coverage correction, not proof of causal mechanism or general solution.',
            'Wide replay samples many more distinct old sentences, potentially making training optimization harder.',
            'Small fixed old-skill diagnostics; old-order evaluation vocabulary and formats differ from old training.',
        ],
        'independent_final_examined': False, 'no_weights_saved': True,
        'no_official_promotion': True, 'no_next_stage': True,
    }
    obj['protocol_sha256'] = sha_json(obj)
    return obj


def verify(frozen):
    if sha_json(frozen) != sha_json(protocol()):
        raise ValueError('Frozen protocol or code/schedule changed')
    if frozen['protocol_sha256'] != sha_json({k:v for k,v in frozen.items() if k != 'protocol_sha256'}):
        raise ValueError('Protocol self-hash mismatch')
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError('Wrong source checkpoint weights')


def run(frozen, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Refuse to overwrite benchmark')
    verify(frozen)
    torch.set_num_threads(2)
    tok = ByteTokenizer()
    pools = make_pools()
    train, validation, _, _ = splits()  # Do NOT score independent sealed final.
    source = load_model(SOURCE, 'cpu')
    baseline_old = old_sentinels(source, tok, pools)
    baseline = dict(new_train=score(source, tok, train),
                    exposed_val=score(source, tok, validation),
                    old_sentinels=baseline_old,
                    expanded_order=old_extended(source, tok, pools['order_val']))
    outputs = {}
    start = time.monotonic()
    for seed in SEEDS:
        outputs[str(seed)] = {}
        for arm in ARMS:
            random.seed(seed);torch.manual_seed(seed)
            model = load_model(SOURCE, 'cpu')
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
            checks = []
            for step in range(1, MAX_STEPS+1):
                x,y = batch_for(seed, step, arm, pools, tok, train)
                model.train()
                _,loss = model(x,y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step()
                if step in REPORT_STEPS:
                    current_old = old_sentinels(model,tok,pools)
                    entry = dict(step=step, train=score(model,tok,train),
                                 validation_exposed=score(model,tok,validation),
                                 old_sentinels=current_old,
                                 retained=retained(baseline_old,current_old),
                                 expanded_old_order=old_extended(model,tok,pools['order_val']),
                                 loss_last=round(float(loss.item()),6))
                    checks.append(entry)
                    print('V0.30',seed,arm,'step',step,'new',entry['validation_exposed']['correct'],
                          'old',current_old['order'],'retained',entry['retained'],flush=True)
            outputs[str(seed)][arm] = dict(checks=checks, coverage=report_coverage(seed,arm))
    if digest(SOURCE)!=SOURCE_SHA:
        raise ValueError('Historical weights unexpectedly changed')
    result = dict(version=VERSION,protocol_sha256=frozen['protocol_sha256'],
                  source_sha256=SOURCE_SHA, baseline=baseline, results=outputs,
                  independent_final_scored=False, no_weights_saved=True,
                  official_model_unchanged=True, stage1_mastered=False,
                  seconds=round(time.monotonic()-start,3))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze',type=Path)
    group.add_argument('--protocol',type=Path)
    ap.add_argument('--output',type=Path,default=Path('benchmarks/v0.30_replay_coverage.json'))
    args = ap.parse_args()
    if args.freeze:
        if args.freeze.exists():
            raise FileExistsError('Refuse frozen protocol overwrite')
        args.freeze.parent.mkdir(parents=True,exist_ok=True)
        args.freeze.write_text(json.dumps(protocol(),indent=2)+'\n')
        print('FROZEN',protocol()['protocol_sha256'])
    else:
        res = run(json.loads(args.protocol.read_text()),args.output)
        print('DONE',res['seconds'],res['stage1_mastered'])


if __name__=='__main__':main()
