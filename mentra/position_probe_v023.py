"""V0.23 exploratory paired prefix-position probe (CPU, no checkpoint promotion).

This is a *new* diagnostic, not a reproduction of the missing V0.22b trainer.
Previously exposed V0.21/V0.22 semantic words are used in training; results
are NOT independent structural-generalization estimates.
"""
from __future__ import annotations
import argparse, hashlib, json, random, time
from pathlib import Path
import torch
from .compositional_curriculum import load_model
from .copy_curriculum import make_splits
from .order_curriculum import NEW_SKILLS, QUESTIONS, evaluate, build_dataset
from .qa_data import QAExample, examples as qa_examples
from .teach import qa_batch
from .tokenizer import ByteTokenizer

SOURCE = 'checkpoints/seed1012/mentra-v0.10-contrastive.pt'
SOURCE_SHA = 'fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18'
BASE_FORM = '{a1}:{b1} > {a2}:{b2}.'
TRAIN_PAIRS = (
    ('abcde', 'bcdef', 'efghi', 'fghia'),
    ('cdefg', 'defgh', 'ghiab', 'hiabc'),
)
# Existing vocabulary, unseen as complete oriented event combinations within this experiment.
CROSS_PAIRS = (
    ('abcde', 'defgh', 'efghi', 'hiabc'),
    ('bcdef', 'cdefg', 'ghiab', 'fghia'),
)
SEEDS = (2301, 2302)
STEPS = 80
LR = 0.0001
BATCH = 16
POSITIONS_TRAIN = (0, 1, 2, 3)
POSITIONS_HELDOUT = (4, 5)
ARMS = ('fixed', 'variable')


def cases(pairs, spaces):
    d = {s: [] for s in NEW_SKILLS}
    for pair in pairs:
        for values in (pair, (pair[1], pair[0], pair[3], pair[2])):
            sentence = ' ' * spaces + BASE_FORM.format(a1=values[0], a2=values[1], b1=values[2], b2=values[3])
            for skill, answer in zip(NEW_SKILLS, values):
                x = QAExample(sentence + '\n' + QUESTIONS[skill], answer, skill, sentence)
                if len((x.prompt + x.answer + '\n').encode()) > 65:
                    raise ValueError('Prompt exceeds 64-byte train window')
                d[skill].append(x)
    return d


def hash_json(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def protocol():
    s = dict(version='v0.23-exploratory-position-probe-v1', source_checkpoint=SOURCE,
             source_sha256=SOURCE_SHA, training_base_form=BASE_FORM,
             train_pairs=TRAIN_PAIRS, evaluation_cross_pairs=CROSS_PAIRS,
             seeds=SEEDS, steps=STEPS, batch_size=BATCH, adamw_lr=LR,
             optimizer='AdamW', grad_clip=1.0, cpu_threads=2,
             train_prefix_spaces=POSITIONS_TRAIN, heldout_prefix_spaces=POSITIONS_HELDOUT,
             arms=ARMS, training_mix='70% new task, 15% previous order, 10% old QA, 5% copy',
             outcome='all-four exact and individual roles, fixed 80 steps with no checkpoint selection',
             old_skill_audit='small old-order, QA and copy sentinel; NOT full retention gate',
             exposure='base format and known words appeared in previous V0.21/V0.22 diagnostics',
             no_final_test=True, no_weights_saved=True, no_promotion=True,
             interpretation='exploratory position-shift sensitivity, not independent language generalization')
    s['protocol_sha256'] = hash_json(s)
    return s


def validate_protocol(p):
    if hash_json(p) != hash_json(protocol()) or p['protocol_sha256'] != hash_json({k: v for k, v in p.items() if k != 'protocol_sha256'}):
        raise ValueError('Protocol mismatch')
    if hashlib.sha256(Path(SOURCE).read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Source checkpoint SHA mismatch')
    a = {v.sentence for group in (cases(TRAIN_PAIRS, n) for n in POSITIONS_TRAIN) for v in group['first_who']}
    b = {v.sentence for group in (cases(TRAIN_PAIRS, n) for n in POSITIONS_HELDOUT) for v in group['first_who']}
    c = {v.sentence for group in (cases(CROSS_PAIRS, n) for n in POSITIONS_HELDOUT) for v in group['first_who']}
    if a & b or a & c or b & c:
        raise ValueError('Exact sentence overlap')


def sample_for_step(seed, step):
    """Matched semantic samples and replay choices; only prefix policy differs."""
    rng = random.Random(seed * 65537 + step)
    slot = (step - 1) % 20
    if slot < 14:
        return 'new', [(rng.randrange(len(TRAIN_PAIRS)), rng.randrange(2), rng.randrange(4), rng.randrange(4))
                       for _ in range(BATCH)]
    if slot < 17:
        return 'old_order', [(rng.randrange(4), rng.randrange(12)) for _ in range(BATCH)]
    if slot < 19:
        return 'old_qa', [(rng.randrange(2), rng.randrange(48)) for _ in range(BATCH)]
    return 'copy', [rng.randrange(300) for _ in range(BATCH)]


def batch_for(spec, arm, pools, token):
    kind, items = spec
    if kind == 'new':
        examples = []
        for pair_i, flip, role_i, prefix_i in items:
            p = TRAIN_PAIRS[pair_i]
            v = p if not flip else (p[1], p[0], p[3], p[2])
            prefix_n = 0 if arm == 'fixed' else POSITIONS_TRAIN[prefix_i]
            examples.append(cases((v,), prefix_n)[NEW_SKILLS[role_i]][0])
    elif kind == 'old_order':
        pool = pools['order']
        examples = [pool[NEW_SKILLS[r]][i] for r, i in items]
    elif kind == 'old_qa':
        pool = pools['qa']
        roles = tuple(pool)
        examples = [pool[roles[r]][i] for r, i in items]
    else:
        examples = [pools['copy'][i] for i in items]
    return qa_batch(examples, token, 'cpu')


def simplified(score):
    return {k: score[k]['correct'] for k in (*NEW_SKILLS, 'complete_sentences')}


def new_scores(model, token):
    return {
        'trained_base': simplified(evaluate(model, cases(TRAIN_PAIRS, 0), token)),
        'seen_pairs_shift4': simplified(evaluate(model, cases(TRAIN_PAIRS, 4), token)),
        'seen_pairs_shift5': simplified(evaluate(model, cases(TRAIN_PAIRS, 5), token)),
        'cross_pairs_shift4': simplified(evaluate(model, cases(CROSS_PAIRS, 4), token)),
    }


def old_sentinels(model, token, pools):
    from .syntax_curriculum import batched_answers
    from .copy_curriculum import score_copy
    old_order = {role: pools['order_val'][role][:8] for role in NEW_SKILLS}
    old_qa = {role: pools['qa_val'][role][:8] for role in pools['qa_val']}
    def simple_accuracy(d):
        out = {}
        for skill, rows in d.items():
            pred = batched_answers(model, [e.prompt for e in rows], token, limit=9, batch_size=32)
            out[skill] = f'{sum(a == b.answer for a,b in zip(pred, rows))}/{len(rows)}'
        return out
    return dict(order=simple_accuracy(old_order), qa=simple_accuracy(old_qa),
                copy=score_copy(model, pools['copy_val'][:12], token)['exact'])


def run(p, output):
    validate_protocol(p)
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    token = ByteTokenizer()
    q = qa_examples(1327)
    copy = make_splits(202605)
    order, _ = build_dataset(910)
    pools = dict(order=order['train'], order_val=order['val'], qa=q['train'], qa_val=q['val'],
                 copy=copy['train'], copy_val=copy['val'])
    # Data-safety checks for training indexing.
    assert len(pools['copy']) >= 300
    assert all(len(pools['order'][r]) >= 12 for r in NEW_SKILLS)
    assert all(len(v) >= 48 for v in pools['qa'].values())
    source = load_model(SOURCE, 'cpu')
    source_score = new_scores(source, token)
    source_old = old_sentinels(source, token, pools)
    results = {}
    started = time.monotonic()
    for seed in SEEDS:
        specs = [sample_for_step(seed, step) for step in range(1, STEPS + 1)]
        matched_manifest = hash_json(specs)
        results[str(seed)] = dict(batch_schedule_sha256=matched_manifest)
        for arm in ARMS:
            torch.manual_seed(seed)
            model = load_model(SOURCE, 'cpu')
            opt = torch.optim.AdamW(model.parameters(), lr=LR)
            for step, spec in enumerate(specs, 1):
                x, y = batch_for(spec, arm, pools, token)
                model.train()
                _, loss = model(x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            results[str(seed)][arm] = dict(
                steps=STEPS, last_train_loss=float(loss.item()),
                new=new_scores(model, token), old_sentinels=old_sentinels(model, token, pools))
            print('PROBE', seed, arm, 'train', results[str(seed)][arm]['new']['trained_base'],
                  'shift4', results[str(seed)][arm]['new']['seen_pairs_shift4'], flush=True)
    payload = dict(version=p['version'], protocol_sha256=p['protocol_sha256'],
                   source_sha256=SOURCE_SHA, baseline_new=source_score,
                   baseline_old_sentinels=source_old, results=results,
                   elapsed_seconds=round(time.monotonic()-started, 3),
                   independent_final_examined=False, model_weights_saved=False,
                   official_model_promoted=False,
                   interpretation='Exploratory only; small correlated synthetic dataset, exposed base format; limited old-skill sentinels')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + '\n')
    return payload


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze', type=Path)
    g.add_argument('--protocol', type=Path)
    ap.add_argument('--output', type=Path, default=Path('benchmarks/v0.23_position_probe.json'))
    args = ap.parse_args()
    if args.freeze:
        if args.freeze.exists(): raise FileExistsError(args.freeze)
        args.freeze.write_text(json.dumps(protocol(), indent=2) + '\n')
        print('FROZEN', protocol()['protocol_sha256'])
    else:
        print('DONE', run(json.loads(args.protocol.read_text()), args.output)['elapsed_seconds'])


if __name__ == '__main__': main()
