"""V47 development-only template/position transport diagnostic.

Permutations are fixed in advance, not chosen from validation/test scores.
Four supplied action IDs, the fixed 8-token grammar, and exactly the existing
512 action triplets + 512 same/different feedback items are still privileged.
No heldout factor bits enter the verifier graph or neural training.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
from pathlib import Path

import torch
from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import RoutedMentra, tensors, learn, correct, digest
from mentra.native_factor_recovery_v47 import (
    NativeNormalizedActionReader, infer_token_positions, train_anchors,
    DEV_SEEDS, SEALED_V46_SEEDS,
)
from mentra.native_factor_sidecar import predicted_factors, task_laws
from torch import nn

ORIGINAL_ORDER = (1, 2, 3, 4, 5, 6)
REVERSED_ORDER = (6, 5, 4, 3, 2, 1)
MODES = ('original', 'reversed', 'alternating')
SOURCE_STEPS = 200
READER_STEPS = 50


def transported(row, mode):
    """Permute ONLY input token positions 1..6; preserve endpoints and semantics.

    Alternating layout switches by observed agent identity, invariant under all
    four provided interventions. No factor labels or task answers used.
    """
    if mode not in MODES:
        raise ValueError('UNKNOWN_LAYOUT')
    row = tuple(int(v) for v in row)
    if len(row) != 8:
        raise ValueError('BAD_INPUT_SHAPE')
    if mode == 'original':
        return row
    if mode == 'alternating':
        if row[1] not in (2, 3):
            raise ValueError('UNRECOGNIZED_VOICE_TOKEN')
        agent_token = row[2] if row[1] == 2 else row[4]
        if (agent_token - 16) % 2:
            return row
    return (row[0], *(row[p] for p in REVERSED_ORDER), row[7])


def transport_pools(transitions, feedback, mode):
    t = tuple((transported(b, mode), transported(a, mode), transported(c, mode), j)
              for b, a, c, j in transitions)
    f = tuple((transported(a, mode), transported(b, mode), j, eq)
              for a, b, j, eq in feedback)
    assert len(t) == 512 and len(f) == 512
    assert all(x[0] == x[2] for x in t)
    return t, f



def cardinality_position_policy(transitions):
    """Conservative alternate locator: require exclusive change, tie by value count.

    Original V47 chooses the earliest high-contrast position, which may be a
    correlated noun-position swap. This alternate uses ONLY observed token
    identities from training action pairs and abstains if there is no single
    action-exclusive position. It is a DEVELOPMENT ablation, not native V47.
    """
    if not transitions:
        raise ValueError('EMPTY_ACTION_POOL')
    by_action = {j: [] for j in range(4)}
    for b, a, c, j in transitions:
        if type(j) is not int or j not in by_action or tuple(b) != tuple(c):
            raise ValueError('BAD_ACTION_TRIPLE')
        by_action[j].append((b, a))
    if any(not pairs for pairs in by_action.values()):
        raise ValueError('MISSING_ACTION')
    found = []
    for j in range(4):
        choices = []
        for pos in range(1,7):
            positive = sum(b[pos] != a[pos] for b,a in by_action[j])
            negative = sum(b[pos] != a[pos] for other in range(4) if other != j
                           for b,a in by_action[other])
            if positive == len(by_action[j]) and negative == 0:
                values = {v[pos] for b,a in by_action[j] for v in (b,a)}
                choices.append((len(values),pos))
        if not choices:
            raise ValueError('NO_UNAMBIGUOUS_SINGLE_ACTION_POSITION')
        ranked=sorted(choices)
        if len(ranked)>1 and ranked[0][0] == ranked[1][0]:
            raise ValueError('TIED_ACTION_POSITION_CARDINALITY')
        pos=ranked[0][1]
        if pos in found:
            raise ValueError('REPEATED_FACTOR_POSITION')
        found.append(pos)
    return tuple(found)


def recalibrate_reader(model, transitions, feedback, inferred):
    """Replace legacy feature location using extra unlabeled calibration pass.

    The construction above ALREADY performs a legacy calibration pass. This
    additional pass is billed and no measured scores are optimized here.
    """
    if len(set(inferred)) != 4 or any(p not in range(1,7) for p in inferred):
        raise ValueError('BAD_DISCOVERED_POSITIONS')
    input_rows = sorted({tuple(row) for rec in transitions for row in rec[:2]} |
                        {tuple(row) for rec in feedback for row in rec[:2]})
    with torch.no_grad():
        n=model.native
        n.eval()
        x=torch.tensor(input_rows,dtype=torch.long)
        t=x.clone();t[:,-1]=0
        z=n.final_norm(n.blocks(n.token_embedding(t) +
                                n.position_embedding(torch.arange(8))[None]))
        f=z[:,list(inferred)]
        model.positions=tuple(inferred)
        model.feature_mean=f.mean(0)
        model.feature_scale=f.std(0,unbiased=False).clamp_min(.01)
    model.extra_calibration_passes=1
    return model


def target_state(row):
    """SCORING ONLY. Never call from factor training or selecting layouts."""
    return (int(row.voice), int(row.verb % 2), int(row.negative), int(row.past))


def evaluate(model, rows, mode):
    """Decode inputs first; compare to hidden factor truth only AFTER training."""
    xs = torch.tensor([transported(r.tokens(), mode) for r in rows], dtype=torch.long)
    return predicted_factors(model, xs)


def scores(model, rows, mode):
    z = {part: evaluate(model, items, mode) for part, items in rows.items()}
    truth = torch.tensor([target_state(r) for r in rows['test']], dtype=torch.long)
    pred = z['test']
    factor_correct = [max(int((pred[:,j] == truth[:,j]).sum()),
                          int((pred[:,j] != truth[:,j]).sum())) for j in range(4)]
    task_stages, _, _ = task_laws(z, rows, 0)
    return {
        'factor_correct_up_to_sign': factor_correct,
        'factor_denominator_each': len(rows['test']),
        'complete_chain': all(stage['coverage'] == 128 and stage['right'] >= 122
                              for stage in task_stages),
        'new_correct': sum(s['right'] for s in task_stages[1:]),
        'new_covered': sum(s['coverage'] for s in task_stages[1:]),
        'new_possible': 640,
        'stages': task_stages,
    }


def run(seed):
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('DEVELOPMENT_SEEDS_ONLY')
    torch.set_num_threads(2)
    rows = {p: v46.examples(seed, p) for p in ('train', 'val', 'test')}
    old = {p: tensors(rows[p], 0) for p in rows}
    initial = RoutedMentra(seed)
    initial.add_route(seed, 0)
    source = copy.deepcopy(initial)
    first, _ = learn(source, 0, old['train'], old['val'], seed, 0, SOURCE_STEPS, True)
    source_hash = digest(source.native.parameters())
    source_score = correct(source, old['test'], 0)
    actions = v46.action_triplets(seed, rows['train'])
    verifier = v46.verifier_pairs(seed, rows['train'])
    v46.validate_feedback(verifier, rows['train'])
    results = {}
    orig_reader = None
    for mode in MODES:
        transitions, feedback = transport_pools(actions, verifier, mode)
        try:
            inferred = infer_token_positions(transitions)
        except (ValueError, RuntimeError) as exc:
            results[mode] = {'failed_closed': type(exc).__name__ + ':' + str(exc),
                             'actions': len(transitions), 'verifier_bits': len(feedback)}
            continue
        results[mode] = {'inferred_factor_positions': list(inferred), 'actions': len(transitions),
                         'verifier_bits': len(feedback)}
        try:
            card_positions = cardinality_position_policy(transitions)
            results[mode]['cardinality_positions']=list(card_positions)
        except ValueError as exc:
            card_positions = None
            results[mode]['cardinality_refusal']=str(exc)
        for pre in (True, False):
            if mode == 'original' and not pre:
                continue  # Scratch control needed only for changed-layout comparisons.
            arm = 'pretrained' if pre else 'scratch'
            base = copy.deepcopy(source if pre else initial)
            model = NativeNormalizedActionReader(base, seed, transitions, feedback)
            assert tuple(inferred) == model.positions
            costs = train_anchors(model, transitions, feedback, seed, steps=READER_STEPS)
            results[mode][arm] = {'score': scores(model, rows, mode),
                                   'training': costs, 'source_steps': 200 if pre else 0}
            if mode == 'reversed' and card_positions is not None:
                fresh_base=copy.deepcopy(source if pre else initial)
                revised=NativeNormalizedActionReader(fresh_base,seed,transitions,feedback)
                recalibrate_reader(revised,transitions,feedback,card_positions)
                revised_costs=train_anchors(revised,transitions,feedback,seed,steps=READER_STEPS)
                results[mode][arm+'_cardinality']={'score':scores(revised,rows,mode),
                    'training':revised_costs,'source_steps':200 if pre else 0,
                    'additional_unlabeled_calibration_passes':1}
            if mode == 'original' and pre:
                orig_reader = model
    if orig_reader is not None:
        results['reversed']['frozen_reader_shifted_no_factor_updates'] = scores(orig_reader, rows, 'reversed')
        results['alternating']['frozen_reader_shifted_no_factor_updates'] = scores(orig_reader, rows, 'alternating')
    if digest(source.native.parameters()) != source_hash:
        raise AssertionError('SOURCE_WEIGHTS_MUTATED')
    if correct(source, old['test'], 0) != source_score:
        raise AssertionError('OLD_SKILL_CHANGED')
    return {'seed': seed, 'source_correct': source_score, 'source_mastery_checkpoint': first,
            'source_digest_unchanged': True, 'results': results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    if not args.seeds or len(args.seeds) != len(set(args.seeds)) or any(s not in DEV_SEEDS for s in args.seeds):
        raise ValueError('DEVELOPMENT_ONLY_NO_PROTECTED_SEEDS')
    records = [run(s) for s in args.seeds]
    data = {'study': 'V47_SYNTHETIC_POSITION_REORDER_DEV', 'seeds': args.seeds,
            'modes': {'original':list(ORIGINAL_ORDER), 'reversed':list(REVERSED_ORDER),
                      'alternating':'original or reversed, based on observed agent parity'},
            'records': records,
            'environment': {'python':platform.python_version(),'torch':torch.__version__,
                            'threads':torch.get_num_threads()},
            'restrictions': ['Development seeds ONLY', 'Original native source trained on ORIGINAL token order',
                             'All train/eval row identities retained; only token positions permuted',
                             'Hidden factor bits used solely for posthoc factor accuracy',
                             'Old AGENT source weights frozen during reader adaptation',
                             'Original 512 action-ID records and 512 verifier bits reused for each retraining',
                             'Factor orientations accepted only up to sign in diagnostic',
                             'Affine GF(2) rule solver engineered',
                             'No proof of natural-language, novel vocabulary or cheaper cumulative transfer']}
    p = Path(args.output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    for rec in records:
        small={mode:{arm:{'factors':val['score']['factor_correct_up_to_sign'],
                           'correct':val['score']['new_correct'],'covered':val['score']['new_covered']}
                           for arm,val in record.items() if isinstance(val,dict) and 'score' in val}
                 for mode,record in rec['results'].items()}
        print(json.dumps({'seed':rec['seed'],'outcomes':small},sort_keys=True),flush=True)

if __name__ == '__main__':
    main()
