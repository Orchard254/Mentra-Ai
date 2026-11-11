"""V56 development-only native representation acquisition and TOTAL-cost audit.

Reuses exact V46/V47 repository source; no teacher factor-state labels enter
factor fitting. Protected 64801-64805 are blocked before any dataset access.
Unlike prior isolated checkpoints, evaluates an optimizer trajectory and its
matched scratch counterpart, including source-pretraining cost.
"""
from __future__ import annotations
import argparse
import copy
import json
import platform
import time
from pathlib import Path

DEV_SEEDS = (64701, 64702, 64703)
PRETRAINED_CHECKPOINTS = (0, 1, 5, 10, 20, 50, 100)
SCRATCH_CHECKPOINTS = (0, 1, 5, 10, 20, 50, 100, 200, 250)
SOURCE_STEPS = 200
SOURCE_BATCH = 32
FACTOR_BATCH = 64
ACTION_RECORDS = 512
VERIFIER_BITS = 512


def validate_seeds(seeds):
    if (not isinstance(seeds, (list, tuple)) or not seeds
            or len(set(seeds)) != len(seeds)
            or any(type(x) is not int or x not in DEV_SEEDS for x in seeds)):
        raise ValueError('DEVELOPMENT_SEEDS_ONLY_NO_PROTECTED_EVALUATION')
    return tuple(seeds)


def charge_cost(*, pretrained, steps, stages, training_seconds,
                source_seconds=0.0, source_qualified=False,
                graph_seconds=0.0, arm_seconds=None):
    """Fail closed against concealed source cost or inflated learning gains."""
    if (type(pretrained) is not bool or type(steps) is not int or steps < 0
            or not isinstance(stages, list) or len(stages) != 6
            or any(not isinstance(s, dict) for s in stages)
            or any(type(s.get('selected_teacher_labels')) is not int
                   or s['selected_teacher_labels'] < 0 for s in stages)
            or type(source_qualified) is not bool
            or type(training_seconds) not in (float, int)
            or type(source_seconds) not in (float, int)
            or training_seconds < 0 or source_seconds < 0
            or type(graph_seconds) not in (float,int) or graph_seconds < 0
            or (arm_seconds is not None and
                (type(arm_seconds) not in (float,int) or arm_seconds < 0))):
        raise ValueError('BAD_COST_EVIDENCE')
    if pretrained and not source_qualified:
        raise ValueError('UNQUALIFIED_SOURCE_CANNOT_CLAIM_TRANSFER')
    return {
        'source_optimizer_steps': SOURCE_STEPS if pretrained else 0,
        'factor_optimizer_steps': steps,
        'total_optimizer_steps': steps + (SOURCE_STEPS if pretrained else 0),
        'source_labeled_presentations': SOURCE_STEPS * SOURCE_BATCH if pretrained else 0,
        'action_triplet_requests': ACTION_RECORDS,
        'verifier_one_bit_requests': VERIFIER_BITS,
        'factor_state_truth_labels_supplied_to_optimizer': 0,
        'anchor_pseudo_presentations': 4 * steps * FACTOR_BATCH,
        'downstream_current_task_labels': sum(s['selected_teacher_labels'] for s in stages),
        'source_cpu_seconds_charged': float(source_seconds) if pretrained else 0.0,
        'factor_training_cpu_seconds': float(training_seconds),
        'total_training_cpu_seconds': float(training_seconds) + (float(source_seconds) if pretrained else 0.0),
        'graph_construction_cpu_seconds': float(graph_seconds),
        'arm_cpu_seconds_including_eval_and_calibration': None if arm_seconds is None else float(arm_seconds),
        'measured_partial_pipeline_cpu_seconds': None if arm_seconds is None else (
            float(arm_seconds) + float(graph_seconds)
            + (float(source_seconds) if pretrained else 0.0)),
        'old_task_labeled_rehearsal': 0,
    }


def run_development_seed(seed):
    validate_seeds((seed,))
    # Heavy imports only after seed authorization. These must be authentic repo
    # modules; avoid manually reconstructed fixtures for scientific results.
    import torch
    from mentra import native_verifier_feedback_v46 as v46
    from mentra.native_relational_chain import RoutedMentra, learn, tensors, correct, digest
    from mentra.native_factor_recovery_v47 import NativeNormalizedActionReader
    from mentra.native_factor_sidecar import predicted_factors, task_laws
    from mentra.verifier_graph_v47 import infer_verifier_anchors, graph_anchor_loss

    torch.set_num_threads(2)
    if not torch.backends.mkldnn.enabled:
        raise RuntimeError('V56_REQUIRES_MKLDNN_ENABLED_FOR_SOURCE_COMPARABILITY')
    rows = {part: v46.examples(seed, part) for part in ('train', 'val', 'test')}
    old = {part: tensors(items, 0) for part, items in rows.items()}
    initial = RoutedMentra(seed)
    initial.add_route(seed, 0)
    initial_hash = digest(initial.native.parameters())
    source = copy.deepcopy(initial)
    source_start = time.process_time()
    first_mastery, _ = learn(source, 0, old['train'], old['val'], seed, 0,
                             SOURCE_STEPS, True)
    source_seconds = time.process_time() - source_start
    source_qualified = first_mastery is not None and correct(source, old['val'], 0) >= 92
    if not source_qualified:
        raise AssertionError('SOURCE_PRETRAIN_NOT_QUALIFIED')
    source_old_test = correct(source, old['test'], 0)
    if source_old_test < 122:
        raise AssertionError('SOURCE_OLD_TASK_NOT_MASTERED')
    source_hash = digest(source.native.parameters())
    source_route_hash = digest(source.route_params(0))
    transitions = v46.action_triplets(seed, rows['train'])
    feedback = v46.verifier_pairs(seed, rows['train'])
    v46.validate_feedback(feedback, rows['train'])
    if len(transitions) != ACTION_RECORDS or len(feedback) != VERIFIER_BITS:
        raise AssertionError('UNEXPECTED_SUPERVISION_BUDGET')
    graph_start = time.process_time()
    anchors = infer_verifier_anchors(transitions, feedback)
    graph_seconds = time.process_time() - graph_start
    outcomes = {}
    for arm in ('pretrained', 'scratch'):
        pretrained = arm == 'pretrained'
        arm_start = time.process_time()
        base = copy.deepcopy(source if pretrained else initial)
        native_hash_before = digest(base.native.parameters())
        model = NativeNormalizedActionReader(base, seed, transitions, feedback)
        params = [p for p in model.parameters() if p.requires_grad]
        if sum(p.numel() for p in params) != 100:
            raise AssertionError('READOUT_CAPACITY_UNEXPECTED')
        optimizer = torch.optim.AdamW(params, lr=.012, weight_decay=0)
        checkpoints = PRETRAINED_CHECKPOINTS if pretrained else SCRATCH_CHECKPOINTS
        elapsed_train = 0.0
        records = []
        for step in range(checkpoints[-1] + 1):
            if step in checkpoints:
                model.eval()
                with torch.no_grad():
                    factors = {
                        part: predicted_factors(model, torch.tensor(
                            [s.tokens() for s in part_rows], dtype=torch.long))
                        for part, part_rows in rows.items()
                    }
                    stages, _, _ = task_laws(factors, rows, seed)
                cost = charge_cost(pretrained=pretrained, steps=step,
                                   stages=stages, training_seconds=elapsed_train,
                                   source_seconds=source_seconds,
                                   source_qualified=source_qualified,
                                   graph_seconds=graph_seconds,
                                   arm_seconds=time.process_time()-arm_start)
                records.append({
                    'factor_steps': step,
                    'new_correct': sum(x['right'] for x in stages[1:]),
                    'new_covered': sum(x['coverage'] for x in stages[1:]),
                    'new_possible': 640,
                    'complete_chain': all(x['coverage'] == 128 and x['right'] >= 122
                                          for x in stages),
                    'stage_scores': [dict(right=x['right'], coverage=x['coverage'],
                                          selected_teacher_labels=x['selected_teacher_labels'])
                                     for x in stages],
                    'cost': cost,
                })
            if step == checkpoints[-1]:
                break
            model.train()
            start = time.process_time()
            loss = graph_anchor_loss(model, anchors, batch_size=FACTOR_BATCH,
                                     seed=seed * 1009 + step)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            elapsed_train += time.process_time() - start
        if digest(base.native.parameters()) != native_hash_before:
            raise AssertionError('FROZEN_SOURCE_WEIGHTS_MODIFIED')
        outcomes[arm] = {'checkpoints': records,
                         'initial_native_digest': native_hash_before,
                         'readout_trainable_parameters': 100,
                         'position_features': list(model.positions),
                         'calibration_rows': model.unlabeled_calibration_states}
    if (digest(source.native.parameters()) != source_hash
            or digest(source.route_params(0)) != source_route_hash
            or correct(source, old['test'], 0) != source_old_test
            or digest(initial.native.parameters()) != initial_hash):
        raise AssertionError('OLD_SOURCE_RETENTION_OR_INITIAL_WEIGHTS_CHANGED')
    return {'seed': seed,
            'source_qualified': source_qualified,
            'source_old_test_correct': source_old_test,
            'source_pretraining_seconds': source_seconds,
            'source_native_digest': source_hash,
            'source_route_digest': source_route_hash,
            'source_preserved_by_freezing': True,
            'factor_supervision': {'action_triplets': len(transitions),
                                   'verifier_bits': len(feedback),
                                   'direct_factor_state_labels': 0},
            'outcomes': outcomes}


def run_study(seeds=DEV_SEEDS):
    selected = validate_seeds(tuple(seeds))
    records = [run_development_seed(s) for s in selected]
    return {'experiment': 'V56_NATIVE_PRETRAINED_VS_SCRATCH_ACQUISITION_CURVES',
            'status': 'development_only',
            'seeds': list(selected),
            'environment': {'python': platform.python_version(),
                            'torch': __import__('torch').__version__,
                            'mkldnn_enabled': __import__('torch').backends.mkldnn.enabled,
                            'torch_threads': __import__('torch').get_num_threads()},
            'records': records,
            'limits': [
                'All three seeds repeatedly used for development; NOT fresh confirmation',
                'No protected 64801-64805 seeds',
                'Factor labels remain absent; 512 action IDs and 512 verifier bits supplied',
                'Pretraining source teacher labels and optimizer steps charged in total cost',
                'Frozen source path and no old-label rehearsal are NOT shared-weight continual learning',
                'Engineered GF(2) six-skill rules and fixed synthetic grammar supplied',
                'Up-to-sign probe results NOT used as training targets',
                'Source vs scratch 100-parameter native-head architectures matched',
                'Snapshots are training observations, not separate fresh replication',
                'Runtime-specific results do not resolve historical Python/Torch discrepancy'
            ]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', nargs='+', type=int, default=list(DEV_SEEDS))
    p.add_argument('--output', required=True)
    a = p.parse_args()
    results = run_study(a.seeds)
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'seeds':results['seeds'],
                      'last': [{k:{'right':v['checkpoints'][-1]['new_correct'],
                                  'covered':v['checkpoints'][-1]['new_covered'],
                                  'cost':v['checkpoints'][-1]['cost']['total_optimizer_steps']}
                                   for k,v in r['outcomes'].items()}
                               for r in results['records']]}, sort_keys=True))

if __name__ == '__main__':
    main()
