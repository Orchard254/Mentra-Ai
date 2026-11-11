"""V46 DEV-ONLY MKLDNN source/factor/evaluation phase-isolation study.

Does NOT certify historical Python/PyTorch compatibility. All observations
are from the exact GitHub V46 dependency subset in the executing runtime.
Never evaluates V46 reserved/fresh seeds.
"""
from __future__ import annotations

import argparse
import copy
import json
import hashlib
import platform
from pathlib import Path

import torch
from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import RoutedMentra, correct, digest, learn, tensors
from mentra.native_lora_factors import (
    NativeAttentionLoRAFactors, factor_accuracy, predicted_factors, task_laws,
)

# Keep the experiment narrow: this is the development seed that disagrees with
# the archived historical V46 baseline, not an opportunity to tune new seeds.
ALLOWED_SEEDS = (64703,)
# Research source lock: all relevant native modules from GitHub commit 73b9e5f.
# Any future code modification requires rerunning and re-auditing this experiment.
LOCKED_BLOBS = {
    'mentra/__init__.py': '8a66cbdcfe157adf51bf0b80a1b755be72276e57',
    'mentra/tokenizer.py': '064298cd83a4a005db1e4841ffebf7396ecea820',
    'mentra/model.py': 'ccd3fa1e626a4438bfa4b4417a3b61a0608731ed',
    'mentra/native_relational_chain.py': 'c0a01d17c0fa1a23eeea762081b0f8932aad4616',
    'mentra/factor_transfer.py': 'b953eeca0c9bf70c76d8b9ef80d7763b781ccaa6',
    'mentra/interventional_graph.py': '15793fc1bcfa0f75a81a2a8a7904d7301facc36f',
    'mentra/native_intervention_factors.py': 'f80c17a8bc971a841eee040618ee906492041ceb',
    'mentra/native_factor_sidecar.py': '0a2d90dc24689691074e65852d21c5544689c146',
    'mentra/native_lora_factors.py': 'c925c7f6c1eaaf6111822c2f9332a5f117693fab',
    'mentra/native_verifier_feedback_v46.py': 'c5b718c71f11665702692fc444f6be980ea2c41d',
}


def verify_locked_sources(root: Path) -> dict:
    checked = {}
    for relative, expected in LOCKED_BLOBS.items():
        data = (root / relative).read_bytes()
        digest = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        if digest != expected:
            raise AssertionError('V46_SOURCE_GIT_BLOB_MISMATCH:' + relative)
        checked[relative] = digest
    return checked


def validate_seed(seed: int) -> None:
    if type(seed) is not int or seed not in ALLOWED_SEEDS or seed in v46.FRESH_SEEDS:
        raise ValueError('V46_BACKEND_DIAGNOSTIC_DEV_64703_ONLY')


def summarize(records: list[dict]) -> dict:
    """Characterize sensitivity without labelling any backend as 'correct'."""
    if len(records) != 8 or len({(r['source_mkldnn'], r['factor_mkldnn'], r['eval_mkldnn'])
                                  for r in records}) != 8:
        raise ValueError('EXPECTED_ALL_2x2x2_BACKEND_PHASES')
    scores = lambda **flags: {(r['new_correct'], r['new_covered']) for r in records
                              if all(r[key] == value for key, value in flags.items())}
    source_on = scores(source_mkldnn=True)
    source_off = scores(source_mkldnn=False)
    return {
        'source_on_scores': [list(v) for v in sorted(source_on)],
        'source_off_scores': [list(v) for v in sorted(source_off)],
        'phase_isolation_observed': len(source_on) == 1 and len(source_off) == 1
            and source_on != source_off,
        'source_training_hash_differs': len({r['source_native_sha256'] for r in records}) == 2,
        'factor_phase_changes_scores_within_source_state': any(
            len(scores(source_mkldnn=value, eval_mkldnn=eval_mode)) > 1
            for value in (True, False) for eval_mode in (True, False)),
        'evaluation_phase_changes_scores_within_source_state': any(
            len(scores(source_mkldnn=value, factor_mkldnn=factor_mode)) > 1
            for value in (True, False) for factor_mode in (True, False)),
    }


def run(seed: int = 64703) -> dict:
    validate_seed(seed)
    source_blobs = verify_locked_sources(Path(__file__).resolve().parents[1])
    previous_backend = torch.backends.mkldnn.enabled
    previous_threads = torch.get_num_threads()
    records = []
    try:
        torch.set_num_threads(2)
        rows = {part: v46.examples(seed, part) for part in ('train', 'val', 'test')}
        source_data = {part: tensors(rows[part], 0) for part in rows}
        transitions = v46.action_triplets(seed, rows['train'])
        feedback = v46.verifier_pairs(seed, rows['train'])
        v46.validate_feedback(feedback, rows['train'])
        for source_mkldnn in (True, False):
            torch.backends.mkldnn.enabled = source_mkldnn
            initial = RoutedMentra(seed)
            initial.add_route(seed, 0)
            source = copy.deepcopy(initial)
            first, _ = learn(source, 0, source_data['train'], source_data['val'], seed,
                             0, v46.SOURCE_STEPS, True)
            val = correct(source, source_data['val'], 0)
            test = correct(source, source_data['test'], 0)
            if first is None or val < 92 or test != 128:
                raise AssertionError('SOURCE_MASTERY_NOT_REPRODUCED')
            source_native_sha = digest(source.native.parameters())
            source_route_sha = digest(source.route_params(0))
            for factor_mkldnn in (True, False):
                torch.backends.mkldnn.enabled = factor_mkldnn
                base = copy.deepcopy(source)
                model = NativeAttentionLoRAFactors(base, seed, rank=4)
                v46.fit_with_feedback(model, transitions, feedback, seed,
                                      v46.FACTOR_STEPS, use_feedback=True)
                factor_sha = digest(p for p in model.parameters() if p.requires_grad)
                for eval_mkldnn in (True, False):
                    torch.backends.mkldnn.enabled = eval_mkldnn
                    factors = {part: predicted_factors(
                        model, torch.tensor([r.tokens() for r in data], dtype=torch.long))
                               for part, data in rows.items()}
                    stages, _, _ = task_laws(factors, rows, seed)
                    audit = factor_accuracy(model, rows['test'])
                    records.append({
                        'seed': seed,
                        'source_mkldnn': source_mkldnn,
                        'factor_mkldnn': factor_mkldnn,
                        'eval_mkldnn': eval_mkldnn,
                        'source_native_sha256': source_native_sha,
                        'source_route_sha256': source_route_sha,
                        'factor_trainable_sha256': factor_sha,
                        'source_validation_correct': val,
                        'source_test_correct': test,
                        'new_correct': sum(s['right'] for s in stages[1:]),
                        'new_covered': sum(s['coverage'] for s in stages[1:]),
                        'new_possible': 640,
                        'factor_accuracy_up_to_sign': audit['individual_correct_up_to_sign'],
                        'stages': stages,
                        'factor_state_diagnostic_only': True,
                    })
        return {
            'study': 'V46_BACKEND_PHASE_ISOLATION_DEV', 'seed': seed,
            'environment': {'python': platform.python_version(),
                            'torch': torch.__version__, 'cpu_threads': 2},
            'locked_source_git_blobs': source_blobs,
            'summary': summarize(records), 'records': records,
            'sealed_evaluations': 0,
            'limitations': [
                'Uses current runtime; cannot reproduce archived Python/PyTorch versions here',
                'Observes MKLDNN correlation, not all possible causes of historical mismatch',
                'Original synthetic action IDs, factor families, and eight task labels are given',
                'Does not establish V47 transfer superiority or shared-weight continual learning',
            ],
        }
    finally:
        torch.backends.mkldnn.enabled = previous_backend
        torch.set_num_threads(previous_threads)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=64703)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = run(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'seed': args.seed, 'environment': output['environment'],
                      'summary': output['summary'], 'output': str(args.output)}, sort_keys=True))


if __name__ == '__main__':
    main()
