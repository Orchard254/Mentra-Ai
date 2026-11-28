"""Bounded base-level binding lesson: 3 seeds x 2 arms, no promotion.

Preregistered in research/CONTRASTIVE_BINDING_LESSON_PLAN.md. Writes matched arm
fingerprints, verifies parent prerequisites, trains six candidates from the frozen
accepted parent, scores them with the unchanged fixed-gate evaluator and reports.
No canonical ledger write and no accepted-checkpoint change.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from category_relation_lesson import detailed_exam
import auxiliary_binding_trainer as trainer
import contrastive_binding_trainer as ct
import evaluate_auxiliary_candidates as evaluator

SEEDS = (27182, 314159, 271831)
STEPS = 900
LAM = 0.5
OUT = ROOT / 'output/contrastive-binding-lesson'
PREREQUISITES = ('category', 'twohop', 'threehop')
PREREQUISITE_BAR = 0.95


def ledger_sha() -> str:
    return hashlib.sha256((ROOT / 'output/academy/ledger/accepted.json').read_bytes()).hexdigest()


def write_fingerprint(parent_state: dict, random_labels: bool) -> Path:
    """Immutable matched fingerprint for one arm of the lesson."""
    arm = 'control' if random_labels else 'correct'
    path = OUT / arm / 'training-fingerprint.json'
    if path.exists():
        raise FileExistsError(f'refusing to overwrite evidence: {path}')
    by_seed = {}
    for seed in SEEDS:
        records = trainer.build_training_records(parent_state, seed)
        by_seed[str(seed)] = {
            'sha256': hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
            'count': len(records),
        }
    payload = {
        'schema': 'contrastive-lesson-fingerprint-v1', 'records_by_seed': by_seed,
        'seeds': list(SEEDS), 'steps': STEPS, 'lam': LAM, 'margin': ct.MARGIN,
        'parent_checkpoint': 'output/academy/ledger/accepted.json',
        'parent_ledger_sha256': ledger_sha(), 'trainer_sha256': ct.file_sha256(Path(ct.__file__)),
        'tokenizer_sha256': parent_state['tokenizer_sha256'],
        'optimizer': {'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0},
        'random_labels': random_labels,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    return path


def verify_prerequisites(parent_state: dict, tokenizer) -> dict[str, float]:
    """Fail closed unless the parent already knows the prerequisite skills."""
    model = LanguageModel(LanguageConfig(**parent_state['config']))
    model.load_state_dict(parent_state['model'], strict=True)
    model.eval()
    exams = evaluator.build_prior_exams()
    scores = {}
    for name in PREREQUISITES:
        scores[name] = detailed_exam(model, tokenizer, exams[name])['exact_accuracy']
        print(f'prerequisite {name}={scores[name]} bar={PREREQUISITE_BAR}', flush=True)
        if scores[name] < PREREQUISITE_BAR:
            raise AssertionError(f'prerequisite {name} below {PREREQUISITE_BAR}')
    return scores


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(parent_state)
    trainer.verify_vocabulary_isolation()
    verify_prerequisites(parent_state, tokenizer)
    correct_fp = write_fingerprint(parent_state, False)
    control_fp = write_fingerprint(parent_state, True)
    print(f'fingerprint_correct={correct_fp}', flush=True)
    print(f'fingerprint_control={control_fp}', flush=True)
    print(f'seeds={list(SEEDS)} steps={STEPS} lambda={LAM} margin={ct.MARGIN}', flush=True)
    print(json.dumps(evaluator.verify_arm_provenance(OUT / 'correct', OUT / 'control'),
                     sort_keys=True), flush=True)

    results: dict[str, list[dict]] = {'correct': [], 'control': []}
    for random_labels, arm in ((False, 'correct'), (True, 'control')):
        fingerprint = json.loads((OUT / arm / 'training-fingerprint.json').read_text())
        for seed in SEEDS:
            records = trainer.build_training_records(parent_state, seed)
            out = OUT / arm / f'seed-{seed}'
            if (out / 'state.pt').exists():
                raise FileExistsError(f'refusing to overwrite candidate: {out}')
            _model, pairs = ct.train_contrastive(
                records, tokenizer, parent_state, out, seed=seed, steps=STEPS,
                lam=LAM, random_labels=random_labels)
            result = evaluator.audit_seed(out, seed, arm, fingerprint)
            results[arm].append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
            print(f'arm={arm} seed={seed} contrastive_pairs={pairs}', flush=True)

    adjudication = evaluator.compare_arms(results['correct'], results['control'])
    print(json.dumps(adjudication, sort_keys=True), flush=True)
    passes = adjudication['correct_seed_passes']
    verdict = 'PASS' if passes == len(SEEDS) and adjudication['correct_supports_mechanism'] else 'FAIL'
    print(f'verdict={verdict} correct_seed_passes={passes}/{len(SEEDS)}', flush=True)
    print('promotion=NOT_PERMITTED_no_ledger_write', flush=True)
    print('accepted_sha256=' + trainer.file_sha256(trainer.LEDGER), flush=True)


if __name__ == '__main__':
    main()
