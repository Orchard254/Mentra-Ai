"""Audit saved auxiliary binding checkpoints against the pre-registered fixed gates.

This is an audit, not an acceptance exam. It does not touch the accepted student and
does not support general-learning claims. It uses the ordinary sample() path and
reports one verdict per seed.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import torch
from mentra.artifacts.language import load, tokenizer_from_state, weights_digest
from mentra.evaluation.language import next_token_metrics
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.data.documents import windows
from category_relation_lesson import (EXAM_SEED, SEALED_NONCE, TRAIN_FORMS as CAT_FORMS,
                                      detailed_exam, make_patient_rows, make_twofact_items,
                                      build_category_rows)
from consolidate_lessons import load_prior_records
from context_facts import FORMS as CF_FORMS, PURPOSES, fact_rows
from semantic_roles import NOUNS as SN, role_rows
from theme_composition import THEMES
from two_hop_chaining_lesson import TRAIN_CHAIN_FORMS as HOP2_FORMS, build_chain_rows as build_2hop_rows
import negative_facts as nf
import role_generalization as rg
import auxiliary_binding_trainer as trainer
import novel_label_lesson as n
from three_hop_lesson import TRAIN_THIRD, build_3hop_rows, build_3hop_broken

BINDING_ACCURACY_BAR = 0.90
YES_RECALL_BAR = 0.95
NO_RECALL_BAR = 0.95
CONDITION_ACCURACY_BAR = 0.90
SANITY_BAR = 0.95
SEALED_BAR = 0.95
PARENT_LETTER_DELTA_BAR = 0.40

INVENTORY_PATH = ROOT / 'research/ACCEPTED_SKILL_INVENTORY.json'
INVENTORY = json.loads(INVENTORY_PATH.read_text())
LEDGER = ROOT / 'output/academy/ledger'

# Pre-registered in research/AUXILIARY_BINDING_OBJECTIVE_PLAN.md (lines 54-58).
# Each skill is anchored to a lesson_id in the accepted decision chain. A keyword
# mention in a research document is NOT evidence of acceptance: those documents
# also record rejected experiments and historical checkpoints.
SKILL_LESSONS = {
    'category': 'V2/comprehension/category-relation',
    'twohop': 'V2/comprehension/two-hop-chaining',
    'threehop': 'V2/comprehension/three-hop-integration',
    'threehop_broken': 'V2/comprehension/three-hop-integration',
    'abstain': 'V2/comprehension/abstention-contrast',
    'patient': 'V2/comprehension/uncertainty-repair',
    'twofact': 'V2/comprehension/verify',
    'agent': 'V2/meaning/roles',
    'facts': 'V2/comprehension/facts',
}


def accepted_lineage() -> tuple[tuple[dict, ...], str | None]:
    """Verified suffix of the accepted decision chain, oldest first.

    Fails closed if accepted.json differs from its own head decision record, or on
    a rejected node, a digest/filename mismatch, a broken parent checkpoint link
    or a cycle. The root initialization decision predates this ledger directory;
    if that file is absent we stop and report the gap instead of claiming a
    complete chain.
    """
    head = json.loads((LEDGER / 'accepted.json').read_text())
    assert head['status'] == 'accepted_development', 'accepted head is not accepted'
    head_path = LEDGER / ('decision-' + head['digest'] + '.json')
    assert head_path.is_file(), 'accepted head has no decision record'
    assert json.loads(head_path.read_text()) == head, \
        'accepted.json does not match its head decision record'
    records = [head]
    seen = {head['digest']}
    gap = None
    while True:
        previous = records[-1].get('previous_decision_digest')
        if not previous:
            break
        path = LEDGER / ('decision-' + previous + '.json')
        if not path.is_file():
            gap = previous
            break
        assert previous not in seen, 'accepted decision chain contains a cycle'
        seen.add(previous)
        parent = json.loads(path.read_text())
        assert parent['status'] == 'accepted_development', \
            f'accepted chain contains a rejected decision: {previous}'
        assert parent['digest'] == previous, 'decision digest does not match its filename'
        assert records[-1]['parent_checkpoint_sha256'] == parent['checkpoint_sha256'], \
            f'parent checkpoint link broken at {previous}'
        records.append(parent)
    return tuple(reversed(records)), gap


def derive_accepted_skills() -> tuple[str, ...]:
    """Skills whose pre-registered lesson appears in the verified accepted lineage."""
    records, _gap = accepted_lineage()
    lessons = {record['lesson_id'] for record in records}
    return tuple(sorted(name for name, lesson in SKILL_LESSONS.items()
                        if lesson in lessons))


def expected_prior_exams() -> tuple[str, ...]:
    """Accepted-skill inventory anchored to ledger lineage; fail closed on missing evidence."""
    ledger = json.loads((LEDGER / 'accepted.json').read_text())
    assert ledger['weights_sha256'] in INVENTORY['scope'], 'skill inventory scope mismatch'
    assert 'output/academy/ledger/accepted.json' in INVENTORY['authoritative_lineage_sources'], \
        'skill inventory does not cite the accepted ledger'
    assert derive_accepted_skills() == tuple(sorted(INVENTORY['skills'])), \
        'accepted-skill inventory does not match the accepted ledger lineage'
    exams = []
    for source in INVENTORY['authoritative_lineage_sources']:
        path = LEDGER / 'accepted.json' if source == 'output/academy/ledger/accepted.json' else ROOT / source
        assert path.is_file(), f'missing authoritative lineage source {source}'
    for name, entry in INVENTORY['skills'].items():
        assert entry.get('lesson_id') == SKILL_LESSONS[name], \
            f'accepted skill {name} is not anchored to its pre-registered lesson'
        exam = entry.get('exam')
        assert isinstance(exam, str) and exam, f'no exam mapped for accepted skill {name}'
        evidence = ROOT / entry['evidence']
        assert evidence.is_file(), f'missing evidence for accepted skill {name}'
        text = evidence.read_text(errors='replace').lower()
        tokens = entry.get('verify_tokens') or []
        assert tokens and any(token.lower() in text for token in tokens), \
            f'accepted skill {name} not verified in cited evidence'
        exams.append(exam)
    assert tuple(sorted(exams)) == tuple(sorted(SKILL_LESSONS)), \
        'prior exams are not in one-to-one correspondence with accepted skills'
    return tuple(sorted(exams))


def binding_rows(vocab, count, split='train'):
    return n.build_binding_rows(vocab, n.COMPLETE_TRAIN_FORMS, split, count, 27182)


def build_prior_exams() -> dict:
    """All prior accepted-skill exams used by the novel-label lesson."""
    rng = __import__('random').Random(606)
    all_pairs = [(a, b) for a in SN for b in SN if a != b]
    rng.shuffle(all_pairs)
    patient_pairs = [rng.sample(SN, 2) for _ in range(60)]
    words = sorted({w for ws in THEMES.values() for w in ws})
    facts = [(s, p, f) for s in words for p in PURPOSES for f in range(len(CF_FORMS))][1800:1860]
    return {
        'twohop': build_2hop_rows(SEALED_NONCE, HOP2_FORMS, 'development', EXAM_SEED, 80),
        'category': build_category_rows(SEALED_NONCE, CAT_FORMS, 'development', EXAM_SEED, 80),
        'threehop': build_3hop_rows(SEALED_NONCE, TRAIN_THIRD, 'development', EXAM_SEED, 80),
        'threehop_broken': build_3hop_broken(SEALED_NONCE, 'development', EXAM_SEED, 40),
        'patient': make_patient_rows(patient_pairs, 'development'),
        'abstain': rg.abstain_exam_rows(SN, 60, 'development', 'aux_ab', 707),
        'twofact': nf.build_mirrored(make_twofact_items(EXAM_SEED + 9, 60), 'development'),
        'agent': role_rows(all_pairs[800:830], 'development', agent_only=True),
        'facts': fact_rows(facts, 'development'),
    }


def audit_seed(path: Path, seed: int, arm: str, fingerprint: dict) -> dict:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(parent_state)
    parent_model = LanguageModel(LanguageConfig(**parent_state['config']))
    parent_model.load_state_dict(parent_state['model'], strict=True)

    checkpoint = torch.load(path / 'state.pt', map_location='cpu', weights_only=True)
    model = LanguageModel(LanguageConfig(**parent_state['config']))
    model.load_state_dict(checkpoint['model'], strict=True)
    verify_checkpoint_provenance(checkpoint, model, fingerprint, seed, arm)

    trainer.verify_vocabulary_isolation()
    train_rows = binding_rows(trainer.build_train_vocab(trainer.TRAIN_SEEDS[0]), 8)
    held_rows = binding_rows(n.FreshVocab(trainer.EXAM_VOCAB_SEEDS[0]), 8)
    sanity_rows = binding_rows(n.FreshVocab(trainer.EXAM_VOCAB_SEEDS[1]), 8, 'development')
    sealed_rows = binding_rows(n.FreshVocab(trainer.EXAM_VOCAB_SEEDS[2]), 8, 'sealed')

    train_exam = detailed_exam(model, tokenizer, train_rows)
    held_exam = detailed_exam(model, tokenizer, held_rows)
    sanity_exam = detailed_exam(model, tokenizer, sanity_rows)
    sealed_exam = detailed_exam(model, tokenizer, sealed_rows)
    parent_exam = detailed_exam(parent_model, tokenizer, held_rows)
    prior_exams = build_prior_exams()
    prior_scores = {name: detailed_exam(model, tokenizer, rows)['exact_accuracy']
                    for name, rows in prior_exams.items()}
    assert tuple(sorted(prior_scores)) == expected_prior_exams(), \
        'prior retention coverage does not match accepted-skill inventory'
    all_prior_retention_measured = min(prior_scores.values()) >= 0.95

    conditions = defaultdict(list)
    for row in held_rows:
        parts = row['family'].split(':')
        condition = ':'.join(parts[2:5]) if len(parts) >= 5 else row['family']
        conditions[condition].append(row)
    condition_acc = min(
        detailed_exam(model, tokenizer, group)['exact_accuracy']
        for group in conditions.values()
    ) if conditions else 0.0

    prior_rows = load_prior_records(parent_state)
    prior_win = windows(prior_rows, tokenizer, 64, split='development')
    parent_letter = next_token_metrics(parent_model, prior_win)
    candidate_letter = next_token_metrics(model, prior_win)
    letter_delta = candidate_letter['loss'] - parent_letter['loss']

    passed = (
        held_exam['exact_accuracy'] >= BINDING_ACCURACY_BAR and
        held_exam['yes_recall'] >= YES_RECALL_BAR and
        held_exam['no_recall'] >= NO_RECALL_BAR and
        condition_acc >= CONDITION_ACCURACY_BAR and
        sanity_exam['exact_accuracy'] >= SANITY_BAR and
        sealed_exam['exact_accuracy'] >= SEALED_BAR and
        all_prior_retention_measured and
        letter_delta <= PARENT_LETTER_DELTA_BAR
    )
    return {
        'seed': seed,
        'path': str(path),
        'train_exact_accuracy': train_exam['exact_accuracy'],
        'held_exact_accuracy': held_exam['exact_accuracy'],
        'held_yes_recall': held_exam['yes_recall'],
        'held_no_recall': held_exam['no_recall'],
        'condition_accuracy_min': round(condition_acc, 4),
        'sanity_exact_accuracy': sanity_exam['exact_accuracy'],
        'sealed_exact_accuracy': sealed_exam['exact_accuracy'],
        'parent_held_exact_accuracy': parent_exam['exact_accuracy'],
        'parent_letter_loss': round(parent_letter['loss'], 4),
        'candidate_letter_loss': round(candidate_letter['loss'], 4),
        'letter_loss_delta': round(letter_delta, 4),
        'all_prior_retention_measured': all_prior_retention_measured,
        'prior_scores': {k: round(v, 4) for k, v in sorted(prior_scores.items())},
        'pass': bool(passed),
        'status': 'PASS' if passed else 'FAIL',
        'gates': {
            'binding_accuracy>=0.90': held_exam['exact_accuracy'] >= BINDING_ACCURACY_BAR,
            'yes_recall>=0.95': held_exam['yes_recall'] >= YES_RECALL_BAR,
            'no_recall>=0.95': held_exam['no_recall'] >= NO_RECALL_BAR,
            'condition_accuracy>=0.90': condition_acc >= CONDITION_ACCURACY_BAR,
            'sanity>=0.95': sanity_exam['exact_accuracy'] >= SANITY_BAR,
            'sealed>=0.95': sealed_exam['exact_accuracy'] >= SEALED_BAR,
            'all_prior_retention>=0.95': all_prior_retention_measured,
            'letter_delta<=0.40': letter_delta <= PARENT_LETTER_DELTA_BAR,
        },
    }


def verify_arm_provenance(correct_dir: Path, control_dir: Path) -> dict:
    """Require actual saved fingerprints to be identical except the label mapping."""
    correct = json.loads((correct_dir / 'training-fingerprint.json').read_text())
    control = json.loads((control_dir / 'training-fingerprint.json').read_text())
    assert correct['random_labels'] is False
    assert control['random_labels'] is True
    for field in ('seeds', 'steps', 'lam', 'parent_checkpoint',
                  'parent_ledger_sha256', 'records_by_seed',
                  'trainer_sha256', 'tokenizer_sha256', 'optimizer'):
        assert correct[field] == control[field], f'arm fingerprint mismatch: {field}'
    return {
        'parent_ledger_sha256': correct['parent_ledger_sha256'],
        'seeds': list(correct['seeds']),
        'steps': correct['steps'],
        'lam': correct['lam'],
        'records_by_seed': correct['records_by_seed'],
        'trainer_sha256': correct['trainer_sha256'],
        'tokenizer_sha256': correct['tokenizer_sha256'],
        'optimizer': correct['optimizer'],
        'label_mapping_differs': True,
    }


def verify_checkpoint_provenance(checkpoint: dict, model, fingerprint: dict,
                                  seed: int, arm: str) -> dict:
    """Bind a loaded candidate checkpoint to the arm fingerprint before evaluation."""
    provenance = checkpoint.get('provenance')
    assert isinstance(provenance, dict), 'candidate has no provenance record'
    entry = fingerprint['records_by_seed'][str(seed)]
    expected = {
        'seed': seed,
        'arm': arm,
        'parent_ledger_sha256': fingerprint['parent_ledger_sha256'],
        'training_records_sha256': entry['sha256'],
        'trainer_sha256': fingerprint['trainer_sha256'],
        'tokenizer_sha256': fingerprint['tokenizer_sha256'],
        'steps': fingerprint['steps'],
        'lam': fingerprint['lam'],
        'learning_rate': fingerprint['optimizer']['learning_rate'],
        'batch_size': fingerprint['optimizer']['batch_size'],
        'clip_norm': fingerprint['optimizer']['clip_norm'],
        'weights_sha256': weights_digest(model),
    }
    for field, value in expected.items():
        assert provenance.get(field) == value, f'candidate provenance mismatch: {field}'
    return provenance


def compare_arms(results: list[dict], control_results: list[dict]) -> dict:
    """Paired adjudication: the correct arm must beat the random-label control."""
    if len(results) != len(control_results) or not results:
        raise ValueError('paired adjudication requires equal nonempty arm result lists')
    controls = {r['seed']: r for r in control_results}
    if set(controls) != {r['seed'] for r in results}:
        raise ValueError('paired adjudication requires identical seed sets')
    correct_mean = sum(r['held_exact_accuracy'] for r in results) / len(results)
    control_mean = sum(r['held_exact_accuracy'] for r in control_results) / len(control_results)
    correct_beats_control = sum(r['held_exact_accuracy'] > controls[r['seed']]['held_exact_accuracy']
                                for r in results)
    return {
        'correct_seed_passes': sum(r['pass'] for r in results),
        'control_seed_passes': sum(r['pass'] for r in control_results),
        'correct_mean_held': round(correct_mean, 4),
        'control_mean_held': round(control_mean, 4),
        'correct_beats_control_seeds': correct_beats_control,
        'correct_supports_mechanism': bool(
            correct_mean > control_mean and correct_beats_control >= 2),
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='output/auxiliary-binding-3seed')
    parser.add_argument('--control-dir', default=None,
                        help='random-label arm directory for paired adjudication')
    args = parser.parse_args()
    out = ROOT / args.dir
    fingerprint = json.loads((out / 'training-fingerprint.json').read_text())
    results = []
    for seed in trainer.TRAIN_SEEDS:
        result = audit_seed(out / f'seed-{seed}', seed, 'correct', fingerprint)
        results.append(result)
        print(json.dumps(result, sort_keys=True))
    passes = sum(r['pass'] for r in results)
    print('seed_passes=' + str(passes))
    print('minib_verdict=' + ('PASS' if passes >= 2 else 'FAIL'))
    if not args.control_dir:
        print('mechanism_adjudication=INCOMPLETE_NO_CONTROL_ARM')
    if args.control_dir:
        control_out = ROOT / args.control_dir
        print(json.dumps(verify_arm_provenance(out, control_out), sort_keys=True))
        control_fingerprint = json.loads((control_out / 'training-fingerprint.json').read_text())
        control_results = [audit_seed(control_out / f'seed-{seed}', seed, 'control',
                                      control_fingerprint) for seed in trainer.TRAIN_SEEDS]
        for result in control_results:
            print(json.dumps({**result, 'arm': 'random_label_control'}, sort_keys=True))
        print(json.dumps(compare_arms(results, control_results), sort_keys=True))


if __name__ == '__main__':
    main()
