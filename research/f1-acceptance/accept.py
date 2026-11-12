"""Activate and verify Mentra's first officially accepted F1 checkpoint.

Owner decision recorded in GitHub issue #80 (Orchard254, 2026-11-12): the
F1/CODE candidate (N1 experiment, student seed 20261112) is approved for
official acceptance as the first accepted student checkpoint. Issue #80 pins
the original candidate's file and weight digests; this script refuses to do
anything unless every pinned digest and the committed development/confirmation
evidence agree exactly.

Steps performed by the default run:

1. Verify the **original, unmodified** candidate (read-only): file digest,
   strict schema load, preregistered model config, recomputed weight
   fingerprint, `officially_accepted: false`, and cross-checks against the
   committed development and frozen-confirmation evidence.
2. Create a separate, immutable accepted artifact through the same strict
   checkpoint serializer (`atomic_torch_save`): identical weights, optimizer
   state and step; only the `foundation` acceptance metadata changes
   (`officially_accepted: true`, accepted lesson id, explicit owner approval
   reference, exact lineage `parent=null`, evidence digests). The original
   candidate is never modified.
3. Independently reload the accepted artifact (`load_checkpoint` +
   `model_from_checkpoint`); verify schema, config, weight fingerprint,
   acceptance flag and evidence linkage. The weight fingerprint must not change.
4. Write the durable acceptance manifest (`acceptance-manifest.json`, no
   weight bytes) with the digests and the backup/restore method.

The accepted artifact is written outside Git (`output/accepted/`, ignored);
Git carries only the manifest and this tool. Refuses to overwrite an existing
accepted artifact or manifest; `--verify` is read-only and fails closed on a
missing, unreadable, wrong-schema or mismatched manifest (any expected entry
field or embedded evidence digest): exit 2, never success.

    python research/f1-acceptance/accept.py            # steps 1-4
    python research/f1-acceptance/accept.py --verify   # read-only checks

Exits 0 on success; exits 2 on any verification failure, including a
missing/unreadable/mismatched acceptance manifest.
"""
import argparse
import hashlib
import json
import stat
from dataclasses import asdict
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import (atomic_torch_save, file_sha256,
                                          load_checkpoint, model_from_checkpoint,
                                          model_weight_sha256)
from mentra.modeling.transformer import ModelConfig

REPO = Path(__file__).resolve().parents[2]
CANDIDATE = REPO / 'output' / 'f1-qualification' / 'candidate-seed-20261112.pt'
ACCEPTED = REPO / 'output' / 'accepted' / 'f1-code-seed-20261112.pt'
DEV_EVIDENCE = REPO / 'research' / 'f1-qualification' / 'evidence' / 'results.json'
CONFIRM_EVIDENCE = REPO / 'research' / 'f1-confirmation' / 'evidence' / 'results.json'
CONFIRM_PROTOCOL = REPO / 'research' / 'f1-confirmation' / 'evidence' / 'protocol.json'
MANIFEST = REPO / 'research' / 'f1-acceptance' / 'acceptance-manifest.json'

EXPECTED = {
    'candidate_file_sha256': '1b009e21b42a00fb7621ecef0ead8d73cfa0ca942381b9d220e48c1d84b95ec9',
    'initial_weights_sha256': 'be5a2498a139b92c887a423d7ae606a3e05aa71eb0af2e187f3f0060a3d53616',
    'final_weights_sha256': 'ee76ca7a59cfdcde92a3bbd43709e11ef76e09e5f0bd8c1e2ede3a2f52a325ea',
    'student_seed': 20261112,
    'lesson': 'code',
    'accepted_lesson_id': 'F1/CODE',
    'configuration': asdict(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2)),
}
OWNER_APPROVAL = 'github issue #80 (Orchard254, 2026-11-12): APPROVED FOR OFFICIAL F1 CHECKPOINT ACCEPTANCE'
MAIN_MERGE = '9760cbb48ba9a90c591d1644b56d214f5cfaef90'


def evidence_sha256(path) -> str:
    """Digest of a committed *text* evidence file.

    Text files are stored in Git LF-normalized, so hashing raw working-tree
    bytes makes the digest differ between a Windows checkout and a fresh
    clone. The canonical evidence digest is the SHA-256 of the CRLF->LF
    normalized file, which equals the committed blob digest. Binary
    artifacts (``.pt``) are never normalized; they use ``file_sha256``.
    """
    return file_sha256_lf(path)


def file_sha256_lf(path) -> str:
    """Digest of a committed *text* file: CRLF→LF normalized (equals the
    committed LF blob digest regardless of the local worktree's line endings)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def fail(message):
    print(json.dumps({'ok': False, 'error': message}))
    raise SystemExit(2)


def check_original(results):
    if not CANDIDATE.is_file():
        fail(f'candidate not found: {CANDIDATE}')
    actual = file_sha256(CANDIDATE)
    results['original_file_sha256'] = actual
    if actual != EXPECTED['candidate_file_sha256']:
        fail(f'candidate file digest mismatch: {actual}')
    checkpoint = load_checkpoint(CANDIDATE)
    config = dict(checkpoint['config'])
    results['configuration'] = config
    if config != EXPECTED['configuration']:
        fail(f'candidate config mismatch: {config}')
    foundation = checkpoint.get('foundation') or {}
    if foundation.get('officially_accepted') is not False:
        fail('candidate does not record officially_accepted=false; refusing to promote')
    if foundation.get('parent_sha256') is not None:
        fail('candidate records a non-null parent; expected the first lineage root')
    model = model_from_checkpoint(checkpoint, torch.device('cpu'))
    fingerprint = model_weight_sha256(model)
    results['weight_sha256'] = fingerprint
    if fingerprint != EXPECTED['final_weights_sha256']:
        fail(f'weight fingerprint mismatch: {fingerprint}')
    if foundation.get('final_weights_sha256') != fingerprint:
        fail('declared final_weights_sha256 does not match the recomputed fingerprint')
    if foundation.get('initial_weights_sha256') != EXPECTED['initial_weights_sha256']:
        fail('declared initial weights fingerprint does not match issue #80')
    return checkpoint, foundation


def check_development_evidence(results):
    dev = json.loads(DEV_EVIDENCE.read_text(encoding='utf-8'))
    record = next((r for r in dev['results'] if r['arm'] == 'trained'
                   and r['student_seed'] == EXPECTED['student_seed']), None)
    if record is None:
        fail('development evidence has no trained seed-20261112 record')
    if record['candidate_sha256'] != EXPECTED['candidate_file_sha256']:
        fail('development evidence candidate digest does not match issue #80')
    if record['training']['initial_weights_sha256'] != EXPECTED['initial_weights_sha256']:
        fail('development evidence initial weights do not match issue #80')
    if record['training']['final_weights_sha256'] != EXPECTED['final_weights_sha256']:
        fail('development evidence final weights do not match issue #80')
    if record['training'].get('selected_validation_loss') is None:
        fail('development evidence lacks the measured selected validation loss')
    results['development_evidence'] = {
        'path': DEV_EVIDENCE.relative_to(REPO).as_posix(),
        'sha256': evidence_sha256(DEV_EVIDENCE),
        'qualified': dev['qualified'],
        'controls_passed': dev['controls_passed'],
        'selected_validation_loss': record['training']['selected_validation_loss'],
        'selected_step': record['training']['selected_step'],
        'optimizer_steps_applied': record['training']['optimizer_steps_applied'],
        'exam_accuracy': record['exam_score']['accuracy'],
        'exam_termination_rate': record['exam_score']['termination_rate'],
    }


def check_confirmation(results):
    confirmation = json.loads(CONFIRM_EVIDENCE.read_text(encoding='utf-8'))
    record = next((r for r in confirmation['results'] if r['arm'] == 'trained'
                   and r['student_seed'] == EXPECTED['student_seed']), None)
    if record is None:
        fail('confirmation evidence has no trained seed-20261112 record')
    if not record.get('matches_development_candidate'):
        fail('confirmation candidate is not byte-identical to the development candidate')
    if record.get('candidate_sha256') != EXPECTED['candidate_file_sha256']:
        fail('confirmation candidate digest does not match issue #80')
    if not record.get('passed'):
        fail('seed-20261112 did not pass the frozen confirmation examination')
    protocol = json.loads(CONFIRM_PROTOCOL.read_text(encoding='utf-8'))
    results['confirmation_evidence'] = {
        'path': CONFIRM_EVIDENCE.relative_to(REPO).as_posix(),
        'sha256': evidence_sha256(CONFIRM_EVIDENCE),
        'qualified': confirmation['qualified'],
        'controls_passed': confirmation['controls_passed'],
        'acceptance_confirmation_sha256': protocol['confirmation_audit']['sha256'],
        'protocol_path': CONFIRM_PROTOCOL.relative_to(REPO).as_posix(),
        'protocol_sha256': evidence_sha256(CONFIRM_PROTOCOL),
        'confirmation_accuracy': record['confirmation_score']['accuracy'],
        'confirmation_termination_rate': record['confirmation_score']['termination_rate'],
    }


def build_accepted(checkpoint, foundation, results):
    import copy
    accepted = copy.deepcopy(checkpoint)
    new_foundation = dict(foundation)
    new_foundation.update({
        'officially_accepted': True,
        'accepted_lesson_id': EXPECTED['accepted_lesson_id'],
        'acceptance_decision': 'first_accepted_student',
        'accepted_at': '2026-11-12',
        'owner_approval': OWNER_APPROVAL,
        'original_candidate_sha256': EXPECTED['candidate_file_sha256'],
        'original_candidate_path': CANDIDATE.relative_to(REPO).as_posix(),
        'parent_sha256': None,
        'prior_accepted_skills': [],
        'development_evidence_sha256': results['development_evidence']['sha256'],
        'confirmation_evidence_sha256': results['confirmation_evidence']['sha256'],
        'confirmation_protocol_sha256': results['confirmation_evidence']['protocol_sha256'],
        'acceptance_confirmation_sha256': results['confirmation_evidence']['acceptance_confirmation_sha256'],
        'main_merge_sha': MAIN_MERGE,
    })
    accepted['foundation'] = new_foundation
    ACCEPTED.parent.mkdir(parents=True, exist_ok=True)
    if ACCEPTED.exists():
        fail(f'accepted artifact already exists; refusing to overwrite: {ACCEPTED}')
    atomic_torch_save(accepted, ACCEPTED)


def check_accepted(results):
    actual = file_sha256(ACCEPTED)
    results['accepted_file_sha256'] = actual
    checkpoint = load_checkpoint(ACCEPTED)
    config = dict(checkpoint['config'])
    results['accepted_configuration'] = config
    if config != EXPECTED['configuration']:
        fail(f'accepted config mismatch: {config}')
    model = model_from_checkpoint(checkpoint, torch.device('cpu'))
    fingerprint = model_weight_sha256(model)
    results['accepted_weight_sha256'] = fingerprint
    if fingerprint != EXPECTED['final_weights_sha256']:
        fail(f'accepted artifact weights changed: {fingerprint}')
    foundation = checkpoint.get('foundation') or {}
    embedded = {
        'development_evidence_sha256': results['development_evidence']['sha256'],
        'confirmation_evidence_sha256': results['confirmation_evidence']['sha256'],
        'confirmation_protocol_sha256': results['confirmation_evidence']['protocol_sha256'],
    }
    for key, expected in embedded.items():
        actual = foundation.get(key)
        results[f'check_embedded_{key}'] = actual == expected
        if actual != expected:
            fail(f'accepted artifact embeds a stale {key}: {actual} != {expected}')
    checks = {
        'officially_accepted': foundation.get('officially_accepted') is True,
        'accepted_lesson_id': foundation.get('accepted_lesson_id') == EXPECTED['accepted_lesson_id'],
        'student_seed': foundation.get('student_seed') == EXPECTED['student_seed'],
        'parent_null': foundation.get('parent_sha256') is None,
        'prior_skills_empty': foundation.get('prior_accepted_skills') == [],
        'owner_approval_recorded': OWNER_APPROVAL in str(foundation.get('owner_approval')),
        'step_preserved': checkpoint['step'] == 1200,
        'best_val_loss_preserved': checkpoint['best_val_loss'] == results[
            'development_evidence']['selected_validation_loss'],
    }
    for name, ok in checks.items():
        results[f'check_{name}'] = ok
        if not ok:
            fail(f'accepted artifact check failed: {name}')


def write_manifest(results):
    manifest = {
        'schema': 'mentra-accepted-checkpoints/1',
        'purpose': ('Immutable lineage record for Mentra official accepted student '
                    'checkpoints. Hash-only: no weight bytes are committed. The '
                    'accepted artifact lives outside Git; Git carries this manifest '
                    'and the activation tool.'),
        'digest_policy': ('Text evidence digests (JSON) are SHA-256 of the CRLF->LF '
                          'normalized file, identical to the committed LF blobs. '
                          'Binary artifacts (.pt) are hashed raw and are never '
                          'normalized. The manifest itself is stored LF-normalized.'),
        'accepted_checkpoints': [
            {
                'id': 'F1/CODE-20261112',
                'lesson': EXPECTED['accepted_lesson_id'],
                'decision': 'first_accepted_student',
                'accepted_at': '2026-11-12',
                'owner_approval': OWNER_APPROVAL,
                'main_merge_sha': MAIN_MERGE,
                'configuration': EXPECTED['configuration'],
                'model_weights_sha256': EXPECTED['final_weights_sha256'],
                'initial_weights_sha256': EXPECTED['initial_weights_sha256'],
                'artifact_path': ACCEPTED.relative_to(REPO).as_posix(),
                'file_sha256': results['accepted_file_sha256'],
                'parent': None,
                'prior_accepted_skills': [],
                'original_candidate_path': CANDIDATE.relative_to(REPO).as_posix(),
                'original_candidate_file_sha256': EXPECTED['candidate_file_sha256'],
                'original_candidate_preserved_readonly': True,
                'development_evidence': results['development_evidence'],
                'frozen_confirmation_evidence': results['confirmation_evidence'],
            },
        ],
        'backup_restore': {
            'backup': ('Copy output/accepted/f1-code-seed-20261112.pt to owner-approved '
                       'durable storage (e.g. offline drive). Verify the copied file with '
                       'lineage tools before relying on it.'),
            'restore': ('Restore by copying the verified backup back to '
                        'output/accepted/f1-code-seed-20261112.pt and re-running '
                        '`python research/f1-acceptance/accept.py --verify`. A file whose '
                        'digest does not match file_sha256 recorded here is NOT the accepted '
                        'student. Never reconstruct by retraining.'),
            'fallback': ('The original pre-acceptance candidate remains preserved read-only '
                         'at output/f1-qualification/candidate-seed-20261112.pt (digest '
                         '1b009e21…). The acceptance transform is deterministic: re-running '
                         'this tool against the preserved original recreates an equivalent '
                         'accepted artifact.'),
        },
        'limits': ('This accepts one bounded synthetic F1/CODE rule. It is not F2, K0, '
                   'academy graduation, or a proof of general or continual learning.'),
    }
    if MANIFEST.exists():
        fail(f'manifest already exists; refusing to overwrite: {MANIFEST}')
    with MANIFEST.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(manifest, indent=2) + '\n')
    results['manifest_path'] = MANIFEST.relative_to(REPO).as_posix()


def verify_manifest(results, manifest_path=None):
    """Verify the committed acceptance manifest; fail closed on any defect.

    Missing, unreadable, wrong-schema or mismatched manifests are hard
    errors (``fail`` -> exit 2). Every expected entry field and embedded
    evidence digest is recomputed and compared: the artifact file digest,
    the weight fingerprints, the confirmation protocol and evidence digests,
    the lineage and the configuration. ``manifest_path`` defaults to the
    committed default registry.
    """
    if manifest_path is None:
        manifest_path = MANIFEST
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        fail(f'acceptance manifest is missing: {manifest_path}')
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw.replace(b'\r\n', b'\n').decode('utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        fail(f'acceptance manifest is unreadable: {error}')
    if not isinstance(manifest, dict) or manifest.get('schema') != 'mentra-accepted-checkpoints/1':
        fail('acceptance manifest has an unknown schema')
    entries = manifest.get('accepted_checkpoints')
    if not isinstance(entries, list) or len(entries) != 1:
        fail('acceptance manifest must list exactly the one expected accepted checkpoint')
    entry = entries[0]

    def expect(actual, expected, what):
        if actual != expected:
            fail(f'acceptance manifest {what} mismatch: {actual!r} != {expected!r}')

    expect(entry.get('id'), 'F1/CODE-20261112', 'entry id')
    expect(entry.get('lesson'), EXPECTED['accepted_lesson_id'], 'entry lesson')
    expect(entry.get('decision'), 'first_accepted_student', 'entry decision')
    expect(entry.get('accepted_at'), '2026-11-12', 'entry accepted_at')
    if OWNER_APPROVAL not in str(entry.get('owner_approval')):
        fail('acceptance manifest owner approval reference is missing or altered')
    expect(entry.get('main_merge_sha'), MAIN_MERGE, 'entry main_merge_sha')
    expect(entry.get('configuration'), EXPECTED['configuration'], 'entry configuration')
    expect(entry.get('model_weights_sha256'), EXPECTED['final_weights_sha256'], 'entry model weight fingerprint')
    expect(entry.get('initial_weights_sha256'), EXPECTED['initial_weights_sha256'], 'entry initial weight fingerprint')
    expect(entry.get('file_sha256'), results['accepted_file_sha256'], 'entry file digest does not match the accepted artifact')
    expect(entry.get('parent'), None, 'entry lineage parent is not null')
    expect(entry.get('prior_accepted_skills'), [], 'entry prior accepted skills')
    expect(entry.get('artifact_path'), ACCEPTED.relative_to(REPO).as_posix(), 'entry artifact path')
    expect(entry.get('original_candidate_path'), CANDIDATE.relative_to(REPO).as_posix(), 'entry candidate path')
    expect(entry.get('original_candidate_file_sha256'), EXPECTED['candidate_file_sha256'], 'entry candidate digest')
    expect(entry.get('original_candidate_preserved_readonly'), True, 'entry candidate preservation flag')
    for section, results_key in (('development_evidence', 'development_evidence'),
                                 ('frozen_confirmation_evidence', 'confirmation_evidence')):
        embedded, recomputed = entry.get(section), results[results_key]
        if not isinstance(embedded, dict):
            fail(f'acceptance manifest lacks {section}')
        for key, value in recomputed.items():
            expect(embedded.get(key), value, f'{section}.{key}')
    results['manifest_sha256'] = file_sha256_lf(manifest_path)
    results['manifest_ok'] = True


def verify_only(results):
    check_accepted(results)
    verify_manifest(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true',
                        help='read-only re-verification of original, accepted artifact and manifest')
    args = parser.parse_args()
    results = {'activation': not args.verify}
    check_original(results)
    check_development_evidence(results)
    check_confirmation(results)
    if args.verify:
        verify_only(results)
    else:
        checkpoint = load_checkpoint(CANDIDATE)
        foundation = checkpoint.get('foundation') or {}
        build_accepted(checkpoint, foundation, results)
        check_accepted(results)
        write_manifest(results)
        # Defense in depth: re-verify everything, including the manifest, before succeeding.
        verify_only(results)
        # Preserve the original candidate read-only after everything verified.
        try:
            CANDIDATE.chmod(stat.S_IREAD)
            results['original_set_readonly'] = True
        except OSError:
            results['original_set_readonly'] = False
    print(json.dumps({'ok': True, **results}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
