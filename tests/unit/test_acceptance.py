"""F1 acceptance verifier: the manifest gate fails closed (owner review, PR #81).

``research/f1-acceptance/accept.py --verify`` must never print ``ok: true``
when the acceptance manifest is missing, unreadable, wrong-schema or
mismatched. These tests drive the verifier's manifest check against crafted
manifests in a temporary directory; the real accepted artifact and the
committed manifest are never touched.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ACCEPT = ROOT / 'research' / 'f1-acceptance' / 'accept.py'

spec = importlib.util.spec_from_file_location('f1_accept', ACCEPT)
accept = importlib.util.module_from_spec(spec)
sys.modules['f1_accept'] = accept
spec.loader.exec_module(accept)


def _results() -> dict:
    """Recomputed verification context, mirroring a successful load."""
    return {
        'accepted_file_sha256': 'aa' * 32,
        'development_evidence': {
            'path': 'research/f1-qualification/evidence/results.json',
            'sha256': 'dd' * 32,
            'qualified': True,
            'controls_passed': [],
            'selected_validation_loss': 0.0004419214965309948,
            'selected_step': 1200,
            'optimizer_steps_applied': 1200,
            'exam_accuracy': 1.0,
            'exam_termination_rate': 1.0,
        },
        'confirmation_evidence': {
            'path': 'research/f1-confirmation/evidence/results.json',
            'sha256': 'bb' * 32,
            'qualified': True,
            'controls_passed': [],
            'acceptance_confirmation_sha256': 'cc' * 32,
            'protocol_path': 'research/f1-confirmation/evidence/protocol.json',
            'protocol_sha256': 'ee' * 32,
            'confirmation_accuracy': 1.0,
            'confirmation_termination_rate': 1.0,
        },
    }


def _valid_manifest() -> dict:
    results = _results()
    dev = results['development_evidence']
    confirmation = results['confirmation_evidence']
    return {
        'schema': 'mentra-accepted-checkpoints/1',
        'accepted_checkpoints': [{
            'id': 'F1/CODE-20261112',
            'lesson': 'F1/CODE',
            'decision': 'first_accepted_student',
            'accepted_at': '2026-11-12',
            'owner_approval': accept.OWNER_APPROVAL,
            'main_merge_sha': accept.MAIN_MERGE,
            'configuration': dict(accept.EXPECTED['configuration']),
            'model_weights_sha256': accept.EXPECTED['final_weights_sha256'],
            'initial_weights_sha256': accept.EXPECTED['initial_weights_sha256'],
            'artifact_path': accept.ACCEPTED.relative_to(accept.REPO).as_posix(),
            'file_sha256': results['accepted_file_sha256'],
            'parent': None,
            'prior_accepted_skills': [],
            'original_candidate_path': accept.CANDIDATE.relative_to(accept.REPO).as_posix(),
            'original_candidate_file_sha256': accept.EXPECTED['candidate_file_sha256'],
            'original_candidate_preserved_readonly': True,
            'development_evidence': dict(dev),
            'frozen_confirmation_evidence': dict(confirmation),
        }],
    }


def _write(tmp_path, manifest) -> Path:
    path = tmp_path / 'acceptance-manifest.json'
    path.write_text(json.dumps(manifest, indent=2), encoding='utf-8', newline='\n')
    return path


def _exit_code(manifest_path, results=None):
    with pytest.raises(SystemExit) as captured:
        accept.verify_manifest(results or _results(), manifest_path)
    return captured.value.code


def test_valid_manifest_passes_and_records_success(tmp_path):
    results = _results()
    path = _write(tmp_path, _valid_manifest())
    assert accept.verify_manifest(results, path) is None
    assert results['manifest_ok'] is True
    assert len(results['manifest_sha256']) == 64


def test_missing_manifest_fails_closed_with_exit_2(tmp_path):
    missing = tmp_path / 'does-not-exist.json'
    assert _exit_code(missing) == 2


def test_unreadable_manifest_fails_closed_with_exit_2(tmp_path):
    path = tmp_path / 'acceptance-manifest.json'
    path.write_bytes(b'\xff\xfe{not json')
    assert _exit_code(path) == 2


def test_unknown_schema_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['schema'] = 'mentra-accepted-checkpoints/2'
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_deleted_entry_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'] = []
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_renamed_entry_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'][0]['id'] = 'F1/CODE-99999999'
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_extra_entry_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'].append(dict(manifest['accepted_checkpoints'][0]))
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_altered_file_digest_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'][0]['file_sha256'] = '0' * 64
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_altered_weight_fingerprint_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'][0]['model_weights_sha256'] = '0' * 64
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_null_parent_is_required_and_enforced(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'][0]['parent'] = 'ff' * 32
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_stale_development_evidence_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'][0]['development_evidence']['sha256'] = '0' * 64
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_stale_confirmation_digest_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'][0]['frozen_confirmation_evidence']['sha256'] = '0' * 64
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_stale_confirmation_protocol_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'][0]['frozen_confirmation_evidence']['protocol_sha256'] = '0' * 64
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_stale_main_merge_sha_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'][0]['main_merge_sha'] = '0' * 40
    assert _exit_code(_write(tmp_path, manifest)) == 2


def test_wrong_configuration_fails_closed_with_exit_2(tmp_path):
    manifest = _valid_manifest()
    manifest['accepted_checkpoints'][0]['configuration']['d_model'] = 32
    assert _exit_code(_write(tmp_path, manifest)) == 2
