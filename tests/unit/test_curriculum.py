import json
from copy import deepcopy

import pytest

from mentra.artifacts.language import load
from mentra.curriculum.planner import RetentionPolicy, accepted, register_root, verdict


def test_root_acceptance_cannot_replace_or_tamper_lineage(trained_language, tmp_path):
    _, _, report = trained_language
    ledger = tmp_path / 'ledger'
    decision = register_root(report['checkpoint'], ledger)
    assert decision['status'] == 'accepted_development'
    assert accepted(ledger)['checkpoint_sha256'] == decision['checkpoint_sha256']
    with pytest.raises(ValueError, match='replace'):
        register_root(report['checkpoint'], ledger)
    raw = json.loads((ledger / 'accepted.json').read_text())
    raw['weights_sha256'] = 'tampered'
    (ledger / 'accepted.json').write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='digest'):
        accepted(ledger)


def test_retention_and_no_update_rejection(trained_language):
    _, _, report = trained_language
    state = load(report['checkpoint'])
    before = {'letters': {'loss': 2., 'source_sha256': 'same'}}
    after = {'letters': {'loss': 2.5, 'source_sha256': 'same'}}
    ok, reasons = verdict(state, before, after, RetentionPolicy())
    assert not ok and 'retention_failed:letters' in reasons
    state = deepcopy(state)
    state['weights_sha256'] = state['initial_weights_sha256']
    assert 'no_native_update' in verdict(state, {}, {}, RetentionPolicy())[1]


def test_verified_checkpoint_copy_can_restore_ledger(trained_language, tmp_path):
    import shutil
    from pathlib import Path

    from mentra.curriculum.planner import restore_ledger
    _, _, report = trained_language
    original = tmp_path / 'original-ledger'
    record = register_root(report['checkpoint'], original)
    copied = tmp_path / 'copy.pt'
    shutil.copyfile(report['checkpoint'], copied)
    restored = restore_ledger(original / 'accepted.json', copied, tmp_path / 'restored-ledger')
    assert restored['checkpoint_sha256'] == record['checkpoint_sha256']
    assert restored['relocated_from'] == record['digest']
    assert Path(accepted(tmp_path / 'restored-ledger')['checkpoint']) == copied


def test_lesson_qualification_requires_hash_bound_transfer_and_retention():
    from mentra.curriculum.planner import _lesson_qualification_reasons

    parent = {"checkpoint_sha256": "a" * 64}
    qualification = {
        "schema": "mentra-lesson-qualification-v1",
        "candidate_checkpoint_sha256": "b" * 64,
        "plan_sha256": "c" * 64,
        "reviewed_by": "independent-reviewer",
        "transfer": {
            "probe_sha256": "d" * 64,
            "categories": {
                "unfamiliar_combinations": {
                    "items": 100, "correct": 96, "minimum_items": 50, "minimum_accuracy": 0.95
                }
            },
        },
        "retention": {
            "probe_sha256": "e" * 64,
            "baseline_checkpoint_sha256": parent["checkpoint_sha256"],
            "categories": {
                "previously_mastered_letters": {
                    "baseline_mastered": 100, "retained": 99,
                    "minimum_items": 50, "minimum_accuracy": 0.95
                }
            },
        },
    }
    assert _lesson_qualification_reasons(qualification, "b" * 64, parent) == []
    failed = {**qualification, "candidate_checkpoint_sha256": "f" * 64}
    assert "qualification_candidate_checkpoint_mismatch" in (
        _lesson_qualification_reasons(failed, "b" * 64, parent)
    )
    failed_retention = {
        **qualification,
        "retention": {
            **qualification["retention"],
            "categories": {
                "previously_mastered_letters": {
                    "baseline_mastered": 100, "retained": 80,
                    "minimum_items": 50, "minimum_accuracy": 0.95
                }
            },
        },
    }
    assert "retention_category_failed:previously_mastered_letters" in (
        _lesson_qualification_reasons(failed_retention, "b" * 64, parent)
    )


def test_missing_lesson_qualification_fails_closed(trained_language, tmp_path):
    from mentra.artifacts.checkpoints import file_sha256
    from mentra.curriculum.planner import _lesson_qualification_reasons

    _, _, report = trained_language
    path = report["checkpoint"]
    reasons = _lesson_qualification_reasons({}, file_sha256(path), {
        "checkpoint_sha256": "a" * 64
    })
    assert "unsupported_lesson_qualification_schema" in reasons
