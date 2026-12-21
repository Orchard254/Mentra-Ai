"""Disposable V2 fixtures: never accepted students or sealed examinations."""
import json
from pathlib import Path

import pytest

from mentra.data.documents import load_documents, select
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train


@pytest.fixture
def language_fixture():
    records = load_documents(Path(__file__).resolve().parent / 'fixtures/authored.jsonl')
    tokenizer = ByteBPE.fit(select(records, 'train'), vocab_size=270)
    return records, tokenizer


@pytest.fixture
def trained_language(language_fixture, tmp_path):
    records, tokenizer = language_fixture
    report = train(records, tokenizer, tmp_path / 'trained', LanguageOptions(
        profile='smoke', sequence_length=16, total_steps=4, eval_every=4))
    return records, tokenizer, report


# These integration probes require the owner-controlled historical V1 checkpoint.
# CI does not receive that private binary; skip only the exact tests that consume it.
_PRIVATE_CHECKPOINT_TESTS = {
    "tests/unit/test_binding_exposure_audit.py::test_audit_reproduces_the_accepted_receipts_and_taught_pairs",
    "tests/unit/test_multisubject_probe.py::test_verified_taxonomy_excludes_uncertain_mappings",
    "tests/unit/test_multisubject_probe.py::test_load_facts_keeps_only_receipt_verified_taxonomy",
    "tests/unit/test_multisubject_probe.py::test_cases_join_two_facts_with_opposing_superfamilies",
    "tests/unit/test_multisubject_probe.py::test_cases_counterbalance_queried_position",
    "tests/unit/test_multisubject_probe.py::test_subject_disjoint_split_and_no_repeated_fact_pairs",
    "tests/unit/test_multisubject_probe.py::test_batched_capture_matches_per_prompt_reference",
    "tests/unit/test_novel_label_comprehension_lesson.py::test_provenance_satisfies_fixed_gate_evaluator",
    "tests/unit/test_representation_probe.py::test_trained_rows_are_receipt_verified_and_have_valid_labels",
    "tests/unit/test_representation_probe.py::test_second_subject_occurrence_is_after_the_passage",
    "tests/unit/test_representation_probe.py::test_balancing_equalises_classes",
    "tests/unit/test_representation_probe.py::test_subject_split_is_disjoint_and_deterministic",
    "tests/unit/test_weight_space_baseline.py::test_selected_mapping_is_fixed_and_not_receipt_verified",
    "tests/unit/test_weight_space_causal_use.py::test_fixed_position_bars_and_distinct_answer_tokens",
    "tests/unit/test_weight_space_causal_use.py::test_patch_intervention_reaches_the_answer_logits",
    "tests/unit/test_weight_space_causal_use_v2.py::test_position_index_uses_final_not_first_token",
    "tests/unit/test_weight_space_causal_use_v2.py::test_patched_answer_path_accepts_numpy_capture",
    "tests/unit/test_weight_space_causal_use_v2.py::test_newline_prompt_alignment_between_logits_and_generated_answer",
    "tests/unit/test_word_formation_data.py::test_emission_audit_reports_real_token_observations",
}


def _protected_checkpoint_present(root: Path) -> bool:
    ledger_path = root / "output" / "academy" / "ledger" / "accepted.json"
    if not ledger_path.is_file():
        return False
    try:
        reference = json.loads(ledger_path.read_text(encoding="utf-8"))["checkpoint"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return False
    normalized = str(reference).replace(chr(92), "/")
    marker = "/output/"
    if marker in normalized:
        relative = normalized.split(marker, 1)[1]
        candidate = root / "output" / relative
    else:
        candidate = Path(normalized)
        if not candidate.is_absolute():
            candidate = root / candidate
    return candidate.is_file()


def pytest_collection_modifyitems(items):
    root = Path(__file__).resolve().parents[1]
    if _protected_checkpoint_present(root):
        return
    skip = pytest.mark.skip(
        reason="owner-controlled accepted checkpoint is not provisioned in this environment"
    )
    for item in items:
        if item.nodeid in _PRIVATE_CHECKPOINT_TESTS:
            item.add_marker(skip)
