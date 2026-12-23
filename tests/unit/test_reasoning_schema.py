import pytest

from mentra.data.reasoning import PHASES, serialize_trajectory, to_native_document
from mentra.data.reasoning_schema import normalize_generated_record


def _internal_reasoning():
    return "\n\n".join((
        "PHASE 1 — TASK ANALYSIS\nThis is a calculation task.\nPHASE OUTPUT The goal and required result are identified.",
        "PHASE 2 — KNOWLEDGE CHECK\nThe prompt supplies the two values; no external fact is needed.\nPHASE OUTPUT Required knowledge is available.",
        "PHASE 3 — STEP-BY-STEP REASONING\nCalculate 2 + 2 = 4.\nPHASE OUTPUT The computation gives 4.",
        "PHASE 4 — COMPARATIVE ANALYSIS\nComparison is not applicable to this direct calculation.\nPHASE OUTPUT No useful alternative comparison exists.",
        "PHASE 5 — VALIDATION\nRecheck 2 + 2 = 4 and compare it with the request.\nPHASE OUTPUT The result is consistent with the prompt.",
    ))


def _record(**overrides):
    row = {
        "id": "MENTRA-028",
        "dataset_version": "DS03-v1",
        "template_version": "v2.4",
        "task_type": "Calculation",
        "stress_case": "Clean control",
        "language_in": "English",
        "language_out": "English",
        "difficulty": "easy",
        "length_bucket": "short",
        "user_prompt": "What is 2 + 2?",
        "internal_reasoning": _internal_reasoning(),
        "final_output": "4.",
        "validation_review": "VALIDATION [DATASET REVIEW ONLY — recomputed 2 + 2 and checked the answer].",
        "source_document": "generated/calculation-clean-001.docx",
        "domain": "mathematics",
    }
    row.update(overrides)
    return row


def test_f2_record_adapts_to_the_existing_six_phase_training_contract():
    normalized = normalize_generated_record(_record(), split="train")
    assert normalized["record_id"] == "MENTRA-028"
    assert normalized["question"] == "What is 2 + 2?"
    assert normalized["phases"]["intent_recognition"].startswith("This is a calculation task.")
    assert normalized["phases"]["conceptual_analysis"].startswith("The prompt supplies")
    assert normalized["phases"]["step_by_step_reasoning"].startswith("Calculate 2 + 2 = 4.")
    assert normalized["phases"]["final_answer"] == "4."
    assert "validation_review" not in normalized
    assert normalized["generation_metadata"]["template_version"] == "v2.4"

    serialized, _ = serialize_trajectory(normalized)
    assert "Intent Recognition:" in serialized
    assert "Conceptual Analysis:" in serialized
    assert "Final Answer:\n4." in serialized
    assert "DATASET REVIEW ONLY" not in serialized

    native = to_native_document(
        normalized, split="train", storage_location="datasets/curricula/reasoning/train.jsonl"
    )
    assert "DATASET REVIEW ONLY" not in native["text"]
    assert native["generation_metadata"]["task_type"] == "Calculation"


def test_f2_loopback_requires_explicit_loopback_and_second_pass_labels():
    repeated = _internal_reasoning() + (
        "\n\nPHASE 3 — STEP-BY-STEP REASONING\n"
        "LOOP-BACK — SECOND PASS: Recheck the calculation using the inverse operation.\n"
        "PHASE OUTPUT The second pass confirms 4."
    )
    normalized = normalize_generated_record(
        _record(internal_reasoning=repeated), split="train"
    )
    assert "LOOP-BACK — SECOND PASS" in normalized["phases"]["step_by_step_reasoning"]

    unlabelled = _internal_reasoning() + (
        "\n\nPHASE 3 — STEP-BY-STEP REASONING\n"
        "Recheck the calculation.\nPHASE OUTPUT It still gives 4."
    )
    with pytest.raises(ValueError, match="loop-back and second pass"):
        normalize_generated_record(_record(internal_reasoning=unlabelled), split="train")


@pytest.mark.parametrize("changes, message", [
    ({"internal_reasoning": _internal_reasoning().replace("PHASE 2 — KNOWLEDGE CHECK", "PHASE 2 — INTENT RECOGNITION")}, "heading disagrees"),
    ({"internal_reasoning": _internal_reasoning().replace("PHASE OUTPUT Required knowledge is available.", "Knowledge was checked.")}, "PHASE OUTPUT"),
    ({"internal_reasoning": _internal_reasoning() + "\n\nPHASE 6 — FINAL OUTPUT\nleaked"}, "Phases 1–5 only"),
    ({"final_output": "FINAL ANSWER: 4."}, "answer text alone"),
    ({"final_output": "5."}, "numeric literal"),
    ({"final_output": "[TBD]"}, "placeholder"),
    ({"validation_review": "review"}, "DATASET REVIEW ONLY"),
    ({"internal_reasoning": _internal_reasoning() + "\nDATASET REVIEW ONLY"}, "validation_review leaked"),
    ({"id": "MENTRA-027"}, "assigned MENTRA/TEST range"),
    ({"source_document": ""}, "missing a required field"),
])
def test_f2_records_reject_appendix_f2_failures(changes, message):
    with pytest.raises(ValueError, match=message):
        normalize_generated_record(_record(**changes), split="train")


def test_f2_heldout_records_require_test_ids_and_never_accept_mentra_ids():
    with pytest.raises(ValueError, match="assigned MENTRA/TEST range"):
        normalize_generated_record(_record(), split="heldout_test")
    heldout = _record(id="TEST-001")
    normalized = normalize_generated_record(heldout, split="heldout_test")
    assert normalized["record_id"] == "TEST-001"


def test_legacy_six_phase_records_pass_through_without_schema_migration():
    legacy = {
        "record_id": "legacy-001",
        "question": "Question?",
        "source_document": "legacy.docx",
        "phases": {key: "content" for key, _ in PHASES},
    }
    assert normalize_generated_record(legacy, split="train") is legacy



def test_f2_loopback_sequence_preserves_chronology_and_phase_balanced_ids():
    repeated = _internal_reasoning() + (
        "\n\nPHASE 3 — STEP-BY-STEP REASONING\n"
        "LOOP-BACK — SECOND PASS: Return from validation and recompute the operation.\n"
        "PHASE OUTPUT The second pass confirms 4."
    )
    normalized = normalize_generated_record(
        _record(internal_reasoning=repeated), split="train"
    )
    expected_keys = [
        "intent_recognition", "conceptual_analysis", "step_by_step_reasoning",
        "comparative_analysis", "validation", "step_by_step_reasoning", "final_answer",
    ]
    assert [entry["key"] for entry in normalized["phase_sequence"]] == expected_keys

    serialized, _ = serialize_trajectory(normalized)
    assert serialized.index("Validation:") < serialized.rindex("Step-by-Step Reasoning:")
    assert serialized.rindex("Step-by-Step Reasoning:") < serialized.index("Final Answer:")

    native = to_native_document(
        normalized, split="train", storage_location="datasets/curricula/reasoning/train.jsonl"
    )
    assert [entry["phase_id"] for entry in native["phase_spans"]] == [0, 1, 2, 3, 4, 2, 5]


def test_f2_review_record_never_enters_the_phase_sequence_or_native_text():
    normalized = normalize_generated_record(_record(), split="train")
    assert all("validation_review" not in entry for entry in normalized["phase_sequence"])
    _, _ = serialize_trajectory(normalized)
    native = to_native_document(
        normalized, split="train", storage_location="datasets/curricula/reasoning/train.jsonl"
    )
    assert "DATASET REVIEW ONLY" not in native["text"]



def test_f2_final_output_rejects_phase_output_marker_and_mixed_schema():
    with pytest.raises(ValueError, match="PHASE OUTPUT marker"):
        normalize_generated_record(_record(final_output="PHASE OUTPUT The answer is 4."), split="train")

    legacy_mixed = {
        "record_id": "legacy-002",
        "question": "Question?",
        "source_document": "legacy.docx",
        "phases": {key: "content" for key, _ in PHASES},
        "validation_review": "VALIDATION [DATASET REVIEW ONLY — reviewed]",
    }
    with pytest.raises(ValueError, match="mixes legacy phase-map"):
        normalize_generated_record(legacy_mixed, split="train")


def test_f2_output_language_is_preserved_in_the_native_document_metadata():
    normalized = normalize_generated_record(_record(language_out="Kiswahili"), split="train")
    native = to_native_document(
        normalized, split="train", storage_location="datasets/curricula/reasoning/train.jsonl"
    )
    assert native["language"] == "sw"
    assert native["generation_metadata"]["language_out"] == "Kiswahili"


@pytest.mark.parametrize("answer", ["-4", "4%", "+4", "4.\nPhase 3 — private", "4.\nValidation: leak"])
def test_unsupported_literals_or_internal_sections_are_rejected(answer):
    with pytest.raises(ValueError):
        normalize_generated_record(_record(final_output=answer), split="train")


def test_inconsistent_normalized_map_and_zero_test_id_are_rejected():
    with pytest.raises(ValueError):
        normalize_generated_record(_record(id="TEST-000"), split="heldout_test")
    row = normalize_generated_record(_record(), split="train")
    row["phases"]["final_answer"] = "5"
    with pytest.raises(ValueError, match="disagree"):
        serialize_trajectory(row)


def test_generated_archive_to_phase_balanced_loss(tmp_path, monkeypatch):
    import hashlib
    import json
    from pathlib import Path

    import torch

    from mentra.data import reasoning
    from mentra.data.documents import windows
    from mentra.inference.language import render_final_output
    from mentra.tokenization.bpe import ByteBPE
    from mentra.training.objectives import lesson_batch_loss

    tokenizer = ByteBPE.load(Path(__file__).parents[1] / "fixtures" / "mentra-frozen-tokenizer.json")
    repeated = _internal_reasoning() + (
        "\n\nPHASE 3 — STEP-BY-STEP REASONING\nLOOP-BACK — SECOND PASS: Check again.\nPHASE OUTPUT Still 4."
    )
    rows = {
        "train": _record(internal_reasoning=repeated, user_prompt="Hesabu 2 + 2 — tafadhali."),
        "development": _record(id="MENTRA-029", source_document="dev.docx"),
        "heldout_test": _record(id="TEST-001", source_document="test.docx", user_prompt="Sum 2 and 2?"),
        "quality": {"id": "MENTRA-028"},
        "quarantine": {"id": "MENTRA-030", "final_output": ""},
    }
    hashes = {}
    for split, row in rows.items():
        path = tmp_path / split / "shard.jsonl"
        path.parent.mkdir()
        path.write_bytes(json.dumps(row).encode())
        hashes[path.relative_to(tmp_path).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "files": [{"path": path, "sha256": digest} for path, digest in hashes.items()],
        "dataset_id": "V2/Reasoning/Six-Phase-Reasoning",
        "tokenizer": {"sha256": tokenizer.sha256},
        "model_context": {"recommended_window": 8192, "measured_statistics": {"maximum_tokens": 1024, "over_8192": 0}},
        "phase_order": [{"id": i, "key": k, "label": v} for i, (k, v) in enumerate(PHASES, 1)],
        "splits": {"record_counts": {s: 1 for s in rows}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "sha256_manifest.json").write_text(json.dumps({"files": hashes}))
    parsed = []
    read = reasoning._read_jsonl

    def track(path):
        parsed.append(path.parent.name)
        return read(path)

    monkeypatch.setattr(reasoning, "_read_jsonl", track)
    corpus = reasoning.load_reasoning_corpus(tmp_path)
    assert "heldout_test" not in parsed
    assert corpus.development[0]["record_id"] == "MENTRA-029"
    assert reasoning.load_reasoning_heldout_records(tmp_path, corpus=corpus)[0]["record_id"] == "TEST-001"
    doc = to_native_document(corpus.train[0], split="train", storage_location="fixture")
    assert render_final_output(doc["text"]) == "4."
    batch = windows([doc], tokenizer, 1024, split="train")
    labels = batch.phase_ids
    assert torch.unique_consecutive(labels[0]).tolist() == [-1, 0, 1, 2, 3, 4, 2, 5, -1]
    assert labels[batch.targets == 2].tolist() == [5]
    logits = torch.zeros((1, 1024, 4096), requires_grad=True)
    lesson_batch_loss(logits, batch.targets, labels).backward()
    mass = logits.grad.abs().sum(-1)
    assert not mass[labels == -1].any()
    for phase in range(6):
        assert float(mass[labels == phase].sum() / mass.sum()) == pytest.approx(1 / 6)
    with pytest.raises(ValueError, match="truncation"):
        windows([doc], tokenizer, 16, split="train")
    doc["phase_spans"][5]["phase_id"] = 1
    with pytest.raises(ValueError):
        windows([doc], tokenizer, 1024, split="train")


def test_template_knowledge_check_sublabel_is_not_an_extra_phase():
    internal = _internal_reasoning().replace(
        "PHASE OUTPUT Required knowledge is available.",
        "Knowledge check:\n- Required numbers checked.\nPHASE OUTPUT Required knowledge is available.",
    )
    normalized = normalize_generated_record(_record(internal_reasoning=internal), split="train")
    assert "Knowledge check:" in normalized["phases"]["conceptual_analysis"]
    with pytest.raises(ValueError, match="unexpected review or phase heading"):
        normalize_generated_record(_record(internal_reasoning=internal.replace(
            "Knowledge check:", "Knowledge Check:")), split="train")
    with pytest.raises(ValueError, match="unexpected review or phase heading"):
        normalize_generated_record(_record(final_output="Knowledge check: 4."), split="train")


def test_explicit_source_pass_suffix_retains_correction_label():
    internal = _internal_reasoning()
    # Add an actual explicit transition before the trailing Phase 5 output line.
    lines = internal.splitlines()
    lines.insert(len(lines) - 1, "Loop-back: return to Phase 3 for a second pass.")
    internal = "\n".join(lines)
    repeated = internal + "\n\n" + "\n\n".join(
        f"PHASE {i} — {label} (second pass)\nRecheck the evidence.\nPHASE OUTPUT Confirmed 4."
        for i, label in ((3, "STEP-BY-STEP REASONING"), (4, "COMPARATIVE ANALYSIS"), (5, "VALIDATION"))
    )
    n = normalize_generated_record(_record(internal_reasoning=repeated), split="train")
    assert len(n["phase_sequence"]) == 9
    assert all("LOOP-BACK — SECOND PASS" in row["body"] for row in n["phase_sequence"][5:8])
    with pytest.raises(ValueError, match="explicit preceding validation"):
        normalize_generated_record(_record(internal_reasoning=repeated.replace(
            "Loop-back: return to Phase 3 for a second pass.\n", "")), split="train")
    with pytest.raises(ValueError, match="trailing non-empty PHASE OUTPUT"):
        normalize_generated_record(_record(internal_reasoning=repeated.replace(
            "Loop-back: return to Phase 3 for a second pass.\n" + lines[-1],
            lines[-1] + "\nLoop-back: return to Phase 3 for a second pass.")), split="train")
