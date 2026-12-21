import pytest

from mentra.evaluation.language import evaluate_sealed_reasoning


def test_sealed_reasoning_evaluator_rejects_nonsealed_data_before_loading_checkpoint():
    with pytest.raises(ValueError, match="sealed-only"):
        evaluate_sealed_reasoning(
            "checkpoint-does-not-need-to-exist.pt",
            [{"id": "TRAIN-001", "split": "train"}],
            tokenizer=None,
            dataset_manifest_sha256="a" * 64,
        )


def test_sealed_reasoning_evaluator_requires_the_canonical_student(trained_language):
    _, tokenizer, report = trained_language
    with pytest.raises(ValueError, match="canonical 8K student"):
        evaluate_sealed_reasoning(
            report["checkpoint"],
            [{"id": "SEALED-001", "split": "sealed", "text": "sealed"}],
            tokenizer,
            dataset_manifest_sha256="a" * 64,
            device="cpu",
        )
