import pytest

from mentra.evaluation.language import _reasoning_prompt_prefix, evaluate_sealed_reasoning


def test_sealed_reasoning_prompt_uses_canonical_task_analysis_heading():
    text = "Question:\\nCompute 2 + 2.\\n\\nTask Analysis:\\nIdentify a calculation task.\\n"
    assert _reasoning_prompt_prefix(text) == (
        "Question:\\nCompute 2 + 2.\\n\\nTask Analysis:\\n"
    )
    legacy = "Question:\\nCompute 2 + 2.\\n\\nIntent Recognition:\\nIdentify a calculation task.\\n"
    with pytest.raises(ValueError, match="canonical first phase"):
        _reasoning_prompt_prefix(legacy)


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
