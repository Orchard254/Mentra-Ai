import pytest

from mentra.evaluation.language import _reasoning_prompt_prefix, evaluate_sealed_reasoning


def test_sealed_reasoning_prompt_uses_preserved_phase1_serialization_label():
    text = "Question:\nCompute 2 + 2.\n\nIntent Recognition:\nIdentify a calculation task.\n"
    assert _reasoning_prompt_prefix(text) == (
        "Question:\nCompute 2 + 2.\n\nIntent Recognition:\n"
    )
    renamed = "Question:\nCompute 2 + 2.\n\nTask Analysis:\nIdentify a calculation task.\n"
    with pytest.raises(ValueError, match="canonical first phase"):
        _reasoning_prompt_prefix(renamed)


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


def test_native_challenge_capture_uses_read_only_checkpoint(trained_language, tmp_path):
    import json
    from pathlib import Path

    from mentra.artifacts.language import load, restore_model, tokenizer_from_state
    from mentra.evaluation.reasoning_assessment import capture, decode_item
    from mentra.evaluation.reasoning_probes import file_hash, prepare
    from mentra.inference.language import _decode

    _, _, report = trained_language  # disposable fixture, not a production student
    checkpoint = Path(report["checkpoint"])
    sha = file_hash(checkpoint)
    manifest = tmp_path / "challenge.json"
    prepared = prepare(manifest, 1, seed="fedcba98765432100123456789abcdef")
    source = Path(__file__).parents[1] / "fixtures" / "authored.jsonl"
    output = tmp_path / "private-capture.json"
    result = capture(checkpoint, sha, manifest, prepared["manifest_sha256"], [source], output,
                     max_new_tokens=1)
    raw = json.loads(output.read_bytes())
    assert result["overall"]["items"] == 21
    assert result["selection_authority"] is False
    assert len(raw["items"]) == 21 and file_hash(checkpoint) == sha
    assert result["capture_sha256"] == file_hash(output)
    assert "private_trace" not in json.dumps(result)
    # A tiny smoke context may fit few full probes; independently verify the actual
    # decoder executes against the same protected checkpoint with a short question.
    state = load(checkpoint, expected_sha256=sha)
    short = decode_item(restore_model(state), tokenizer_from_state(state), "1?", _decode,
                        max_new_tokens=1, reasoning_exposed=False, template_version=None)
    assert short["generated_tokens"] == 1 and short["status"] == "unterminated"
    assert file_hash(checkpoint) == sha
