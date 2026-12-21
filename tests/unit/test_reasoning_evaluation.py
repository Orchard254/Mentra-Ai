from pathlib import Path

import pytest

from mentra.data.reasoning import PHASES
from mentra.evaluation.reasoning import evaluate_reasoning_candidate
from mentra.tokenization.bpe import ByteBPE
from mentra.training.reasoning import ReasoningOptions, train_reasoning


FIXTURE_TOKENIZER = Path(__file__).resolve().parents[1] / "fixtures" / "mentra-frozen-tokenizer.json"


def _record(record_id, source_document, domain):
    return {
        "record_id": record_id,
        "source_document": source_document,
        "domain": domain,
        "question": "Explain a simple relationship and compare two examples.",
        "phases": {
            key: f"Phase {index + 1} explains and checks the relationship."
            for index, (key, _) in enumerate(PHASES)
        },
    }


def test_reasoning_candidate_is_evaluable_without_converting_accepted_checkpoint(tmp_path):
    tokenizer = ByteBPE.load(FIXTURE_TOKENIZER)
    train = [
        _record("TRAIN-001", "train-source-a", "Mathematics"),
        _record("TRAIN-002", "train-source-b", "Physics"),
    ]
    development = [_record("DEV-001", "development-source", "Biology")]
    options = ReasoningOptions(
        profile="smoke",
        epochs=1,
        gradient_accumulation_steps=2,
        checkpoint_every_updates=1,
        early_stopping_patience=1,
        require_t4=False,
    )
    run = train_reasoning(
        train,
        development,
        tokenizer,
        tmp_path / "candidate",
        options,
        manifest_sha256="a" * 64,
    )
    assert run["status"] == "candidate_only"
    heldout = [
        _record("TEST-001", "test-source-a", "Mathematics"),
        _record("TEST-002", "test-source-b", "Physics"),
    ]
    heldout[0]["question"] += " Correct the misconception that both examples must match."
    destination = tmp_path / "candidate" / "heldout-evaluation.json"
    report = evaluate_reasoning_candidate(
        run["best_checkpoint"],
        heldout,
        tokenizer,
        manifest_sha256="a" * 64,
        output_path=destination,
        max_generation_examples=2,
        max_new_tokens=8,
        device="cpu",
    )
    assert report["heldout_examples"] == 2
    assert set(report["phase_losses"]) == {key for key, _ in PHASES}
    assert set(report["domain_phase_losses"]) == {"Mathematics", "Physics"}
    assert report["prompt_style_phase_losses"]["contains_misconception_clause"]["examples"] == 1
    assert report["prompt_style_phase_losses"]["no_misconception_clause"]["examples"] == 1
    assert report["selection_used"] is False
    assert report["hyperparameter_tuning_used"] is False
    assert len(report["generation_samples"]) == 2
    assert destination.is_file()


def test_reasoning_candidate_rejects_manifest_or_tokenizer_mismatch(tmp_path):
    tokenizer = ByteBPE.load(FIXTURE_TOKENIZER)
    # A tiny candidate is sufficient to exercise the immutable metadata boundary.
    from mentra.modeling.language import LanguageConfig, LanguageModel
    from mentra.training.reasoning_runtime import _atomic_torch_save

    model = LanguageModel(LanguageConfig.smoke())
    checkpoint = tmp_path / "best.pt"
    state = {
        "schema": "mentra-reasoning-training-v1",
        "config": model.cfg.__dict__,
        "tokenizer_sha256": tokenizer.sha256,
        "manifest_sha256": "b" * 64,
        "model": model.state_dict(),
    }
    _atomic_torch_save(state, checkpoint)
    row = _record("TEST-001", "test-source", "Mathematics")
    with pytest.raises(ValueError, match="different reasoning dataset manifest"):
        evaluate_reasoning_candidate(
            checkpoint, [row], tokenizer, manifest_sha256="c" * 64, device="cpu"
        )
