"""Focused tests for progressive causal data and read-only native evaluation."""
import copy

import pytest
import torch

from mentra.data.documents import windows
from mentra.data.next_token import MAX_STAGE, UPPERCASE, LOWERCASE, make_foundational_curriculum
from mentra.evaluation.next_token import (
    BOS, EOS, PAD, assert_no_training_overlap, evaluate_foundational, evaluate_next_token, generate_sequence,
)
from mentra.evaluation.progression import progression_gate
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import ByteBPE
from mentra.tokenization.byte_level import ByteLevelTokenizer


def _tokenizer() -> ByteLevelTokenizer:
    base = ByteBPE((), (("foundational-test", "0" * 64),))
    return ByteLevelTokenizer(base)


def _model() -> LanguageModel:
    torch.manual_seed(42)
    return LanguageModel(LanguageConfig.smoke())


def test_progressive_stages_are_length_one_through_26_and_case_preserving():
    curriculum = make_foundational_curriculum()
    assert curriculum.manifest["stage_count"] == MAX_STAGE == 26
    assert curriculum.manifest["answer_masked"] is False
    assert curriculum.manifest["answer_prefix"] == ""
    assert curriculum.manifest["case_folding_for_tokens"] is False
    assert len(curriculum.train) == len(curriculum.heldout) == 52
    for stage in range(1, 27):
        for case, alphabet in (("uppercase", UPPERCASE), ("lowercase", LOWERCASE)):
            train = next(row for row in curriculum.train
                         if row["curriculum_stage"] == stage and row["case"] == case)
            heldout = next(row for row in curriculum.heldout
                           if row["curriculum_stage"] == stage and row["case"] == case)
            assert train["text"] == alphabet[:stage]
            assert len(train["text"]) == stage
            assert train["split"] == "train" and heldout["split"] == "development"
            assert train["answer_prefix"] == heldout["answer_prefix"] == ""
            assert train["text"] != heldout["text"]
    assert curriculum.train[0]["text"] == "A" and curriculum.train[1]["text"] == "a"
    assert curriculum.train[-2]["text"] == UPPERCASE and curriculum.train[-1]["text"] == LOWERCASE


def test_causal_target_alignment_for_abc_and_single_letters_without_identity_copy_task():
    tokenizer = _tokenizer()
    curriculum = make_foundational_curriculum()
    abc = next(row for row in curriculum.train if row["text"] == "ABC" or row["id"].endswith("s03-uppercase"))
    # Use a real curriculum stage-3 document; no constructed separate answer field.
    assert abc["text"] == "ABC"
    data = windows([abc], tokenizer, 8, split="train")
    x = [value for value in data.inputs[0].tolist() if value != PAD]
    y = [value for value in data.targets[0].tolist() if value != PAD]
    assert x == [BOS, ord("A") + 4, ord("B") + 4, ord("C") + 4]
    assert y == [ord("A") + 4, ord("B") + 4, ord("C") + 4, EOS]
    assert y == x[1:] + [EOS]
    assert 3 not in x and 3 not in y  # no inserted DOCSEP
    lower = windows([next(row for row in curriculum.train if row["text"] == "abc")], tokenizer, 8, split="train")
    assert lower.targets[0][:4].tolist() == [ord("a") + 4, ord("b") + 4, ord("c") + 4, EOS]
    single = windows([curriculum.train[0]], tokenizer, 8, split="train")
    sx = [v for v in single.inputs[0].tolist() if v != PAD]
    sy = [v for v in single.targets[0].tolist() if v != PAD]
    assert sx == [BOS, ord("A") + 4] and sy == [ord("A") + 4, EOS]
    assert single.document_ids == (curriculum.train[0]["id"],)


def test_raw_letter_tokens_do_not_casefold_or_apply_bpe_merges():
    tokenizer = _tokenizer()
    assert tokenizer.encode("ABCabc") == [ord(c) + 4 for c in "ABCabc"]
    assert tokenizer.decode(tokenizer.encode("ABCabc")) == "ABCabc"
    assert tokenizer.encode("a") != tokenizer.encode("A")


def test_read_only_native_evaluation_raw_outputs_metrics_and_state_restoration():
    model = _model()
    model.train()
    tokenizer = _tokenizer()
    curriculum = make_foundational_curriculum()
    heldout = list(curriculum.heldout[:4])
    training = list(curriculum.train)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    before_training = model.training
    result = evaluate_foundational(model, tokenizer, heldout, training_records=training, windows_length=32)
    assert result["read_only"] and result["no_retries"] and result["no_answer_correction"]
    assert result["no_grammar_constraints"] and result["no_hardcoded_expected_outputs"]
    assert result["no_model_or_checkpoint_writes"] and result["heldout"]
    next_token = result["next_token"]
    assert next_token["tokens"] > 0 and next_token["token_predictions"]
    assert 0.0 <= next_token["next_token_accuracy"] <= 1.0
    assert 0.0 <= next_token["non_eos_next_token_accuracy"] <= 1.0
    assert 0.0 <= next_token["eos_accuracy"] <= 1.0
    assert next_token["loss"] >= 0.0 and next_token["finite_loss"]
    assert next_token["padded_positions_ignored"] and next_token["no_cross_document_windows"]
    assert set(next_token["by_stage"]) == {"1", "2"}
    assert set(next_token["by_case"]) == {"uppercase", "lowercase"}
    assert next_token["by_length"] and next_token["by_stage_case"]
    generation = result["generation"]
    assert generation["all_prefixes"] and generation["raw_generated_outputs"]
    assert "sequence_completion_accuracy" in generation and "eos_accuracy" in generation
    assert generation["unfamiliar_prefix"]["count"] >= 1
    assert generation["unfamiliar_prefix_by_stage"]
    assert generation["by_stage"] and generation["by_case"] and generation["by_length"] and generation["by_stage_case"]
    first = generation["raw_generated_outputs"][0]
    assert first["attempts"] == 1 and first["no_retries"] and not first["answer_correction"]
    assert first["raw_output_unedited"] and not first["grammar_constraints"]
    assert first["generated_token_ids"] == first["raw_generated_output"]
    assert first["termination_correct"] == first["eos_generated"] == first["eos_accuracy"]
    assert model.training == before_training
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), name
    assert all(parameter.grad is None for parameter in model.parameters())


def test_generation_has_no_retry_mask_answer_correction_or_hardcoded_target_insertion():
    model = _model()
    result = generate_sequence(model, _tokenizer(), "ZQ", prefix_length=1, training_records=make_foundational_curriculum().train)
    assert result["input_prompt"] == "Z" and result["expected_continuation"] == "Q"
    assert result["attempts"] == 1 and result["no_retries"] and not result["answer_correction"]
    assert result["no_grammar_constraints"] and result["no_hardcoded_expected_outputs"]
    assert result["stop_only_at_eos_or_budget"] and result["raw_output_unedited"]
    assert result["raw_generated_output"] == result["generated_token_ids"]
    assert result["raw_output_text"] == _tokenizer().decode(
        result["completion_token_ids"], errors="replace")
    assert result["sequence_completion_accuracy"] in {0, 1}
    assert result["eos_accuracy"] in {0, 1}


def test_heldout_disjointness_and_non_promoting_gate():
    curriculum = make_foundational_curriculum()
    assert_no_training_overlap(list(curriculum.train), list(curriculum.heldout))
    leaked = copy.deepcopy(list(curriculum.heldout))
    leaked[0]["text"] = curriculum.train[0]["text"]
    leaked[0]["sha256"] = curriculum.train[0]["sha256"]
    with pytest.raises(ValueError, match="overlap"):
        assert_no_training_overlap(list(curriculum.train), leaked)
    model = _model()
    result = evaluate_foundational(model, _tokenizer(), list(curriculum.heldout[:2]),
                                    training_records=list(curriculum.train), windows_length=32)
    gate = progression_gate(result, 1)
    assert gate["promotion"] is False and gate["automatic_advancement"] is False
    assert gate["retention_checked"] is False and gate["not_sufficient_for_checkpoint_acceptance"]
    assert gate["retention_and_prior_skill_review_required_separately"]
    assert gate["retention_max_loss_increase"] == 0.25
    assert "memorization_distinction" in gate and "memorization_gap_checked" in gate


def test_existing_next_token_metrics_still_use_real_shifted_windows():
    model = _model()
    curriculum = make_foundational_curriculum()
    data = windows(list(curriculum.heldout[:2]), _tokenizer(), 32, split="development")
    metrics = evaluate_next_token(model, _tokenizer(), list(curriculum.heldout[:2]), windows_length=32)
    assert metrics["tokens"] == int((data.targets != PAD).sum())
    assert metrics["token_predictions"]
