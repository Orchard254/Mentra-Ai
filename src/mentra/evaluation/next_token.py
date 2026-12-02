"""Read-only, unedited native V2 next-token and autoregressive evaluation.

No expected answer is inserted into the model prompt, no retry/correction or
grammar/UTF-8 output restriction is applied, and no checkpoint or weights are
written.  Targets are used only after generation to score model outputs.
Unavailable metrics are explicitly ``not_applicable`` (never 0, never silently
passed); separate direct first-token / non-EOS / EOS / full-completion signals.
"""
from __future__ import annotations

import math
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Protocol

import torch

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import load, restore_model, tokenizer_from_state
from ..data.documents import source_digest, validate_documents, windows
from ..data.next_token import NOT_APPLICABLE
from ..modeling.language import LanguageModel
from ..tokenization.bpe import SPECIALS
from ..tokenization.byte_level import ByteLevelTokenizer

SCHEMA = "mentra-foundational-next-token-evaluation-v1"
PAD = SPECIALS["PAD"]
BOS = SPECIALS["BOS"]
EOS = SPECIALS["EOS"]
DOCSEP = SPECIALS["DOCSEP"]
CASES = ("uppercase", "lowercase")


class Tokenizer(Protocol):
    def encode(self, text: str, *, boundaries: bool = False) -> list[int]: ...
    def decode(self, ids, *, errors: str = "strict") -> str: ...


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def assert_no_training_overlap(training_records: list[dict], heldout_records: list[dict]) -> None:
    """Reject shared IDs/text/family/template; preserve case distinctions."""
    if not training_records or not heldout_records:
        raise ValueError("training and held-out records are both required")
    validate_documents(training_records)
    validate_documents(heldout_records)
    training_ids = {row["id"] for row in training_records}
    training_text = {_normalized(row["text"]) for row in training_records}
    for row in heldout_records:
        if row["id"] in training_ids or _normalized(row["text"]) in training_text:
            raise ValueError("held-out document ID/text overlaps training")
    for key in ("family", "template_family"):
        if {row[key] for row in training_records} & {row[key] for row in heldout_records}:
            raise ValueError("held-out family/template overlaps training")


def _case(row: dict) -> str:
    case = row.get("case")
    if case in CASES:
        return case
    text = row["text"]
    if text and all(not character.isalpha() or character.isupper() for character in text):
        return "uppercase"
    if text and all(not character.isalpha() or character.islower() for character in text):
        return "lowercase"
    return "unknown"


def _stage(row: dict) -> int:
    value = row.get("curriculum_stage", len(row["text"]))
    if type(value) is not int or value < 1:
        raise ValueError("curriculum stage must be a positive integer")
    return value


def _length(row: dict) -> int:
    return len(row["text"])


def _new_aggregate() -> dict:
    return {"count": 0, "correct": 0}


def _ratio(numerator: int, denominator: int):
    """Accuracy, or explicit not_applicable when no evidence exists."""
    return numerator / denominator if denominator else NOT_APPLICABLE


def _finish_bucket(bucket: dict) -> dict:
    return {"count": bucket["count"], "correct": bucket["correct"],
            "accuracy": _ratio(bucket["correct"], bucket["count"])}


@torch.no_grad()
def evaluate_next_token(model: LanguageModel, tokenizer: Tokenizer, records: list[dict], *,
                        split: str = "development", windows_length: int | None = None) -> dict:
    """Score every non-PAD shifted target, preserving raw token-level output.

    The existing ``windows`` function creates independent BOS/EOS-delimited,
    left-to-right rows, pads only at row ends, and never crosses documents.
    PAD targets are ignored. No row sampling/truncation. Direct first-token
    prediction, non-EOS continuation, EOS termination and loss stay separate;
    empty-denominator metrics are ``not_applicable``.
    """
    if split not in {"train", "development"}:
        raise ValueError("next-token evaluation split must be train or development")
    if not records or any(row["split"] != split for row in records):
        raise ValueError("mixed/empty or incorrect evaluation split")
    validate_documents(records)
    length = model.cfg.context_size if windows_length is None else windows_length
    if type(length) is not int or length < 2 or length > model.cfg.context_size:
        raise ValueError("windows_length must fit model context and be >=2")
    data = windows(records, tokenizer, length, split=split)  # type: ignore[arg-type]
    by_id = {row["id"]: row for row in records}
    total_loss = 0.0
    total = correct = eos_total = eos_correct = non_eos_total = non_eos_correct = 0
    token_predictions: list[dict] = []
    by_stage: dict[str, dict] = defaultdict(_new_aggregate)
    by_case: dict[str, dict] = defaultdict(_new_aggregate)
    by_length: dict[int, dict] = defaultdict(_new_aggregate)
    by_stage_case: dict[str, dict] = defaultdict(_new_aggregate)
    was_training = model.training
    model.eval()
    try:
        for row_index, (x, y) in enumerate(zip(data.inputs, data.targets)):
            logits, loss = model(x[None], y[None])
            if loss is None or not bool(torch.isfinite(loss)):
                raise ValueError("non-finite evaluation loss")
            predictions = logits.argmax(dim=-1)[0]
            source = by_id[data.document_ids[row_index]]
            stage, case, seq_len = _stage(source), _case(source), _length(source)
            target_list = [int(value) for value in y.tolist()]
            context_list = [int(value) for value in x.tolist() if int(value) != PAD]
            for position, (target, predicted) in enumerate(zip(target_list, predictions.tolist())):
                if target == PAD:
                    continue
                predicted = int(predicted)
                is_correct = predicted == target
                is_eos = target == EOS
                total += 1
                correct += int(is_correct)
                eos_total += int(is_eos)
                eos_correct += int(is_eos and is_correct)
                non_eos_total += int(not is_eos)
                non_eos_correct += int(not is_eos and is_correct)
                token_predictions.append({
                    "document_id": source["id"], "window": row_index, "position": position,
                    "context_token_ids": context_list, "input_token_id": int(x[position]),
                    "target_token_id": target, "predicted_token_id": predicted,
                    "target_token": tokenizer.decode([target], errors="replace"),
                    "predicted_token": tokenizer.decode([predicted], errors="replace"),
                    "is_eos_target": is_eos, "correct": is_correct,
                    "curriculum_stage": stage, "case": case, "sequence_length": seq_len,
                })
                for bucket, key in ((by_stage, str(stage)), (by_case, case),
                                    (by_length, seq_len), (by_stage_case, f"{stage}:{case}")):
                    entry = bucket[key]
                    entry["count"] += 1
                    entry["correct"] += int(is_correct)
            nonpad = sum(target != PAD for target in target_list)  # token-weighted as in LanguageModel
            total_loss += float(loss.detach()) * nonpad
    finally:
        model.train(was_training)
    if not total:
        raise ValueError("no non-PAD evaluation targets")
    loss_value = total_loss / total
    return {
        "schema": SCHEMA, "read_only": True, "no_retries": True, "no_answer_correction": True,
        "no_grammar_constraints": True, "no_model_or_checkpoint_writes": True,
        "split": split, "document_count": len(records), "source_sha256": source_digest(records),
        "windows": len(data.inputs), "windows_length": length,
        "tokenization": "ByteLevelTokenizer-compatible shifted IDs; PAD ignored; no case folding",
        "tokens": total, "correct": correct, "next_token_accuracy": correct / total,
        "non_eos_targets": non_eos_total, "non_eos_correct": non_eos_correct,
        "non_eos_next_token_accuracy": _ratio(non_eos_correct, non_eos_total),
        "eos_targets": eos_total, "eos_correct": eos_correct, "eos_accuracy": _ratio(eos_correct, eos_total),
        "loss": loss_value, "perplexity": math.exp(min(loss_value, 80.0)), "finite_loss": math.isfinite(loss_value),
        "padded_positions_ignored": True, "no_cross_document_windows": True, "not_applicable": NOT_APPLICABLE,
        "token_predictions": token_predictions,
        "by_stage": {key: _finish_bucket(value) for key, value in sorted(by_stage.items())},
        "by_case": {key: _finish_bucket(value) for key, value in sorted(by_case.items())},
        "by_length": {key: _finish_bucket(value) for key, value in sorted(by_length.items())},
        "by_stage_case": {key: _finish_bucket(value) for key, value in sorted(by_stage_case.items())},
    }


@torch.no_grad()
def generate_sequence(model: LanguageModel, tokenizer: Tokenizer, text: str, *, prefix_length: int = 0,
                      max_new_tokens: int | None = None, document_id: str = "raw",
                      curriculum_stage: int | None = None, case: str | None = None,
                      training_records: list[dict] | None = None) -> dict:
    """One raw greedy autoregressive attempt; stop only on EOS or budget.

    No target is added to context, no output token is masked, no UTF-8/grammar
    repair or answer correction is used, and no retry is performed.
    """
    if type(prefix_length) is not int or not 0 <= prefix_length <= len(text):
        raise ValueError("prefix_length outside text")
    if prefix_length == len(text):
        raise ValueError("an empty expected continuation is not a completion case")
    prompt = text[:prefix_length]
    expected_text = text[prefix_length:]
    expected = [*tokenizer.encode(expected_text), EOS]
    budget = len(expected) if max_new_tokens is None else max_new_tokens
    if type(budget) is not int or budget < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if training_records is not None and _normalized(text) in {_normalized(r["text"]) for r in training_records}:
        raise ValueError("generation target overlaps training")
    ids = [BOS, *tokenizer.encode(prompt)]
    generated: list[int] = []
    stage = curriculum_stage if curriculum_stage is not None else len(text)
    case = case or ("uppercase" if text.isupper() else "lowercase" if text.islower() else "unknown")
    was_training = model.training
    model.eval()
    try:
        for _ in range(budget):
            context = torch.tensor([ids[-model.cfg.context_size:]], dtype=torch.long)
            next_id = int(model(context)[0][0, -1].argmax().item())  # raw argmax; no masks/constraints
            generated.append(next_id)
            ids.append(next_id)
            if next_id == EOS:
                break
    finally:
        model.train(was_training)
    completion = generated[:-1] if generated and generated[-1] == EOS else generated
    eos_generated = bool(generated and generated[-1] == EOS)
    exact = generated == expected
    return {
        "schema": SCHEMA, "read_only": True, "no_retries": True, "attempts": 1,
        "no_answer_correction": True, "no_grammar_constraints": True, "no_hardcoded_expected_outputs": True,
        "no_model_or_checkpoint_writes": True, "greedy": True, "stop_only_at_eos_or_budget": True,
        "document_id": document_id, "curriculum_stage": stage, "case": case, "sequence_length": len(text),
        "input_prompt": prompt, "expected_continuation": expected_text, "prefix_length": prefix_length,
        "unfamiliar_prefix": prefix_length > 0, "max_new_tokens": budget,
        "generated_token_ids": generated, "completion_token_ids": completion,
        "expected_token_ids": expected, "expected_completion_token_ids": tokenizer.encode(expected_text),
        "generated_token_count": len(generated), "raw_output_text": tokenizer.decode(completion, errors="replace"),
        "raw_output_with_specials_text": tokenizer.decode(generated, errors="replace"),
        "raw_generated_output": generated, "eos_generated": eos_generated, "terminated": eos_generated,
        "termination_correct": eos_generated, "eos_accuracy": int(eos_generated),
        "stop_reason": "eos" if eos_generated else "max_new_tokens",
        "sequence_completion_accuracy": int(exact), "exact_sequence_accuracy": int(exact),
        "raw_output_unedited": True, "answer_correction": False, "grammar_constraints": False,
    }


def _empty_generation_aggregate() -> dict:
    return {"count": 0, "exact": 0, "eos_correct": 0, "termination_correct": 0}


def _finish_generation_aggregate(bucket: dict) -> dict:
    count = bucket["count"]
    return {"count": count, "sequence_completion_accuracy": _ratio(bucket["exact"], count),
            "eos_accuracy": _ratio(bucket["eos_correct"], count),
            "termination_accuracy": _ratio(bucket["termination_correct"], count),
            "not_applicable": NOT_APPLICABLE if not count else None}


def _add_generation(bucket: dict, result: dict) -> None:
    bucket["count"] += 1
    bucket["exact"] += int(result["sequence_completion_accuracy"])
    bucket["eos_correct"] += int(result["eos_generated"])
    bucket["termination_correct"] += int(result["termination_correct"])


def evaluate_generation(model: LanguageModel, tokenizer: Tokenizer, records: list[dict], *,
                        training_records: list[dict] | None = None, split: str = "development") -> dict:
    """Score all prefixes of separate documents, including k=0 (k=0 vs k>=1 split).

    Unfamiliar-prefix metrics are ``not_applicable`` when no k>=1 prefix
    exists (e.g. stage-1 single-letter documents); never 0 or silently passed.
    """
    if split not in {"train", "development"}:
        raise ValueError("generation split must be train or development")
    if not records or any(row["split"] != split for row in records):
        raise ValueError("generation evaluation requires separate records of the requested split")
    validate_documents(records)
    if training_records is not None:
        assert_no_training_overlap(training_records, records)
    outputs: list[dict] = []
    overall = _empty_generation_aggregate()
    unfamiliar = _empty_generation_aggregate()
    by_stage: dict[int, dict] = defaultdict(_empty_generation_aggregate)
    by_case: dict[str, dict] = defaultdict(_empty_generation_aggregate)
    by_length: dict[int, dict] = defaultdict(_empty_generation_aggregate)
    by_stage_case: dict[str, dict] = defaultdict(_empty_generation_aggregate)
    unfamiliar_by_stage: dict[int, dict] = defaultdict(_empty_generation_aggregate)
    unfamiliar_by_stage_case: dict[str, dict] = defaultdict(_empty_generation_aggregate)
    for row in records:
        text, stage, case = row["text"], _stage(row), _case(row)
        for prefix_length in range(len(text)):
            result = generate_sequence(model, tokenizer, text, prefix_length=prefix_length, document_id=row["id"],
                                       curriculum_stage=stage, case=case, training_records=training_records)
            outputs.append(result)
            _add_generation(overall, result)
            _add_generation(by_stage[stage], result)
            _add_generation(by_case[case], result)
            _add_generation(by_length[len(text)], result)
            _add_generation(by_stage_case[f"{stage}:{case}"], result)
            if prefix_length > 0:  # k>=1 == unfamiliar non-empty prefix
                _add_generation(unfamiliar, result)
                _add_generation(unfamiliar_by_stage[stage], result)
                _add_generation(unfamiliar_by_stage_case[f"{stage}:{case}"], result)
    return {
        "schema": SCHEMA, "read_only": True, "no_retries": True, "no_answer_correction": True,
        "no_grammar_constraints": True, "no_hardcoded_expected_outputs": True, "no_model_or_checkpoint_writes": True,
        "all_prefixes": True, "raw_generated_outputs": outputs, "not_applicable": NOT_APPLICABLE,
        **_finish_generation_aggregate(overall),
        "unfamiliar_prefix": _finish_generation_aggregate(unfamiliar),
        "unfamiliar_prefix_applicable": bool(unfamiliar["count"]),
        "unfamiliar_prefix_by_stage": {k: _finish_generation_aggregate(v) for k, v in sorted(unfamiliar_by_stage.items())},
        "unfamiliar_prefix_by_stage_case": {k: _finish_generation_aggregate(v) for k, v in sorted(unfamiliar_by_stage_case.items())},
        "by_stage": {k: _finish_generation_aggregate(v) for k, v in sorted(by_stage.items())},
        "by_case": {k: _finish_generation_aggregate(v) for k, v in sorted(by_case.items())},
        "by_length": {k: _finish_generation_aggregate(v) for k, v in sorted(by_length.items())},
        "by_stage_case": {k: _finish_generation_aggregate(v) for k, v in sorted(by_stage_case.items())},
    }


def evaluate_stage(model: LanguageModel, tokenizer: Tokenizer, records: list[dict], *, stage: int,
                   training_records: list[dict] | None = None, split: str | None = None,
                   windows_length: int | None = None) -> dict:
    """Read-only stage eval; stage-1 measures all 52 letters, unfamiliar N/A.

    Stage 1 has no non-empty unfamiliar prefix and no disjoint single-letter
    held-out; it evaluates every individual uppercase/lowercase letter as a
    memorization check (``split='train'``, not a claim of generalization) and
    marks unfamiliar-prefix metrics ``not_applicable``. Multi-letter stages use
    separate held-out records and reject training overlap.
    """
    if type(stage) is not int or not 1 <= stage <= 26:
        raise ValueError("stage must be 1..26")
    if not records or any(_stage(row) != stage for row in records):
        raise ValueError("records must be non-empty and match the requested stage")
    split = split or ("train" if stage == 1 else "development")
    next_token = evaluate_next_token(model, tokenizer, records, split=split, windows_length=windows_length)
    if stage == 1:
        generation = evaluate_generation(model, tokenizer, records, training_records=None, split=split)
    else:
        generation = evaluate_generation(model, tokenizer, records, training_records=training_records, split=split)
    return {"schema": SCHEMA, "read_only": True, "stage": stage, "split": split,
            "not_applicable": NOT_APPLICABLE, "next_token": next_token, "generation": generation,
            "no_model_or_checkpoint_writes": True}


def evaluate_foundational(model: LanguageModel, tokenizer: Tokenizer, records: list[dict], *,
                          training_records: list[dict] | None = None, windows_length: int | None = None) -> dict:
    """Combine shifted next-token scoring and raw all-prefix generation."""
    if training_records is not None:
        assert_no_training_overlap(training_records, records)
    next_token = evaluate_next_token(model, tokenizer, records, windows_length=windows_length)
    generation = evaluate_generation(model, tokenizer, records, training_records=training_records)
    return {"schema": SCHEMA, "read_only": True, "no_retries": True, "no_answer_correction": True,
            "no_grammar_constraints": True, "no_hardcoded_expected_outputs": True, "no_model_or_checkpoint_writes": True,
            "heldout": True, "next_token": next_token, "generation": generation}


def evaluate_checkpoint(checkpoint: str | Path, records: list[dict], *, expected_sha256: str | None = None,
                        training_records: list[dict] | None = None, windows_length: int | None = None) -> dict:
    """Strictly load a V2 checkpoint read-only and evaluate without saving."""
    state = load(checkpoint, expected_sha256=expected_sha256)
    model = restore_model(state)  # strict schema, shapes, tying, finite tensors, weight digest
    tokenizer = ByteLevelTokenizer(tokenizer_from_state(state))
    result = evaluate_foundational(model, tokenizer, records, training_records=training_records,
                                    windows_length=windows_length)
    return {**result, "checkpoint": str(Path(checkpoint)),
            "checkpoint_sha256": file_sha256(checkpoint), "weights_sha256": state["weights_sha256"],
            "checkpoint_schema": state["schema"], "tokenizer_sha256": state["tokenizer_sha256"],
            "tokenization_mode": "byte-level raw letters; frozen tokenizer payload unchanged; no merges; no case folding",
            "read_only_checkpoint": True, "no_checkpoint_or_ledger_writes": True}
