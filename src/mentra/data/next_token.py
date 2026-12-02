"""Deterministic, isolated progressive ASCII next-token curriculum.

Documents contain only a bare ASCII sequence.  The existing causal language
model adds BOS/EOS and shifts labels; no instruction wrapper or separate
answer-copy task is introduced.  Construction is pure; file output is explicit.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .documents import STAGES, validate_documents

SCHEMA = "mentra-foundational-next-token-v1"
LESSON_ID = "V2/foundational-next-token"
DATASET_NAME = "foundational_next_token"
UPPERCASE = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LOWERCASE = "abcdefghijklmnopqrstuvwxyz"
MAX_STAGE = 26
SEED = 42
LICENSE = "CC0-1.0"
VERSION = "1.0.0"
PROVENANCE = "Mentra original deterministic ASCII; no external or pretrained source"

# Thresholds are proposed advancement gates, not measured results.  0.95 and
# EOS=1.0 retain the existing Academy/F0 conventions; a 0.05 gap is the
# held-out companion to the 0.95 bar; retention uses RetentionPolicy's 0.25.
PROGRESSION_GATE = {
    "schema": "mentra-foundational-next-token-gate-v1",
    "min_next_token_accuracy": 0.95,
    "min_non_eos_next_token_accuracy": 0.95,
    "min_sequence_completion_accuracy": 0.95,
    "min_eos_accuracy": 1.0,
    "min_uppercase_accuracy": 0.95,
    "min_lowercase_accuracy": 0.95,
    "min_unfamiliar_prefix_accuracy": 0.95,
    "max_memorization_gap": 0.05,
    "max_retention_loss_increase": 0.25,
    "finite_loss_required": True,
    "memorization_gap_definition": "heldout next-token accuracy minus separate training next-token accuracy at same stage",
    "not_sufficient_for_checkpoint_acceptance": True,
    "retention_and_prior_skill_review_required_separately": True,
}


@dataclass(frozen=True)
class FoundationalCurriculum:
    """Separate training and held-out documents; no model state is included."""

    train: tuple[dict, ...]
    heldout: tuple[dict, ...]
    manifest: dict


def _document(identity: str, text: str, *, split: str, case: str, stage: int,
              storage_location: str, family: str, template_family: str) -> dict:
    if not text or not text.isascii() or text not in {text.upper(), text.lower()}:
        raise ValueError("curriculum text must be nonempty ASCII and case-consistent")
    if not all(character.isalpha() for character in text):
        raise ValueError("curriculum text must contain letters only")
    if split not in {"train", "development", "sealed"}:
        raise ValueError("invalid document split")
    if case not in {"uppercase", "lowercase"}:
        raise ValueError("invalid case")
    if stage not in STAGES:
        raise ValueError("invalid native document stage")
    return {
        "schema": "mentra-document-v1",
        "id": identity,
        "text": text,
        "answer_prefix": "",
        "license": LICENSE,
        "provenance": PROVENANCE,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "language": "en",
        "stage": stage,
        "family": family,
        "template_family": template_family,
        "version": VERSION,
        "storage_location": storage_location,
        "approved": True,
        "split": split,
        "curriculum_stage": len(text),
        "case": case,
        "sequence_length": len(text),
        "objective": "causal_autoregressive_next_token",
    }


def _canonical(stage: int, case: str) -> str:
    alphabet = UPPERCASE if case == "uppercase" else LOWERCASE
    return alphabet[:stage]


def _novel(stage: int, case: str) -> str:
    """A held-out rotation, never the exact canonical training document."""
    canonical = _canonical(stage, case)
    if stage == 1:
        # Stage 1 teaches A/a; Z/z cannot equal that training document.
        return "Z" if case == "uppercase" else "z"
    return canonical[1:] + canonical[0]


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _assert_disjoint(groups: Iterable[tuple[dict, ...]]) -> None:
    """Reject exact/normalized ID/text leakage across splits.

    Existing ``validate_documents`` separately checks family/template leakage.
    Case is preserved: ``A`` and ``a`` are distinct documents.
    """
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    for group in groups:
        local_ids: set[str] = set()
        local_text: set[str] = set()
        for row in group:
            identity = row["id"]
            text = _normalized(row["text"])
            if identity in local_ids or text in local_text:
                raise ValueError("duplicate ID or normalized text within split")
            if identity in seen_ids or text in seen_text:
                raise ValueError("training/held-out ID or normalized-text leakage")
            local_ids.add(identity)
            local_text.add(text)
        seen_ids.update(local_ids)
        seen_text.update(local_text)


def make_foundational_curriculum() -> FoundationalCurriculum:
    """Build 26 uppercase + 26 lowercase train rows and disjoint held-out rows.

    Stage ``n`` has length ``n``: A/a ... prefix through the first ``n``
    letters.  Stage 1 has only A/a; later stages add one letter per case.
    Held-out rows use a one-position rotation, or Z/z at stage 1, and have
    separate IDs/families.  The native ``stage`` remains ``letters``; ordering
    is carried by ``curriculum_stage`` and the train file order.
    """
    train: list[dict] = []
    heldout: list[dict] = []
    root = f"datasets/curricula/{DATASET_NAME}"
    for stage in range(1, MAX_STAGE + 1):
        for case in ("uppercase", "lowercase"):
            text = _canonical(stage, case)
            train.append(_document(
                f"foundational-train-s{stage:02d}-{case}", text,
                split="train", case=case, stage="letters",
                storage_location=f"{root}/train.jsonl",
                family=f"canonical-stage-{stage:02d}-{case}-train",
                template_family=f"canonical-stage-{stage:02d}-train",
            ))
            novel = _novel(stage, case)
            heldout.append(_document(
                f"foundational-heldout-s{stage:02d}-{case}", novel,
                split="development", case=case, stage="letters",
                storage_location=f"{root}/heldout.jsonl",
                family=f"heldout-stage-{stage:02d}-{case}",
                template_family=f"heldout-stage-{stage:02d}",
            ))
    validate_documents(list(train))
    validate_documents(list(heldout))
    validate_documents(list(train) + list(heldout))
    _assert_disjoint((tuple(train), tuple(heldout)))
    stages = []
    for stage in range(1, MAX_STAGE + 1):
        stages.append({
            "stage": stage,
            "sequence_length": stage,
            "native_document_stage": "letters",
            "uppercase_example": _canonical(stage, "uppercase"),
            "lowercase_example": _canonical(stage, "lowercase"),
            "training_document_ids": [
                f"foundational-train-s{stage:02d}-uppercase",
                f"foundational-train-s{stage:02d}-lowercase",
            ],
            "heldout_document_ids": [
                f"foundational-heldout-s{stage:02d}-uppercase",
                f"foundational-heldout-s{stage:02d}-lowercase",
            ],
        })
    manifest = {
        "schema": SCHEMA,
        "lesson_id": LESSON_ID,
        "objective": "causal autoregressive next-token prediction; no instruction tuning",
        "seed": SEED,
        "max_stage": MAX_STAGE,
        "stage_count": MAX_STAGE,
        "training_documents": len(train),
        "heldout_documents": len(heldout),
        "uppercase_preserved": True,
        "lowercase_preserved": True,
        "case_folding_for_tokens": False,
        "bare_sequences": True,
        "answer_masked": False,
        "answer_prefix": "",
        "training_split": "train",
        "heldout_split": "development (separate file; not used for teaching)",
        "source_license": LICENSE,
        "provenance": PROVENANCE,
        "native_tokenization": "frozen V2 ByteBPE payload; ByteLevelTokenizer bypasses merges; no case folding",
        "special_tokens": {"PAD": 0, "BOS": 1, "EOS": 2, "DOCSEP": 3, "BYTE_OFFSET": 4},
        "recommended_training_order": "stage 1 through 26; uppercase/lowercase each stage; no automatic advancement",
        "progression_gate": PROGRESSION_GATE,
        "no_model_weights_or_checkpoint_changes": True,
        "no_accepted_ledger_changes": True,
        "stages": stages,
    }
    return FoundationalCurriculum(tuple(train), tuple(heldout), manifest)


def write_foundational_curriculum(directory: str | Path) -> FoundationalCurriculum:
    """Explicitly write readable JSONL/JSON; never write model artifacts."""
    curriculum = make_foundational_curriculum()
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", curriculum.train), ("heldout.jsonl", curriculum.heldout)):
        with (output / name).open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (output / "curriculum.json").write_text(
        json.dumps(curriculum.manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    return curriculum


def curriculum_as_json(curriculum: FoundationalCurriculum) -> dict:
    """Return a JSON-safe representation without changing the input."""
    return asdict(curriculum)
