"""Deterministic, isolated progressive ASCII next-token curriculum.

Documents contain only a bare ASCII sequence.  The existing causal language
model adds BOS/EOS and shifts labels; no instruction wrapper or separate
answer-copy task is introduced.  Construction is pure; file output is explicit.

Progression (all 26 uppercase + all 26 lowercase preserved, never case-folded):

* Stage 1: every individual letter ``A, a, B, b, ..., Z, z`` as a separate
  document.  Genuine causal targets are ``BOS -> letter`` and ``letter -> EOS``;
  single-letter training is NOT proof of general continuation.  No disjoint
  single-letter held-out exists (stage-1 teaches every letter), so stage-1
  held-out is empty and stage-1 evaluation measures all 52 letters while
  unfamiliar-prefix metrics are ``not_applicable``; held-out separation +
  no-leakage are enforced wherever held-out documents exist.
* Stage 2: adjacent case-preserving pairs ``AB, ab, BC, bc, ..., YZ, yz``;
  held-out uses disjoint non-adjacent / reverse-adjacent combinations and
  starting positions.
* Stage ``n >= 3``: canonical prefix ``A..n`` / ``a..n``; held-out uses disjoint
  rotations, reversed, and (where disjoint) unfamiliar combinations; never the
  exact canonical training document; never a training or replay source.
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
NOT_APPLICABLE = "not_applicable"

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
    "unfamiliar_prefix_not_applicable_at_stage_1": True,
    "not_applicable": NOT_APPLICABLE,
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


def _alphabet(case: str) -> str:
    return UPPERCASE if case == "uppercase" else LOWERCASE


def _canonical(stage: int, case: str) -> str:
    return _alphabet(case)[:stage]


def _stage1_letters(case: str) -> list[str]:
    """All 26 individual letters of one case (caller orders A/a interleave)."""
    return list(_alphabet(case))


def _adjacent_pairs(case: str) -> list[str]:
    alphabet = _alphabet(case)
    return [alphabet[i] + alphabet[i + 1] for i in range(len(alphabet) - 1)]


def _stage2_heldout(case: str) -> list[str]:
    """Disjoint non-adjacent + reverse-adjacent pairs; not canonical training."""
    alphabet = _alphabet(case)
    adjacent = set(_adjacent_pairs(case))
    size = len(alphabet)
    gap2 = [alphabet[i] + alphabet[(i + 2) % size] for i in range(size)]
    reverse = [alphabet[i + 1] + alphabet[i] for i in range(size - 1)]
    chosen: list[str] = []
    seen = set(adjacent)
    for text in (*gap2, *reverse):
        if text not in seen:
            seen.add(text)
            chosen.append(text)
    return chosen


def _stage_n_heldout(stage: int, case: str) -> list[str]:
    """Disjoint rotations + reversed canonical; never exact training text."""
    canonical = _canonical(stage, case)
    variants = [canonical[k:] + canonical[:k] for k in range(1, stage)] + [canonical[::-1]]
    chosen: list[str] = []
    seen = {canonical}
    for text in variants:
        if text not in seen:
            seen.add(text)
            chosen.append(text)
    return chosen


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _assert_disjoint(groups: Iterable[tuple[dict, ...]]) -> None:
    """Reject exact/normalized ID/text leakage across splits; case preserved."""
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
    """Build progressive causal-next-token train + disjoint held-out rows.

    Stage 1: 52 single-letter train documents; no disjoint single-letter
    held-out (all letters taught); stage-1 held-out empty. Stage 2: adjacent
    case-preserving pairs + disjoint held-out combinations. Stage n>=3:
    canonical prefix + disjoint rotation/reversed held-out. Strict IDs,
    families, templates, hashes; case preserved; no model state.
    """
    train: list[dict] = []
    heldout: list[dict] = []
    root = f"datasets/curricula/{DATASET_NAME}"

    def add(split: str, stage: int, case: str, text: str, tag: str) -> None:
        target = train if split == "train" else heldout
        name = "train" if split == "train" else "heldout"
        target.append(_document(
            f"foundational-{name}-s{stage:02d}-{case}-{tag}", text,
            split="train" if split == "train" else "development", case=case, stage="letters",
            storage_location=f"{root}/{name}.jsonl",
            family=f"{name}-stage-{stage:02d}-{case}-{tag}",
            template_family=f"{name}-stage-{stage:02d}-{tag}",
        ))

    # Stage 1: every uppercase + lowercase individual letter; order A a B b ...
    for letter_index in range(26):
        for case, alphabet in (("uppercase", UPPERCASE), ("lowercase", LOWERCASE)):
            letter = alphabet[letter_index]
            add("train", 1, case, letter, letter.lower() if case == "lowercase" else letter)
    # Stage 2: adjacent pairs AB/ab BC/bc ... YZ/yz + disjoint held-out combos.
    for case in ("uppercase", "lowercase"):
        for pair in _adjacent_pairs(case):
            add("train", 2, case, pair, pair)
        for tag, text in enumerate(_stage2_heldout(case), start=1):
            add("heldout", 2, case, text, f"combo{tag:02d}")
    # Stage n>=3: canonical prefix + disjoint rotation/reversed held-out.
    for stage in range(3, MAX_STAGE + 1):
        for case in ("uppercase", "lowercase"):
            add("train", stage, case, _canonical(stage, case), "canonical")
            for tag, text in enumerate(_stage_n_heldout(stage, case), start=1):
                add("heldout", stage, case, text, f"variant{tag:02d}")

    validate_documents(list(train))
    validate_documents(list(heldout))
    _assert_disjoint((tuple(train), tuple(heldout)))

    def stage_ids(name: str, stage: int) -> list[str]:
        return sorted(row["id"] for row in (train if name == "train" else heldout)
                      if row["curriculum_stage"] == stage)

    stages = []
    for stage in range(1, MAX_STAGE + 1):
        example = _canonical(stage, "uppercase")
        stages.append({
            "stage": stage,
            "sequence_length": stage,
            "native_document_stage": "letters",
            "uppercase_example": example,
            "lowercase_example": _canonical(stage, "lowercase"),
            "training_document_ids": stage_ids("train", stage),
            "heldout_document_ids": stage_ids("heldout", stage),
            "unfamiliar_prefix_applicable": stage > 1,
        })
    manifest = {
        "schema": SCHEMA,
        "lesson_id": LESSON_ID,
        "objective": "causal autoregressive next-token prediction; no instruction tuning",
        "seed": SEED,
        "max_stage": MAX_STAGE,
        "stage_count": MAX_STAGE,
        "stage_1": "52 individual letters A,a,B,b,...,Z,z; BOS->letter + letter->EOS; not proof of general continuation",
        "stage_2": "adjacent case-preserving pairs AB,ab,BC,bc,...,YZ,yz",
        "stage_n_ge_3": "canonical prefix length n; progressive to full 26-letter sequences",
        "training_documents": len(train),
        "heldout_documents": len(heldout),
        "stage_1_heldout": "empty: all 52 individual letters are taught; strict no-leakage; unfamiliar_prefix=not_applicable",
        "uppercase_preserved": True,
        "lowercase_preserved": True,
        "case_folding_for_tokens": False,
        "bare_sequences": True,
        "answer_masked": False,
        "answer_prefix": "",
        "not_applicable": NOT_APPLICABLE,
        "training_split": "train",
        "heldout_split": "development (separate file; not used for teaching; never in training or replay)",
        "source_license": LICENSE,
        "provenance": PROVENANCE,
        "native_tokenization": "frozen V2 ByteBPE payload; ByteLevelTokenizer bypasses merges; no case folding",
        "special_tokens": {"PAD": 0, "BOS": 1, "EOS": 2, "DOCSEP": 3, "BYTE_OFFSET": 4},
        "recommended_training_order": "stage 1 through 26; no automatic advancement; gate + retention review separately",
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
