"""Explicit split loading and deterministic input provenance for initial native LM training.

This is a text-corpus validator, not a semantic near-duplicate detector. A serious
model release needs a separate contamination audit for large external corpora.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch

from ..tokenization.byte import ByteTokenizer


@dataclass(frozen=True)
class Corpus:
    train: torch.Tensor
    val: torch.Tensor
    train_sha256: str
    val_sha256: str
    train_bytes: int
    val_bytes: int


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_corpus(train_file: str | Path, val_file: str | Path, context_size: int) -> Corpus:
    """Require explicit, separate, non-identical train/val files; no implicit auto-split."""
    train_path, val_path = Path(train_file).resolve(), Path(val_file).resolve()
    if train_path == val_path:
        raise ValueError("train and validation paths must be different")
    train, val = train_path.read_bytes(), val_path.read_bytes()
    if len(train) <= context_size or len(val) <= context_size:
        raise ValueError("both datasets must exceed context_size in bytes")
    if sha256_bytes(train) == sha256_bytes(val):
        raise ValueError("train and validation file contents are identical")
    # Detect exact shared substantive *lines*, not superficial punctuation or whitespace.
    def signature_lines(content: bytes) -> set[bytes]:
        return {line.strip() for line in content.splitlines() if len(line.strip()) >= 12}
    collision = signature_lines(train) & signature_lines(val)
    if collision:
        raise ValueError("exact content leakage: substantive lines occur in both splits")
    # ByteTokenizer uses UTF-8 and explicitly rejects invalid UTF-8 source input.
    tok = ByteTokenizer()
    return Corpus(
        train=torch.tensor(tok.encode(train.decode("utf-8")), dtype=torch.long),
        val=torch.tensor(tok.encode(val.decode("utf-8")), dtype=torch.long),
        train_sha256=sha256_bytes(train), val_sha256=sha256_bytes(val),
        train_bytes=len(train), val_bytes=len(val),
    )


def sample_batch(data: torch.Tensor, *, batch_size: int, context: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if batch_size < 1 or len(data) <= context:
        raise ValueError("invalid batch size or insufficient tokens")
    starts = torch.randint(0, len(data) - context, (batch_size,))
    offsets = torch.arange(context)
    return (
        data[starts[:, None] + offsets].to(device),
        data[starts[:, None] + offsets + 1].to(device),
    )
@dataclass(frozen=True)
class Exercise:
    """One independently answer-keyed Academy exercise, not raw corpus text."""
    id: str
    lesson_id: str
    skill_family: str
    split: str
    phase: str
    prompt: str
    expected_answer: str
    teaching_hint: str | None


def exercise_prompt(exercise: Exercise, *, with_hint: bool = False) -> str:
    """Identical question framing for training and independent inference."""
    prompt = f"Exercise: {exercise.prompt}\n"
    if with_hint and exercise.teaching_hint:
        prompt += f"Hint: {exercise.teaching_hint}\n"
    return prompt + "Answer: "


def load_exercises(path: str | Path, *, lesson_id: str, split: str) -> tuple[Exercise, ...]:
    """Read published JSONL exercises with explicit split and no silent repairs."""
    if split not in {"train", "diagnostic", "validation"}:
        raise ValueError("only public development splits are accepted here")
    raw = Path(path).read_text(encoding="utf-8")
    if not raw.strip():
        raise ValueError("exercise file is empty")
    import json

    required = {"id", "lesson_id", "skill_family", "split", "phase",
                "prompt", "expected_answer", "teaching_hint", "source"}
    records: list[Exercise] = []
    ids: set[str] = set()
    prompts: set[str] = set()
    for number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"blank exercise line {number}")
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid exercise JSON on line {number}") from exc
        if not isinstance(entry, dict) or set(entry) != required:
            raise ValueError(f"invalid exercise schema on line {number}")
        if not all(isinstance(entry[key], str) and entry[key].strip()
                   for key in required - {"teaching_hint"}):
            raise ValueError(f"missing or invalid exercise field on line {number}")
        if entry["lesson_id"] != lesson_id or entry["split"] != split:
            raise ValueError(f"wrong lesson or split on line {number}")
        if entry["phase"] not in {"worked", "guided", "independent_practice", "diagnostic", "validation"}:
            raise ValueError(f"unknown teaching phase on line {number}")
        if (entry["teaching_hint"] is not None
                and (not isinstance(entry["teaching_hint"], str) or not entry["teaching_hint"].strip())):
            raise ValueError(f"invalid hint on line {number}")
        if split != "train" and entry["teaching_hint"] is not None:
            raise ValueError("evaluation exercises may not provide hints")
        if "\n" in entry["prompt"] or "\r" in entry["prompt"] or any(
            mark in entry["expected_answer"] for mark in "\n\r"
        ):
            raise ValueError(f"multiline prompt or answer on line {number}")
        if entry["id"] in ids or entry["prompt"].strip() in prompts:
            raise ValueError(f"duplicate exercise on line {number}")
        ids.add(entry["id"])
        prompts.add(entry["prompt"].strip())
        records.append(Exercise(**{k: entry[k] for k in Exercise.__dataclass_fields__}))
    return tuple(records)


def reject_exercise_overlap(train: tuple[Exercise, ...], other: tuple[Exercise, ...]) -> None:
    """Reject exact development example reuse, while allowing shared alphabet symbols."""
    train_ids = {x.id for x in train}
    train_prompts = {x.prompt.strip() for x in train}
    if any(x.id in train_ids or x.prompt.strip() in train_prompts for x in other):
        raise ValueError("exercise leakage across splits")
@dataclass(frozen=True)
class FoundationExample:
    """Raw one-symbol continuation; there are no English instructions or answer labels."""
    id: str
    stage: str
    split: str
    pattern_family: str
    prefix: str
    expected_next: str
    source: str


def load_foundation(path: str | Path, *, split: str) -> tuple[FoundationExample, ...]:
    """Validate independently keyed public P0 raw-symbol episodes."""
    import json

    if split not in {"train", "validation", "diagnostic"}:
        raise ValueError("only public foundation development splits are allowed")
    rows = Path(path).read_text(encoding="utf-8").splitlines()
    if not rows:
        raise ValueError("empty foundation exercise file")
    seen_ids: set[str] = set()
    seen_prefixes: set[str] = set()
    found = []
    required = set(FoundationExample.__dataclass_fields__)
    for number, line in enumerate(rows, 1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid foundation JSON at line {number}") from exc
        if not isinstance(obj, dict) or set(obj) != required:
            raise ValueError(f"invalid foundation schema at line {number}")
        if any(not isinstance(v, str) or not v for v in obj.values()):
            raise ValueError(f"invalid foundation field at line {number}")
        if (obj["stage"] != "K0.P0" or obj["split"] != split or
                obj["pattern_family"] != "repeat_symbol" or
                obj["source"] != "project_generated_original"):
            raise ValueError(f"wrong foundation stage or split at line {number}")
        prefix, answer = obj["prefix"], obj["expected_next"]
        if not (2 <= len(prefix) <= 12 and len(answer) == 1 and
                prefix.isascii() and prefix.islower() and prefix.isalpha() and
                len(set(prefix)) == 1 and answer == prefix[-1]):
            raise ValueError(f"independent repetition oracle rejected line {number}")
        if obj["id"] in seen_ids or prefix in seen_prefixes:
            raise ValueError(f"duplicate foundation example at line {number}")
        seen_ids.add(obj["id"])
        seen_prefixes.add(prefix)
        found.append(FoundationExample(**obj))
    return tuple(found)


def reject_foundation_overlap(train: tuple[FoundationExample, ...],
                              validation: tuple[FoundationExample, ...]) -> None:
    ids = {x.id for x in train}
    prompts = {x.prefix for x in train}
    if any(x.id in ids or x.prefix in prompts for x in validation):
        raise ValueError("foundation train/validation leakage")
@dataclass(frozen=True)
class RelationExample:
    """A raw, independently oracle-checked symbol-pair identity exercise."""
    id: str
    stage: str
    split: str
    cohort: str
    left: str
    right: str
    prefix: str
    expected_next: str
    source: str


def load_relations(path: str | Path, *, split: str) -> tuple[RelationExample, ...]:
    """No English prompts: a|a=1 (same) or a|b=0 (different)."""
    import json

    if split not in {"train", "validation", "diagnostic"}:
        raise ValueError("relation loader only accepts public development splits")
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("empty relation data")
    allowed = set(RelationExample.__dataclass_fields__)
    seen_ids: set[str] = set()
    seen_prefixes: set[str] = set()
    result = []
    for line_no, line in enumerate(lines, 1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as err:
            raise ValueError(f"invalid relation JSON at line {line_no}") from err
        if not isinstance(obj, dict) or set(obj) != allowed:
            raise ValueError(f"invalid relation schema at line {line_no}")
        if any(not isinstance(v, str) or not v for v in obj.values()):
            raise ValueError(f"invalid relation field at line {line_no}")
        a, b = obj["left"], obj["right"]
        allowed_cohorts = {
            "train": {"train_seen_symbols"},
            "validation": {"lesson_heldout_symbols"},
            "diagnostic": {"lesson_heldout_symbols", "new_combinations_of_train_symbols"},
        }
        if (obj["stage"] != "K0.P1" or obj["split"] != split or
                obj["cohort"] not in allowed_cohorts[split] or
                obj["source"] != "project_generated_original" or
                len(a) != 1 or len(b) != 1 or
                not (a.isascii() and b.isascii() and a.islower() and b.islower()
                     and a.isalpha() and b.isalpha()) or
                obj["prefix"] != f"{a}|{b}=" or
                obj["expected_next"] != ("1" if a == b else "0")):
            raise ValueError(f"relation oracle or provenance rejected line {line_no}")
        if obj["id"] in seen_ids or obj["prefix"] in seen_prefixes:
            raise ValueError(f"duplicate relation example at line {line_no}")
        seen_ids.add(obj["id"])
        seen_prefixes.add(obj["prefix"])
        result.append(RelationExample(**obj))
    return tuple(result)


def reject_relation_overlap(a: tuple[RelationExample, ...],
                            b: tuple[RelationExample, ...]) -> None:
    ids = {x.id for x in a}
    inputs = {x.prefix for x in a}
    if any(x.id in ids or x.prefix in inputs for x in b):
        raise ValueError("relation example leakage across splits")
