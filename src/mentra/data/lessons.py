"""Versioned external educational lessons; strict text-only and split-safe contracts."""
from __future__ import annotations

import json
import math
from decimal import Decimal, InvalidOperation
from dataclasses import dataclass
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..tokenization.bpe import digest
from ..curriculum.strategies import (StrategyInstruction, parse_strategy,
                                   validate_strategy_contract)

SCHEMA = "mentra-exercise-lesson-v1"
PARTITIONS = ("train", "diagnostic", "validation", "transfer", "examination")
EVALUATORS = {"exact", "casefold", "numeric"}


def keys(obj: dict, required: set[str], optional: set[str] = frozenset()) -> None:
    if not isinstance(obj, dict) or required - obj.keys() or obj.keys() - required - optional:
        raise ValueError(f"invalid fields: required={sorted(required)}, received={sorted(obj) if isinstance(obj, dict) else obj}")


def text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def strings(value, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError(f"{name} must be a text list")
    if len(value) != len(set(value)):
        raise ValueError(f"{name} contains duplicates")
    return tuple(value)


def number(value, name: str, low: float, high: float = float("inf")) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"invalid {name}: {value}")
    return value


def provenance(value) -> None:
    keys(value, {"source", "license", "verified", "authorized"})
    text(value["source"], "source"); text(value["license"], "license")
    if value["verified"] is not True or value["authorized"] is not True:
        raise ValueError("teaching labels require verified, authorized provenance")


@dataclass(frozen=True)
class Exercise:
    id: str
    skill: str
    problem: str
    answer: str
    evaluator: str
    explanation: str
    hints: tuple[tuple[int, str], ...]
    worked_steps: tuple[str, ...]
    illustration: str
    difficulty: float
    family: str
    template: str
    generation_group: str
    source_group: str
    language: str
    subject: str
    concepts: tuple[str, ...]
    partition: str
    fingerprint: str
    strategy: StrategyInstruction | None = None

    @classmethod
    def parse(cls, obj: dict, partition: str) -> Exercise:
        required = {"id", "skill", "problem", "answer", "evaluator", "explanation", "hints",
                    "worked_steps", "difficulty", "family", "template", "generation_group",
                    "source_group", "language", "subject", "provenance"}
        keys(obj, required, {"illustration", "concepts", "strategy"})
        if partition not in PARTITIONS:
            raise ValueError("unsupported exercise partition")
        for key in required - {"provenance", "hints", "worked_steps", "difficulty"}:
            text(obj[key], key)
        if obj["evaluator"] not in EVALUATORS:
            raise ValueError("unregistered answer evaluator")
        if obj["evaluator"] == "numeric":
            try:
                if not Decimal(obj["answer"]).is_finite():
                    raise ValueError("numeric evaluator requires a finite numeric target")
            except InvalidOperation as error:
                raise ValueError("numeric evaluator requires a numeric target") from error
        provenance(obj["provenance"])
        if not isinstance(obj["hints"], list):
            raise ValueError("hints must be an ordered list")
        hints = []
        for hint in obj["hints"]:
            keys(hint, {"level", "text"})
            if type(hint["level"]) is not int or not 1 <= hint["level"] <= 5:
                raise ValueError("hint levels must be 1..5")
            hints.append((hint["level"], text(hint["text"], "hint text")))
        if [h[0] for h in hints] != sorted(set(h[0] for h in hints)):
            raise ValueError("hint ladder must be strictly ordered")
        if not isinstance(obj.get("illustration", ""), str):
            raise ValueError("illustration must be text, not an image")
        return cls(**{k: obj[k] for k in ("id", "skill", "problem", "answer", "evaluator",
                    "explanation", "family", "template", "generation_group", "source_group", "language", "subject")},
                   hints=tuple(hints), worked_steps=strings(obj["worked_steps"], "worked_steps"),
                   illustration=obj.get("illustration", ""), concepts=strings(obj.get("concepts", []), "concepts"),
                   difficulty=number(obj["difficulty"], "difficulty", 0), partition=partition, fingerprint=digest(obj),
                   strategy=parse_strategy(obj["strategy"]) if "strategy" in obj else None)


@dataclass(frozen=True)
class Lesson:
    manifest: dict
    exercises: tuple[Exercise, ...]
    sha256: str
    file_hashes: dict
    warnings: tuple[str, ...]

    def split(self, name: str) -> tuple[Exercise, ...]:
        if name not in PARTITIONS:
            raise ValueError("unsupported partition")
        return tuple(e for e in self.exercises if e.partition == name)

    @classmethod
    def load(cls, path: str | Path, *, require_ready: bool = True) -> Lesson:
        path = Path(path)
        obj = json.loads(path.read_text(encoding="utf-8"))
        validate_manifest(obj)
        records, hashes = [], {}
        for partition, relative in obj["data"].items():
            source = (path.parent / relative).resolve()
            if not source.is_relative_to(path.parent.resolve()):
                raise ValueError("lesson data path escapes manifest directory")
            hashes[partition] = file_sha256(source)
            for index, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
                try:
                    records.append(Exercise.parse(json.loads(line), partition))
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{source}:{index}: {error}") from error
        if any(e.skill != obj["skill"] or e.language != obj["language"] or e.subject != obj["subject"] for e in records):
            raise ValueError("exercise skill/language/subject differs from manifest")
        warnings = check_leakage(records)
        strategy = obj.get("strategy_learning")
        if strategy is not None:
            if any(e.strategy is None or e.strategy.id != strategy["id"] for e in records):
                raise ValueError("every exercise must use the declared strategy ID")
            for partition in ("train", "transfer", "examination"):
                covered = {e.strategy.target for e in records if e.partition == partition}
                if not set(strategy["required_targets"]).issubset(covered):
                    raise ValueError(f"{partition} missing solution or strategy coverage")
        elif any(e.strategy is not None for e in records):
            raise ValueError("undeclared strategy annotations in lesson")
        if require_ready and any(not any(e.partition == p for e in records) for p in PARTITIONS):
            raise ValueError("ready lesson requires nonempty train/diagnostic/validation/transfer/examination")
        allowed = obj["hint_policy"]["max_level"]
        if allowed and any(not e.hints or e.hints[0][0] > allowed for e in records if e.partition == "train"):
            raise ValueError("configured guidance requires an available hint for every training exercise")
        return cls(obj, tuple(records), digest({"manifest": obj, "files": hashes}), hashes, tuple(warnings))


def validate_manifest(obj: dict) -> None:
    keys(obj, {"schema", "id", "version", "title", "stage", "grade", "subject", "language", "skill",
               "objectives", "prerequisites", "concept", "modality", "input_format", "answer_format",
               "data", "training", "hint_policy", "replay", "evaluation", "graduation", "provenance",
               "engineering_only"}, {"strategy_learning"})
    if obj["schema"] != SCHEMA or type(obj["version"]) is not int or obj["version"] != 1:
        raise ValueError("unsupported lesson schema/version")
    for key in ("id", "title", "stage", "grade", "subject", "language", "skill", "input_format", "answer_format"):
        text(obj[key], key)
    if not isinstance(obj["concept"], str):
        raise ValueError("concept must be text")
    if obj["modality"] != "text":
        raise ValueError("unsupported modality: visual/audio encoders are not implemented")
    if type(obj["engineering_only"]) is not bool:
        raise ValueError("engineering_only must be boolean")
    strings(obj["objectives"], "objectives")
    prerequisites = strings(obj["prerequisites"], "prerequisites")
    if obj["skill"] in prerequisites:
        raise ValueError("self prerequisite")
    provenance(obj["provenance"])
    if "strategy_learning" in obj:
        validate_strategy_contract(obj["strategy_learning"])
        if obj["training"]["batch_size"] * obj["training"]["gradient_accumulation"] < 2:
            raise ValueError("strategy learning requires at least two train slots per update")
    keys(obj["data"], set(), set(PARTITIONS))
    for value in obj["data"].values():
        text(value, "data path")
    cfg = obj["training"]
    keys(cfg, {"steps", "batch_size", "gradient_accumulation", "learning_rate", "clip_norm",
               "optimizer_policy", "max_seconds"}, {"decision_token_weight"})
    if "decision_token_weight" in cfg:
        number(cfg["decision_token_weight"], "decision token weight", 1.000001, 32)
        if (not obj["engineering_only"] or obj["skill"] != "primitive-same_different" or
                obj["stage"] != "same_different"):
            raise ValueError("decision token weighting is restricted to engineering Same/Different lessons")
    for key in ("steps", "batch_size", "gradient_accumulation"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"positive integer {key} required")
    for key in ("learning_rate", "clip_norm", "max_seconds"):
        number(cfg[key], key, 1e-12)
    if cfg["optimizer_policy"] not in {"reset", "continue"}:
        raise ValueError("declare optimizer reset or continue")
    hints = obj["hint_policy"]
    keys(hints, {"max_level", "attempts_per_level", "max_attempts", "diagnostic_feedback"})
    for key, low, high in (("max_level", 0, 5), ("attempts_per_level", 1, 100), ("max_attempts", 1, 1000)):
        if type(hints[key]) is not int or not low <= hints[key] <= high:
            raise ValueError(f"invalid hint policy {key}")
    if type(hints["diagnostic_feedback"]) is not bool:
        raise ValueError("diagnostic_feedback must be boolean")
    keys(obj["replay"], {"fraction"})
    number(obj["replay"]["fraction"], "replay fraction", .15, .9)
    keys(obj["evaluation"], {"max_new_tokens"})
    if type(obj["evaluation"]["max_new_tokens"]) is not int or not 1 <= obj["evaluation"]["max_new_tokens"] <= 4096:
        raise ValueError("invalid generation budget")
    keys(obj["graduation"], {"transfer", "examination", "retention", "max_retention_drop", "per_family"})
    for key in ("transfer", "examination", "retention", "max_retention_drop"):
        number(obj["graduation"][key], key, 0, 1)
    if not isinstance(obj["graduation"]["per_family"], dict):
        raise ValueError("per_family must map family to accuracy")
    for key, value in obj["graduation"]["per_family"].items():
        text(key, "family"); number(value, "family threshold", 0, 1)


def problem_signature(problem: str) -> str:
    """Normalize prose variation without erasing mathematical/diagram operators."""
    return " ".join(problem.casefold().split()).rstrip(" .!?")


def check_leakage(records: list[Exercise]) -> list[str]:
    """Fail closed on exact and grouping overlaps; report weaker family similarities."""
    ids, seen, groups, families, warnings = set(), {}, {}, {}, []
    for e in records:
        if e.id in ids:
            raise ValueError(f"duplicate exercise ID {e.id}")
        ids.add(e.id)
        normalized = problem_signature(e.problem)
        for signature in (("problem", normalized), ("record", e.fingerprint)):
            previous = seen.setdefault(signature, e.partition)
            if previous != e.partition:
                raise ValueError(f"cross-partition duplicate {e.id}")
        for key in ("template", "generation_group", "source_group"):
            signature = (key, getattr(e, key))
            previous = groups.setdefault(signature, e.partition)
            if previous != e.partition:
                raise ValueError(f"likely leakage: shared {key} across {previous}/{e.partition}: {signature[1]}")
        families.setdefault(e.family, set()).add(e.partition)
    for family, partitions in sorted(families.items()):
        if len(partitions) > 1:
            warnings.append(f"shared task family {family}: {sorted(partitions)}; independently audit novel combinations")
    return warnings
