"""Canonical Dataset 01 loader and complete six-phase trajectory serialization."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..tokenization.bpe import ByteBPE

PHASES = (
    ("intent_recognition", "Intent Recognition"),
    ("conceptual_analysis", "Conceptual Analysis"),
    ("step_by_step_reasoning", "Step-by-Step Reasoning"),
    ("comparative_analysis", "Comparative Analysis"),
    ("validation", "Validation"),
    ("final_answer", "Final Answer"),
)


@dataclass(frozen=True)
class ReasoningExample:
    record_id: str
    source_document: str
    input_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    phase_ids: tuple[int, ...]
    token_count: int


@dataclass(frozen=True)
class ReasoningCorpus:
    train: tuple[dict, ...]
    development: tuple[dict, ...]
    manifest: dict
    manifest_sha256: str


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_question(value: str) -> str:
    return " ".join(value.split()).casefold()


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from error
    return rows


def _validate_record(row: dict, *, require_complete: bool = True) -> None:
    if not isinstance(row, dict) or not all(
        isinstance(row.get(key), str) and row[key].strip()
        for key in ("record_id", "question", "source_document")
    ):
        raise ValueError("reasoning record is missing its identity, question or source document")
    phases = row.get("phases")
    if not isinstance(phases, dict):
        raise ValueError(f"missing phase map: {row['record_id']}")
    expected = {key for key, _ in PHASES}
    if require_complete and set(phases) != expected:
        raise ValueError(f"phase schema mismatch: {row['record_id']}")
    for key, _ in PHASES:
        value = phases.get(key)
        if require_complete and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"empty or missing {key}: {row['record_id']}")


def load_reasoning_corpus(root: str | Path) -> ReasoningCorpus:
    """Verify every packaged file but parse only TRAIN and DEVELOPMENT.

    HELD-OUT TEST shard bytes are integrity-checked without exposing their records
    to the training process. QUALITY is checked as a TRAIN-only review subset.
    """
    root = Path(root)
    manifest_path = root / "manifest.json"
    hashes_path = root / "sha256_manifest.json"
    if not manifest_path.is_file() or not hashes_path.is_file():
        raise FileNotFoundError("canonical reasoning manifest files are missing")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    hashes = json.loads(hashes_path.read_text(encoding="utf-8")).get("files")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("invalid reasoning SHA-256 manifest")
    actual_shards = {
        path.relative_to(root).as_posix()
        for folder in ("train", "development", "heldout_test", "quality", "quarantine")
        for path in (root / folder).glob("*.jsonl")
    }
    hashed_shards = {relative for relative in hashes if relative.endswith(".jsonl")}
    if actual_shards != hashed_shards:
        raise ValueError("dataset contains missing or unmanifested JSONL shards")
    manifest_shards = {
        item.get("path"): item.get("sha256")
        for item in manifest.get("files", [])
        if isinstance(item, dict) and isinstance(item.get("path"), str)
    }
    if set(manifest_shards) != actual_shards or any(
        manifest_shards[path] != hashes[path] for path in actual_shards
    ):
        raise ValueError("manifest and SHA-256 shard inventories disagree")
    for relative, expected in hashes.items():
        if relative == "README.md":
            continue  # Repository documentation may add operational guidance.
        path = root / relative
        if not path.is_file() or _sha256(path.read_bytes()) != expected:
            raise ValueError(f"dataset shard integrity failure: {relative}")
    if manifest.get("dataset_id") != "V2/Reasoning/Six-Phase-Reasoning":
        raise ValueError("unexpected Dataset 01 identity")
    tokenizer = manifest.get("tokenizer", {})
    if tokenizer.get("sha256") != "f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad":
        raise ValueError("Dataset 01 frozen tokenizer identity changed")
    context = manifest.get("model_context", {})
    stats = context.get("measured_statistics", {})
    maximum_tokens = stats.get("maximum_tokens")
    if (context.get("recommended_window") != 8192 or type(maximum_tokens) is not int
            or not 1 <= maximum_tokens <= 8192 or stats.get("over_8192") != 0):
        raise ValueError("Dataset 01 must provide a current full-corpus audit within the 8,192-token context")
    if [item.get("key") for item in manifest.get("phase_order", [])] != [key for key, _ in PHASES]:
        raise ValueError("Dataset 01 phase order differs from the training contract")

    train = []
    development = []
    for path in sorted((root / "train").glob("*.jsonl")):
        train.extend(_read_jsonl(path))
    for path in sorted((root / "development").glob("*.jsonl")):
        development.extend(_read_jsonl(path))
    for row in train + development:
        _validate_record(row)
    train_ids = [row["record_id"] for row in train]
    development_ids = [row["record_id"] for row in development]
    if len(set(train_ids)) != len(train_ids) or len(set(development_ids)) != len(development_ids):
        raise ValueError("duplicate record IDs inside a data split")
    if set(train_ids) & set(development_ids):
        raise ValueError("record ID leakage between TRAIN and DEVELOPMENT")
    train_questions = [_normalize_question(row["question"]) for row in train]
    development_questions = [_normalize_question(row["question"]) for row in development]
    if (len(set(train_questions)) != len(train_questions)
            or len(set(development_questions)) != len(development_questions)
            or set(train_questions) & set(development_questions)):
        raise ValueError("duplicate or cross-split question leakage in TRAIN/DEVELOPMENT")
    train_sources = {row["source_document"] for row in train}
    development_sources = {row["source_document"] for row in development}
    if train_sources & development_sources:
        raise ValueError("source-document leakage between TRAIN and DEVELOPMENT")

    counts = manifest.get("splits", {}).get("record_counts", {})
    if (len(train) != counts.get("train") or len(development) != counts.get("development")
            or not isinstance(counts.get("heldout_test"), int) or counts["heldout_test"] < 1):
        raise ValueError("TRAIN/DEVELOPMENT/HELD-OUT record counts differ from the manifest")
    if not train_sources or not development_sources:
        raise ValueError("TRAIN and DEVELOPMENT must each contain at least one source document")

    quality = []
    for path in sorted((root / "quality").glob("*.jsonl")):
        quality.extend(_read_jsonl(path))
    quality_ids = [row.get("record_id") for row in quality]
    if len(set(quality_ids)) != len(quality_ids) or not set(quality_ids) <= set(train_ids):
        raise ValueError("factual-review queue must be a unique TRAIN-only subset")
    declared_quality = manifest.get("quality_review", {}).get("record_count")
    if declared_quality is not None and declared_quality != len(quality):
        raise ValueError("factual-review queue count differs from the manifest")

    quarantine = []
    for path in sorted((root / "quarantine").glob("*.jsonl")):
        quarantine.extend(_read_jsonl(path))
    quarantine_ids = [row.get("record_id") for row in quarantine]
    if len(set(quarantine_ids)) != len(quarantine_ids) or set(quarantine_ids) & set(train_ids + development_ids):
        raise ValueError("quarantine IDs must be unique and separate from complete curriculum records")
    if any(row.get("phases", {}).get("final_answer") for row in quarantine):
        raise ValueError("quarantine contains a record with a completed final-answer phase")

    return ReasoningCorpus(tuple(train), tuple(development), manifest, _sha256(manifest_bytes))


def serialize_trajectory(record: dict) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Return manifest-exact serialization and UTF-8 byte spans for each phase."""
    _validate_record(record)
    question = record["question"]
    text = f"Question:\n{question}\n\n"
    spans = []
    cursor = len(text.encode("utf-8"))
    for index, (key, label) in enumerate(PHASES):
        body = record["phases"][key]
        section = f"{label}:\n{body}" + ("\n" if index == len(PHASES) - 1 else "\n\n")
        start = cursor
        cursor += len(section.encode("utf-8"))
        spans.append((start, cursor))
        text += section
    return text, tuple(spans)


def to_native_document(record: dict, *, split: str, storage_location: str) -> dict:
    """Adapt a six-phase record to the single native V2 document/provenance schema.

    Phase spans are UTF-8 byte offsets into the exact serialized text. The native
    trainer consumes those spans; it does not use a second reasoning checkpoint
    format or tokenizer.
    """
    if split not in {"train", "development", "sealed"}:
        raise ValueError("reasoning document split must be train, development or sealed")
    if not isinstance(storage_location, str) or not storage_location.strip():
        raise ValueError("native reasoning documents require a storage location")
    text, spans = serialize_trajectory(record)
    domain = str(record.get("domain", "general_reasoning")).strip() or "general_reasoning"
    source = record["source_document"]
    digest = _sha256(text.encode("utf-8"))
    return {
        "id": record["record_id"],
        "text": text,
        "license": "owner-authorized",
        "consent": "Owner-authorized source material for internal Mentra curriculum use; see Dataset 01 rights manifest.",
        "provenance": f"Dataset01:{source}",
        "sha256": digest,
        "language": "en",
        "stage": "reasoning",
        "family": f"{split}:{source}",
        "template_family": f"{split}:reasoning:{domain}",
        "version": "1.0.0",
        "storage_location": storage_location,
        "split": split,
        "approved": True,
        "source_document": source,
        "domain": domain,
        "phase_spans": [
            {"phase_id": index, "start_byte": start, "end_byte": end}
            for index, (start, end) in enumerate(spans)
        ],
    }


def to_native_documents(records: tuple[dict, ...] | list[dict], *, split: str,
                        storage_location: str) -> list[dict]:
    """Adapt a split without merging source families or altering record text."""
    from .documents import validate_documents

    documents = [
        to_native_document(row, split=split, storage_location=storage_location)
        for row in records
    ]
    return validate_documents(documents)


def encode_trajectory(record: dict, tokenizer: ByteBPE, *, context_size: int = 8192) -> ReasoningExample:
    """Create a full-context teacher-forced sample with phase-specific target labels."""
    text, phase_spans = serialize_trajectory(record)
    token_ids, offsets = tokenizer.encode_with_offsets(text, boundaries=True)
    input_ids = token_ids[:-1]
    target_ids = token_ids[1:]
    if len(input_ids) > context_size:
        raise ValueError(
            f"complete trajectory exceeds {context_size} tokens: "
            f"{record['record_id']} has {len(input_ids)}"
        )
    phase_ids = [-1] * len(target_ids)
    for target_index in range(1, len(token_ids)):
        start, end = offsets[target_index]
        if target_index == len(token_ids) - 1:
            phase_ids[target_index - 1] = 5  # EOS belongs to Final Answer.
            continue
        if end <= start:
            continue
        for phase_index, (phase_start, phase_end) in enumerate(phase_spans):
            if phase_start < end <= phase_end:
                phase_ids[target_index - 1] = phase_index
                break
    for phase_index, (_, label) in enumerate(PHASES):
        if phase_index not in phase_ids:
            raise ValueError(f"no supervised tokens assigned to {label}: {record['record_id']}")
    if any(value < -1 or value > 5 for value in phase_ids):
        raise ValueError(f"invalid phase mask: {record['record_id']}")
    return ReasoningExample(
        record_id=record["record_id"],
        source_document=record["source_document"],
        input_ids=tuple(input_ids),
        target_ids=tuple(target_ids),
        phase_ids=tuple(phase_ids),
        token_count=len(input_ids),
    )


def load_reasoning_heldout_records(
    root: str | Path, *, corpus: ReasoningCorpus | None = None
) -> tuple[dict, ...]:
    """Open the sealed test split for final evaluation, never for training/selection.

    The ordinary corpus loader deliberately does not parse HELD-OUT records. This
    separate entry point makes test-set access explicit and verifies split isolation.
    Call only after the candidate and evaluation protocol have been frozen.
    """
    root = Path(root)
    corpus = corpus or load_reasoning_corpus(root)
    heldout = []
    for path in sorted((root / "heldout_test").glob("*.jsonl")):
        heldout.extend(_read_jsonl(path))
    for row in heldout:
        _validate_record(row)
    ids = [row["record_id"] for row in heldout]
    expected_count = corpus.manifest.get("splits", {}).get("record_counts", {}).get("heldout_test")
    if type(expected_count) is not int or expected_count < 1 or len(heldout) != expected_count or len(set(ids)) != len(ids):
        raise ValueError("held-out test count or record-ID uniqueness differs from the manifest")
    train_ids = {row["record_id"] for row in corpus.train}
    development_ids = {row["record_id"] for row in corpus.development}
    heldout_ids = set(ids)
    if heldout_ids & (train_ids | development_ids):
        raise ValueError("record-ID leakage into HELD-OUT TEST")
    heldout_questions = [_normalize_question(row["question"]) for row in heldout]
    train_questions = {_normalize_question(row["question"]) for row in corpus.train}
    development_questions = {_normalize_question(row["question"]) for row in corpus.development}
    if (len(set(heldout_questions)) != len(heldout_questions)
            or set(heldout_questions) & (train_questions | development_questions)):
        raise ValueError("duplicate or cross-split question leakage into HELD-OUT TEST")
    train_sources = {row["source_document"] for row in corpus.train}
    development_sources = {row["source_document"] for row in corpus.development}
    heldout_sources = {row["source_document"] for row in heldout}
    if heldout_sources & (train_sources | development_sources) or len(heldout_sources) != 5:
        raise ValueError("source-document leakage or unexpected HELD-OUT source count")
    return tuple(heldout)
