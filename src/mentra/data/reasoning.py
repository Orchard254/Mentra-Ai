"""Canonical Dataset 01 loader and complete six-phase trajectory serialization."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


# Semantic phase names are specified in the canonical architecture document.
# Dataset 01 preserves its established serialized keys and headings as aliases.
PHASES = (
    ("intent_recognition", "Intent Recognition"),
    ("conceptual_analysis", "Conceptual Analysis"),
    ("step_by_step_reasoning", "Step-by-Step Reasoning"),
    ("comparative_analysis", "Comparative Analysis"),
    ("validation", "Validation"),
    ("final_answer", "Final Answer"),
)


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
    if {"internal_reasoning", "final_output", "validation_review", "user_prompt"} & row.keys():
        raise ValueError("mixed reasoning schemas")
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
    headings = row.get("phase_headings")
    expected_headings = {key: label.upper() for key, label in PHASES}
    if headings is not None and headings != expected_headings:
        raise ValueError(f"record phase headings differ from the canonical specification: {row['record_id']}")
    sequence = row.get("phase_sequence")
    if sequence is not None:
        if not isinstance(sequence, list) or len(sequence) < len(PHASES):
            raise ValueError(f"invalid phase sequence: {row['record_id']}")
        from .reasoning_schema import validate_passes

        keys = [key for key, _ in PHASES]
        grouped = {key: [] for key in keys}
        passes = []
        for entry in sequence:
            if (not isinstance(entry, dict) or set(entry) != {"key", "body"}
                    or entry["key"] not in keys or not isinstance(entry["body"], str)):
                raise ValueError("invalid phase-sequence entry")
            grouped[entry["key"]].append(entry["body"])
            passes.append((keys.index(entry["key"]), entry["body"]))
        validate_passes(passes, strict=True,
                        template_version=row.get("generation_metadata", {}).get("template_version"))
        if phases != {key: "\n\n".join(parts) for key, parts in grouped.items()}:
            raise ValueError("phase map and sequence disagree")
    elif "generation_metadata" in row:
        raise ValueError("generated record requires its chronological phase sequence")


def validate_phase_order(phase_order: object) -> None:
    """Require the complete canonical phase IDs, keys, labels, and order."""
    expected = [
        {"id": index + 1, "key": key, "label": label}
        for index, (key, label) in enumerate(PHASES)
    ]
    if not isinstance(phase_order, list) or len(phase_order) != len(expected):
        raise ValueError("Dataset 01 phase order must contain exactly six canonical phases")
    for observed, required in zip(phase_order, expected):
        if not isinstance(observed, dict) or any(
            type(observed.get(field)) is not type(value) or observed.get(field) != value
            for field, value in required.items()
        ):
            raise ValueError("Dataset 01 phase IDs, keys, labels, and order must match the canonical specification")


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
    validate_phase_order(manifest.get("phase_order"))

    from .reasoning_schema import normalize_generated_record

    train = []
    development = []
    for path in sorted((root / "train").glob("*.jsonl")):
        train.extend(normalize_generated_record(row, split="train") for row in _read_jsonl(path))
    for path in sorted((root / "development").glob("*.jsonl")):
        development.extend(normalize_generated_record(row, split="development") for row in _read_jsonl(path))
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
    quality_ids = [row.get("record_id", row.get("id")) for row in quality]
    if len(set(quality_ids)) != len(quality_ids) or not set(quality_ids) <= set(train_ids):
        raise ValueError("factual-review queue must be a unique TRAIN-only subset")
    declared_quality = manifest.get("quality_review", {}).get("record_count")
    if declared_quality is not None and declared_quality != len(quality):
        raise ValueError("factual-review queue count differs from the manifest")

    quarantine = []
    for path in sorted((root / "quarantine").glob("*.jsonl")):
        quarantine.extend(_read_jsonl(path))
    quarantine_ids = [row.get("record_id", row.get("id")) for row in quarantine]
    if any(not isinstance(i, str) or not i.strip() for i in quarantine_ids):
        raise ValueError("missing quarantine ID")
    if len(set(quarantine_ids)) != len(quarantine_ids) or set(quarantine_ids) & set(train_ids + development_ids):
        raise ValueError("quarantine IDs must be unique and separate from complete curriculum records")
    if any(row.get("phases", {}).get(PHASES[-1][0]) or row.get("final_output") for row in quarantine):
        raise ValueError("quarantine contains a record with a completed final-output phase")

    return ReasoningCorpus(tuple(train), tuple(development), manifest, _sha256(manifest_bytes))


def serialize_trajectory(record: dict) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Return manifest-exact serialization and UTF-8 byte spans for each phase pass."""
    _validate_record(record)
    question = record["question"]
    text = f"Question:\n{question}\n\n"
    spans = []
    cursor = len(text.encode("utf-8"))
    sequence = record.get("phase_sequence")
    entries = sequence if sequence is not None else [
        {"key": key, "body": record["phases"][key]} for key, _ in PHASES
    ]
    labels = dict(PHASES)
    for position, entry in enumerate(entries):
        section = f"{labels[entry['key']]}:\n{entry['body']}" + (
            "\n" if position == len(entries) - 1 else "\n\n"
        )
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
        "language": {
            "english": "en", "kiswahili": "sw", "swahili": "sw",
        }.get(
            str((record.get("generation_metadata") or {}).get("language_out", "English")).strip().casefold(),
            str((record.get("generation_metadata") or {}).get("language_out", "en")).strip().casefold(),
        ),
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
            {"phase_id": [key for key, _ in PHASES].index(entry["key"]),
             "start_byte": start, "end_byte": end}
            for entry, (start, end) in zip(
                record.get("phase_sequence") or [
                    {"key": key, "body": record["phases"][key]} for key, _ in PHASES
                ],
                spans,
            )
        ],
        **({"generation_metadata": record["generation_metadata"]} if "generation_metadata" in record else {}),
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
    from .reasoning_schema import normalize_generated_record

    heldout = []
    for path in sorted((root / "heldout_test").glob("*.jsonl")):
        heldout.extend(normalize_generated_record(row, split="heldout_test") for row in _read_jsonl(path))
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
    if heldout_sources & (train_sources | development_sources) or not heldout_sources:
        raise ValueError("source-document leakage or empty HELD-OUT source inventory")
    return tuple(heldout)
