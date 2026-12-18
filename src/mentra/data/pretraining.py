"""Import the V5 English corpus as an isolated native-Mentra pretraining lesson."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

from .documents import validate_documents

V5_ARCHIVE_SHA256 = "bfc2323c6dc2767bd79086efe4d56a6216b5c60da0bcda52515f0e2dba6ac6e0"
V5_ROOT = "english_pretraining_corpus_v5"
V5_FILES = {
    "train": f"{V5_ROOT}/train.jsonl",
    "development": f"{V5_ROOT}/validation.jsonl",
    "sealed": f"{V5_ROOT}/test.jsonl",
}


def _read_jsonl(raw: bytes, *, split: str) -> list[dict]:
    records = []
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError(f"V5 {split} split is not UTF-8") from error
    expected_source_split = {"train": "train", "development": "validation", "sealed": "test"}[split]
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            source = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON in V5 {split} line {line_number}") from error
        identity, text = source.get("id"), source.get("text")
        metadata = source.get("metadata")
        if (not isinstance(identity, str) or not identity.strip() or
                not isinstance(text, str) or not text.strip() or
                not isinstance(metadata, dict) or metadata.get("language") != "en" or
                metadata.get("split") != expected_source_split):
            raise ValueError(f"invalid V5 source record at {split}:{line_number}")
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        receipt = (
            "User-authorized internal Mentra training, 2026-12-18; "
            "no third-party redistribution grant implied."
        )
        origin = str(metadata.get("origin", "unspecified"))
        records.append({
            "id": f"english-v5:{identity}",
            "text": text,
            "license": "owner-authorized",
            "consent": receipt,
            "approved": True,
            "provenance": (
                f"English Pretraining Corpus V5.0; origin={origin}; "
                f"archive_sha256={V5_ARCHIVE_SHA256}"
            ),
            "sha256": text_hash,
            "language": "en",
            "stage": "paragraphs",
            "family": f"english-v5-document:{identity}",
            "template_family": f"english-v5-template:{identity}",
            "version": "5.0",
            "storage_location": V5_FILES[split],
            "split": split,
            "dataset_id": identity,
            "metadata": metadata,
        })
    return records


def load_english_v5_archive(path: str | Path, *, verify_sha256: bool = True) -> list[dict]:
    """Load only the main text stream; map test to sealed and exclude auxiliary reasoning."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    archive_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if verify_sha256 and archive_hash != V5_ARCHIVE_SHA256:
        raise ValueError(f"V5 archive SHA-256 mismatch: {archive_hash}")
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"corrupt ZIP member: {bad}")
        names = set(archive.namelist())
        for name in names:
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError("unsafe ZIP member path")
        required = {f"{V5_ROOT}/manifest.json", *V5_FILES.values()}
        if not required.issubset(names):
            raise ValueError("V5 package is missing required main-corpus files")
        manifest = json.loads(archive.read(f"{V5_ROOT}/manifest.json"))
        if manifest.get("version") != "5.0" or manifest.get("language") != "en":
            raise ValueError("unsupported V5 manifest")
        if manifest.get("main_language_corpus", {}).get("documents") != 248:
            raise ValueError("unexpected V5 main-corpus document count")
        records = []
        for split, member in V5_FILES.items():
            records.extend(_read_jsonl(archive.read(member), split=split))
    if len(records) != 248:
        raise ValueError(f"expected 248 main-corpus documents, found {len(records)}")
    counts = {name: sum(row["split"] == name for row in records)
              for name in ("train", "development", "sealed")}
    if counts != {"train": 202, "development": 26, "sealed": 20}:
        raise ValueError(f"unexpected V5 split counts: {counts}")
    validate_documents(records)
    return records
