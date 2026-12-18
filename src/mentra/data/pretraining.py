"""Import English pretraining corpora as isolated native-Mentra pretraining lessons."""
from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .documents import validate_documents

V5_ARCHIVE_SHA256 = "bfc2323c6dc2767bd79086efe4d56a6216b5c60da0bcda52515f0e2dba6ac6e0"
V5_ROOT = "english_pretraining_corpus_v5"
V5_FILES = {
    "train": f"{V5_ROOT}/train.jsonl",
    "development": f"{V5_ROOT}/validation.jsonl",
    "sealed": f"{V5_ROOT}/test.jsonl",
}
V6_ARCHIVE_SHA256 = "32603d6c445d7d982e905bd344c35ca8e074c6bcd85f729038aa1a31642bb5ae"
V6_ROOT = "english_pretraining_corpus_v6"
V6_FILES = {
    "train": f"{V6_ROOT}/train.jsonl",
    "development": f"{V6_ROOT}/validation.jsonl",
    "sealed": f"{V6_ROOT}/test.jsonl",
}

_SOURCE_SPLITS = {"train": "train", "development": "validation", "sealed": "test"}


@dataclass(frozen=True)
class _Corpus:
    version: str
    prefix: str
    root: str
    archive_sha256: str
    files: dict[str, str]
    documents: int
    splits: dict[str, int]
    require_english: bool


_CORPORA = {
    "5.0": _Corpus(
        version="5.0",
        prefix="english-v5",
        root=V5_ROOT,
        archive_sha256=V5_ARCHIVE_SHA256,
        files=V5_FILES,
        documents=248,
        splits={"train": 202, "development": 26, "sealed": 20},
        require_english=True,
    ),
    "6.0": _Corpus(
        version="6.0",
        prefix="english-v6",
        root=V6_ROOT,
        archive_sha256=V6_ARCHIVE_SHA256,
        files=V6_FILES,
        documents=2750,
        splits={"train": 2704, "development": 26, "sealed": 20},
        # V6 appends KICD/KEC curriculum material that includes Kiswahili
        # documents tagged language="sw"; keep them with their real language.
        require_english=False,
    ),
}


def _read_jsonl(raw: bytes, *, split: str, corpus: _Corpus) -> list[dict]:
    records = []
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError(f"V{corpus.version} {split} split is not UTF-8") from error
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            source = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON in V{corpus.version} {split} line {line_number}") from error
        identity, text = source.get("id"), source.get("text")
        metadata = source.get("metadata")
        language = metadata.get("language") if isinstance(metadata, dict) else None
        if (not isinstance(identity, str) or not identity.strip() or
                not isinstance(text, str) or not text.strip() or
                not isinstance(metadata, dict) or
                not isinstance(language, str) or not language.strip() or
                metadata.get("split") != _SOURCE_SPLITS[split] or
                (corpus.require_english and language != "en")):
            raise ValueError(f"invalid V{corpus.version} source record at {split}:{line_number}")
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        receipt = (
            "User-authorized internal Mentra training, 2026-12-18; "
            "no third-party redistribution grant implied."
        )
        origin = str(metadata.get("origin", "unspecified"))
        records.append({
            "id": f"{corpus.prefix}:{identity}",
            "text": text,
            "license": "owner-authorized",
            "consent": receipt,
            "approved": True,
            "provenance": (
                f"English Pretraining Corpus V{corpus.version}; origin={origin}; "
                f"archive_sha256={corpus.archive_sha256}"
            ),
            "sha256": text_hash,
            "language": language,
            "stage": "paragraphs",
            "family": f"{corpus.prefix}-document:{identity}",
            "template_family": f"{corpus.prefix}-template:{identity}",
            "version": corpus.version,
            "storage_location": corpus.files[split],
            "split": split,
            "dataset_id": identity,
            "metadata": metadata,
        })
    return records


def _load_archive(path: Path, corpus: _Corpus, *, verify_sha256: bool) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    archive_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if verify_sha256 and archive_hash != corpus.archive_sha256:
        raise ValueError(f"V{corpus.version} archive SHA-256 mismatch: {archive_hash}")
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"corrupt ZIP member: {bad}")
        for name in archive.namelist():
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError("unsafe ZIP member path")
        names = set(archive.namelist())
        required = {f"{corpus.root}/manifest.json", *corpus.files.values()}
        if not required.issubset(names):
            raise ValueError(f"V{corpus.version} package is missing required main-corpus files")
        manifest = json.loads(archive.read(f"{corpus.root}/manifest.json"))
        if manifest.get("version") != corpus.version or manifest.get("language") != "en":
            raise ValueError(f"unsupported V{corpus.version} manifest")
        if manifest.get("main_language_corpus", {}).get("documents") != corpus.documents:
            raise ValueError(f"unexpected V{corpus.version} main-corpus document count")
        records = []
        for split, member in corpus.files.items():
            records.extend(_read_jsonl(archive.read(member), split=split, corpus=corpus))
    if len(records) != corpus.documents:
        raise ValueError(f"expected {corpus.documents} main-corpus documents, found {len(records)}")
    counts = {name: sum(row["split"] == name for row in records)
              for name in ("train", "development", "sealed")}
    if counts != corpus.splits:
        raise ValueError(f"unexpected V{corpus.version} split counts: {counts}")
    validate_documents(records)
    return records


def _manifest(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist()
                   if PurePosixPath(name).name == "manifest.json"
                   and len(PurePosixPath(name).parts) == 2]
        if len(members) != 1:
            raise ValueError("archive must contain exactly one top-level manifest.json")
        return json.loads(archive.read(members[0]))


def load_english_archive(path: str | Path, *, verify_sha256: bool = True) -> list[dict]:
    """Load any supported English pretraining archive, detecting its version from the manifest."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    version = _manifest(path).get("version")
    if version not in _CORPORA:
        raise ValueError(f"unsupported English pretraining corpus version: {version}")
    return _load_archive(path, _CORPORA[version], verify_sha256=verify_sha256)


def load_english_v5_archive(path: str | Path, *, verify_sha256: bool = True) -> list[dict]:
    """Load only the V5 main text stream; map test to sealed and exclude auxiliary reasoning."""
    return _load_archive(Path(path), _CORPORA["5.0"], verify_sha256=verify_sha256)


def load_english_v6_archive(path: str | Path, *, verify_sha256: bool = True) -> list[dict]:
    """Load only the V6 main text stream; map test to sealed and exclude auxiliary reasoning."""
    return _load_archive(Path(path), _CORPORA["6.0"], verify_sha256=verify_sha256)
