"""Rights-checked document splits and independent causal windows for V2."""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass

# Compatibility labels come from the packaged default, not a hard-coded registry.
from importlib.resources import files
from pathlib import Path

import torch

from ..tokenization.bpe import ByteBPE, digest

STAGES = tuple(s['name'] for s in json.loads(files('mentra.curriculum').joinpath('curriculum.json').read_text())['stages'])


def assigned_split(family: str) -> str:
    bucket = int(hashlib.sha256(("mentra-v2-split-42:" + family).encode()).hexdigest(), 16) % 10
    return "development" if bucket < 2 else "train"


def validate_documents(records: list[dict]) -> list[dict]:
    if not records:
        raise ValueError("empty document corpus")
    ids, hashes, groups = set(), set(), {}
    for doc in records:
        required = ("id", "text", "license", "provenance", "sha256", "language", "stage",
                    "family", "template_family", "version", "storage_location", "split")
        if any(not isinstance(doc.get(k), str) or not doc[k].strip() for k in required):
            raise ValueError("missing document provenance fields")
        if doc.get("approved") is not True or doc["license"] not in {"CC0-1.0", "CC-BY-4.0", "MIT", "owner-authorized"}:
            raise ValueError("document rights not approved")
        if doc["license"] == "owner-authorized" and not doc.get("consent"):
            raise ValueError("missing authorization receipt")
        if doc["stage"] not in STAGES or doc["split"] not in {"train", "development", "sealed"}:
            raise ValueError("invalid stage/split")
        if hashlib.sha256(doc["text"].encode()).hexdigest() != doc["sha256"]:
            raise ValueError("document content hash mismatch")
        normalized = " ".join(unicodedata.normalize("NFKC", doc["text"]).casefold().split())
        normalized_hash = hashlib.sha256(normalized.encode()).hexdigest()
        if doc["id"] in ids or normalized_hash in hashes:
            raise ValueError("duplicate document ID or normalized text")
        ids.add(doc["id"])
        hashes.add(normalized_hash)
        for family in ("family", "template_family"):
            key = (family, doc[family])
            if key in groups and groups[key] != doc["split"]:
                raise ValueError("story/template family leakage across splits")
            groups[key] = doc["split"]
    return records


def load_documents(path: str | Path) -> list[dict]:
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return validate_documents(records)


def select(records: list[dict], split: str, stages: tuple[str, ...] = STAGES) -> list[dict]:
    if split not in {"train", "development"}:
        raise ValueError("sealed evaluation is unavailable to development tooling")
    validate_documents(records)
    return [d for d in records if d["split"] == split and d["stage"] in stages]


def source_digest(records: list[dict]) -> str:
    return digest(sorted(records, key=lambda d: d["id"]))


@dataclass
class Windows:
    inputs: torch.Tensor
    targets: torch.Tensor
    document_ids: tuple[str, ...]
    source_sha256: str


def windows(records: list[dict], tokenizer: ByteBPE, length: int, *, split: str) -> Windows:
    if length < 2 or not records or split not in {"train", "development"}:
        raise ValueError("invalid window request")
    validate_documents(records)
    if any(doc["split"] != split for doc in records):
        raise ValueError("mixed or incorrect source split")
    rows, labels, identities = [], [], []
    for doc in records:
        ids = tokenizer.encode(doc["text"], boundaries=True)
        # Each row belongs to one document: never pack across EOS/DOCSEP.
        for start in range(0, len(ids) - 1, length):
            segment = ids[start:start + length + 1]
            x, y = segment[:-1], segment[1:]
            rows.append(x + [0] * (length - len(x)))
            labels.append(y + [0] * (length - len(y)))
            identities.append(doc["id"])
    return Windows(torch.tensor(rows, dtype=torch.long), torch.tensor(labels, dtype=torch.long),
                   tuple(identities), source_digest(records))


def sample_tokens(data: Windows, budget: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Present exactly budget non-PAD labels; no context crosses document rows."""
    if budget < 1:
        raise ValueError("positive token budget required")
    rows, labels = [], []
    while budget:
        index = int(torch.randint(len(data.inputs), (1,), generator=rng).item())
        x, y = data.inputs[index].clone(), data.targets[index].clone()
        count = min(int((y != 0).sum()), budget)
        y[count:] = 0
        rows.append(x)
        labels.append(y)
        budget -= count
    x, y = torch.stack(rows), torch.stack(labels)
    # Avoid projecting a full padded context when BPE compresses short documents.
    width = int((x != 0).sum(1).max())
    return x[:, :width], y[:, :width]
