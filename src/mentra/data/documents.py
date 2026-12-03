"""Rights-checked document splits and independent causal windows for V2."""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import torch

from ..tokenization.bpe import ByteBPE, digest

STAGES = ("letters", "sentences", "stories", "paragraphs")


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


def answer_windows(records: list[dict], tokenizer: ByteBPE, length: int, *, split: str,
                   answer_prefix: str = 'Student: ') -> Windows:
    """Supervise only the final student reply and end-of-turn marker.

    A blank student cannot learn turn behavior from full-dialogue next-token
    loss: that objective also rewards predicting the teacher's own words. Each
    row keeps the complete dialogue as context but masks every label before the
    final answer. A row may declare its own ``answer_prefix``; an empty string
    means the answer follows the request with no cue at all. This is a loss-mask
    change only; the model and frozen tokenizer are untouched.
    """
    if length < 2 or not records or split not in {'train', 'development'}:
        raise ValueError('invalid answer-masked window request')
    validate_documents(records)
    if any(doc['split'] != split for doc in records):
        raise ValueError('mixed or incorrect source split')
    rows, labels, identities = [], [], []
    for doc in records:
        lines = doc['text'].splitlines()
        cue = doc.get('answer_prefix', answer_prefix)
        if not isinstance(cue, str):
            raise ValueError('answer prefix must be a string: ' + doc['id'])
        if not lines or not any(line.strip() for line in lines):
            raise ValueError('answer-masked source must end with a student turn: ' + doc['id'])
        last = lines[-1].strip()
        if cue:
            # final student turn begins at the last line starting with cue; answer may span lines
            start = None
            for index, line in enumerate(lines):
                if line.strip().startswith(cue) and ':' in line:
                    start = index
            if start is None:
                raise ValueError('answer-masked source must end with a student turn: ' + doc['id'])
            first = lines[start].strip()
            remainder = first.split(':', 1)[1].lstrip() if first.startswith(cue) else first.split(':', 1)[1].strip()
            answer = '\n'.join([remainder, *lines[start + 1:]]).strip()
            prefix = '\n'.join(lines[:start])
            prompt = (prefix + '\n' if prefix else '') + cue
        else:
            # Cue-free row: the entire final line is the supervised answer.
            answer = last
            prompt = '\n'.join(lines[:-1]) + '\n'
        if not answer:
            raise ValueError('answer-masked source has empty supervised answer: ' + doc['id'])
        prompt_ids = tokenizer.encode(prompt)
        answer_ids = tokenizer.encode(answer)
        full = [1, *prompt_ids, *answer_ids, 2]
        x, y = full[:-1], full[1:]
        # y[i] is the token following x[i]. The answer starts at y index
        # len(prompt_ids); masking the prompt positions leaves reply + EOS only.
        y = [0] * len(prompt_ids) + y[len(prompt_ids):]
        if len(x) != len(y) or len(x) < 2:
            raise ValueError('invalid answer alignment in ' + doc['id'])
        if len(x) > length:
            cut = len(x) - length
            x, y = x[cut:], y[cut:]
        if not any(label != 0 for label in y) or 2 not in y:
            raise ValueError('student answer or end-of-turn label lost in truncation: ' + doc['id'])
        pad = length - len(x)
        rows.append(x + [0] * pad)
        labels.append(y + [0] * pad)
        identities.append(doc['id'])
    return Windows(torch.tensor(rows, dtype=torch.long), torch.tensor(labels, dtype=torch.long),
                   tuple(identities), source_digest(records))


def sample_row_indices(data: Windows, count: int, rng: torch.Generator) -> torch.Tensor:
    """Sample source-row indices without losing document identity."""
    if count < 1 or count > len(data.inputs):
        raise ValueError('row sample count outside available source rows')
    return torch.randint(len(data.inputs), (count,), generator=rng)


def sample_rows(data: Windows, count: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample whole masked dialogue rows without disturbing label positions."""
    index = sample_row_indices(data, count, rng)
    return data.inputs[index], data.targets[index]


def _trim_supervised(y: torch.Tensor, excess: int) -> torch.Tensor:
    """Remove `excess` supervised tokens (prefer trailing ANSWER; preserve EOS, PAD and prompt masks); inputs untouched."""
    if excess <= 0:
        return y
    out = y.clone()
    idx = torch.nonzero(out != 0, as_tuple=False).flatten().tolist()
    answer_idx = idx[:-1] if len(idx) > 1 else []  # last supervised is EOS; keep it
    for pos in answer_idx[-excess:]:
        out[pos] = 0
    if excess > len(answer_idx):  # still over: only removable supervised is EOS itself
        for pos in idx[::-1][: excess - len(answer_idx)]:
            out[pos] = 0
    return out


def sample_tokens(data: Windows, budget: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Present exactly budget non-PAD labels; no context crosses document rows."""
    if budget < 1:
        raise ValueError("positive token budget required")
    rows, labels = [], []
    while budget:
        index = int(torch.randint(len(data.inputs), (1,), generator=rng).item())
        x, y = data.inputs[index].clone(), data.targets[index].clone()
        supervised = int((y != 0).sum())
        count = min(supervised, budget)
        if supervised > count:
            y = _trim_supervised(y, supervised - count)  # reduce supervision to `count`; preserve masks + EOS + inputs
        rows.append(x)
        labels.append(y)
        budget -= count
    x, y = torch.stack(rows), torch.stack(labels)
    # Avoid projecting a full padded context when BPE compresses short documents; never slice off supervised labels.
    width = int(max(int((x != 0).sum(1).max()), int((y != 0).sum(1).max()),
                   int(torch.nonzero((y != 0).any(0), as_tuple=False).flatten().max().item()) + 1
                   if bool((y != 0).any()) else 0, 1))
    return x[:, :width], y[:, :width]
