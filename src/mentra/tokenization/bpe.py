"""Offline, frozen byte BPE for the native V2 lineage (V1 stays untouched)."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

SPECIALS = {"PAD": 0, "BOS": 1, "EOS": 2, "DOCSEP": 3}
BYTE_OFFSET = 4


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()


def digest(obj: object) -> str:
    return hashlib.sha256(canonical_json(obj)).hexdigest()


def merge_pair(ids: list[int], pair: tuple[int, int], replacement: int) -> list[int]:
    result = []
    index = 0
    while index < len(ids):
        if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
            result.append(replacement)
            index += 2
        else:
            result.append(ids[index])
            index += 1
    return result


@dataclass(frozen=True)
class ByteBPE:
    """Immutable ranked merges, with complete byte fallback and no UNK."""

    merges: tuple[tuple[int, int], ...]
    sources: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if len(set(self.sources)) != len(self.sources) or not self.sources:
            raise ValueError("tokenizer requires unique training source receipts")
        seen = set()
        for index, pair in enumerate(self.merges, start=260):
            if len(pair) != 2 or pair in seen or any(type(t) is not int or not 4 <= t < index for t in pair):
                raise ValueError("invalid BPE merge graph")
            seen.add(pair)
        if self.vocab_size > 4096:
            raise ValueError("vocabulary exceeds V2 interface")

    @property
    def vocab_size(self) -> int:
        return 260 + len(self.merges)

    @property
    def vocabulary(self) -> tuple[bytes, ...]:
        values = [b""] * 4 + [bytes([b]) for b in range(256)]
        for left, right in self.merges:
            values.append(values[left] + values[right])
        return tuple(values)

    def statistics(self) -> dict:
        lengths = [len(value) for value in self.vocabulary[4:]]
        return {"vocab_size": self.vocab_size, "max_token_bytes": max(lengths),
                "tokens_over_64_bytes": sum(n > 64 for n in lengths),
                "scope": "tokenizer compression only; long stored chunks are not learned language"}

    def payload(self) -> dict:
        return {"schema": "mentra-byte-bpe-v2", "specials": SPECIALS,
                "vocab_hex": [value.hex() for value in self.vocabulary],
                "merges": [list(pair) for pair in self.merges],
                "training_sources": [list(source) for source in self.sources]}

    @property
    def sha256(self) -> str:
        return digest(self.payload())

    def encode(self, text: str, *, boundaries: bool = False) -> list[int]:
        """Encode using the exact ranked merge order with linked-list updates."""
        ids, _ = self.encode_with_offsets(text, boundaries=boundaries)
        return ids

    def encode_with_offsets(self, text: str, *, boundaries: bool = False) -> tuple[list[int], list[tuple[int, int]]]:
        """Encode with UTF-8 byte offsets using the exact frozen merge order.

        Offsets let reasoning supervision assign every next-token target to the
        phase whose serialized byte span contains that token, without retokenizing
        prefixes or approximating phase boundaries.
        """
        raw = text.encode("utf-8")
        ids = [value + BYTE_OFFSET for value in raw]
        offsets = [(index, index + 1) for index in range(len(raw))]
        size = len(ids)
        if size > 1:
            previous = [index - 1 for index in range(size)]
            following = [index + 1 if index + 1 < size else -1 for index in range(size)]
            active = [True] * size
            pair_positions: dict[tuple[int, int], set[int]] = {}
            for index in range(size - 1):
                pair_positions.setdefault((ids[index], ids[index + 1]), set()).add(index)

            for replacement, pair in enumerate(self.merges, start=260):
                positions = sorted(pair_positions.get(pair, ()))
                for index in positions:
                    right = following[index]
                    if right == -1 or not active[index] or not active[right]:
                        continue
                    if (ids[index], ids[right]) != pair:
                        continue
                    left_neighbor = previous[index]
                    right_neighbor = following[right]
                    if left_neighbor != -1:
                        pair_positions[(ids[left_neighbor], ids[index])].discard(left_neighbor)
                    pair_positions[pair].discard(index)
                    if right_neighbor != -1:
                        pair_positions[(ids[right], ids[right_neighbor])].discard(right)

                    ids[index] = replacement
                    offsets[index] = (offsets[index][0], offsets[right][1])
                    active[right] = False
                    following[index] = right_neighbor
                    if right_neighbor != -1:
                        previous[right_neighbor] = index
                    if left_neighbor != -1:
                        pair_positions.setdefault((ids[left_neighbor], ids[index]), set()).add(left_neighbor)
                    if right_neighbor != -1:
                        pair_positions.setdefault((ids[index], ids[right_neighbor]), set()).add(index)

            merged_ids = []
            merged_offsets = []
            index = 0
            while index != -1:
                if active[index]:
                    merged_ids.append(ids[index])
                    merged_offsets.append(offsets[index])
                index = following[index]
            ids, offsets = merged_ids, merged_offsets
        if boundaries:
            return ([SPECIALS["BOS"], *ids, SPECIALS["EOS"]],
                    [(0, 0), *offsets, (len(raw), len(raw))])
        return ids, offsets

    def decode(self, ids: Iterable[int], *, errors: str = "strict") -> str:
        vocab = self.vocabulary
        values = list(ids)
        if any(type(i) is not int or not 0 <= i < len(vocab) for i in values):
            raise ValueError("token outside frozen vocabulary")
        return b"".join(vocab[i] for i in values if i >= BYTE_OFFSET).decode("utf-8", errors=errors)

    def save(self, path: str | Path) -> None:
        """An existing frozen tokenizer can only be reused byte-for-byte."""
        path = Path(path)
        raw = canonical_json({**self.payload(), "sha256": self.sha256}) + b"\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as handle:
                handle.write(raw)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise ValueError("refusing to overwrite frozen tokenizer") from None

    @classmethod
    def load(cls, path: str | Path) -> ByteBPE:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        if obj.get("schema") != "mentra-byte-bpe-v2" or obj.get("specials") != SPECIALS:
            raise ValueError("unsupported tokenizer schema/specials")
        instance = cls(tuple(tuple(x) for x in obj["merges"]), tuple(tuple(x) for x in obj["training_sources"]))
        if obj != {**instance.payload(), "sha256": instance.sha256}:
            raise ValueError("tokenizer digest or vocabulary mismatch")
        return instance

    @classmethod
    def fit(cls, documents: Iterable[dict], *, vocab_size: int = 4096) -> ByteBPE:
        """Only explicit approved train records; never reads evaluation files."""
        if type(vocab_size) is not int or not 260 <= vocab_size <= 4096:
            raise ValueError("vocabulary must contain bytes/specials and fit V2")
        sequences, receipts = [], []
        for doc in documents:
            if doc.get("split") != "train" or doc.get("approved") is not True:
                raise ValueError("BPE fitting requires approved TRAIN ONLY sources")
            if not all(doc.get(k) for k in ("id", "license", "provenance", "text", "sha256")):
                raise ValueError("missing training source provenance")
            raw = doc["text"].encode("utf-8")
            if hashlib.sha256(raw).hexdigest() != doc["sha256"]:
                raise ValueError("training source hash mismatch")
            receipts.append((doc["id"], doc["sha256"]))
            sequences.append([value + BYTE_OFFSET for value in raw])
        if not sequences or len({s[0] for s in receipts}) != len(receipts):
            raise ValueError("missing or duplicate training sources")
        merges = []
        vocab = [b""] * 4 + [bytes([b]) for b in range(256)]
        while len(vocab) < vocab_size:
            counts = Counter(pair for ids in sequences for pair in pairwise(ids))
            if not counts:
                raise ValueError("insufficient training text to fit requested BPE vocabulary")
            pair = min(counts, key=lambda p: (-counts[p], vocab[p[0]], vocab[p[1]], p))
            sequences = [merge_pair(ids, pair, len(vocab)) for ids in sequences]
            vocab.append(vocab[pair[0]] + vocab[pair[1]])
            merges.append(pair)
        return cls(tuple(merges), tuple(sorted(receipts)))
