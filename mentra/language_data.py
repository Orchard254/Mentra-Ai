"""Deterministic original micro-corpus for a tightly scoped language experiment.

This is a *controlled grammar benchmark*, not a general language dataset.
Whole sentences are assigned to one split only. Held-out combinations reuse
vocabulary and grammar from training; success is therefore limited evidence.
"""

import argparse
import hashlib
import json
import random
from itertools import product
from pathlib import Path

ACTORS = (
    "The farmer", "The teacher", "The student", "The child",
    "The driver", "The nurse", "The baker", "The artist",
)
ACTIONS = (
    "reads the book", "carries the basket", "checks the map",
    "opens the window", "finds a letter", "watches the bird",
    "moves the chair", "cleans the table", "holds a cup",
    "draws a picture", "waters the plants", "closes the door",
)
ENDINGS = (
    "", " in the morning", " after lunch",
    " near the house", " at school", " before dinner",
)
STARTS = ("", "Today, ", "Every day, ")


def sentences() -> list[str]:
    result = [f"{start}{actor.lower() if start else actor} {action}{end}."
              for start, actor, action, end in product(STARTS, ACTORS, ACTIONS, ENDINGS)]
    assert len(result) == len(set(result))
    return result


def make_splits(seed: int = 2026) -> dict[str, list[str]]:
    lines = sentences()
    random.Random(seed).shuffle(lines)
    n = len(lines)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    parts = {"train": lines[:n_train], "val": lines[n_train:n_train + n_val],
             "test": lines[n_train + n_val:]}
    assert set(parts["train"]).isdisjoint(parts["val"])
    assert set(parts["train"]).isdisjoint(parts["test"])
    assert set(parts["val"]).isdisjoint(parts["test"])
    return parts


def write_splits(directory: Path, seed: int = 2026) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    result = {"dataset": "mentra-controlled-grammar-v1", "seed": seed, "splits": {}}
    for name, lines in make_splits(seed).items():
        contents = "\n".join(lines) + "\n"
        (directory / f"{name}.txt").write_text(contents, encoding="utf-8")
        result["splits"][name] = {
            "sentences": len(lines), "bytes": len(contents.encode("utf-8")),
            "sha256": hashlib.sha256(contents.encode("utf-8")).hexdigest(),
        }
    (directory / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/language_v0.2")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(json.dumps(write_splits(Path(args.output), args.seed), indent=2))


if __name__ == "__main__":
    main()
