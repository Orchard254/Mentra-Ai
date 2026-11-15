"""Frozen R3 synthetic reading smoke, not an independent semantic exam."""
from __future__ import annotations
import json
from dataclasses import replace
from pathlib import Path
from mentra.memory.continual import ReadingMemory
from mentra.training.reading import ReadingTrainOptions, train_reading

ROOT = Path(__file__).resolve().parent
DB = ROOT / "synthetic_reading.sqlite"
FAMILIES = [
    "river bird that nests in wetlands",
    "mountain fox that lives in cliffs",
    "desert mouse that shelters in dunes",
    "forest cat that hides in branches",
]


def populate():
    if DB.exists():
        DB.unlink()
    memory = ReadingMemory(DB)
    for prefix, n_sources, n_per_source in [("train", 4, 20), ("val", 2, 12)]:
        for source_idx in range(n_sources):
            source = f"{prefix}-{source_idx}"
            sentences = []
            for i in range(n_per_source):
                family = FAMILIES[(i + source_idx) % len(FAMILIES)]
                # Novel nonce entity strings; same small fixed sentence constructions.
                entity = f"{prefix[0]}{source_idx}{i:03}"
                sentences.append(f"The {entity} is a {family}.")
            passage = "# Field observations\n" + "\n".join(sentences)
            record = memory.read(passage, source, "learning-to-read smoke")
            assert record["observations"] == n_per_source, record


def main():
    populate()
    options = ReadingTrainOptions(
        database=DB,
        train_sources=tuple(f"train-{i}" for i in range(4)),
        val_sources=tuple(f"val-{i}" for i in range(2)),
        output_dir=ROOT / "candidate-17", seed=17, steps=120,
        research_only=True,
    )
    reports = []
    for seed in (17, 29):
        run = replace(options, seed=seed, output_dir=ROOT / f"candidate-{seed}")
        report = train_reading(run)
        reports.append(report)
        print(json.dumps({"seed":seed,"initial_loss":report["validation_loss_before"],
           "final_loss":report["validation_loss_after"],
           "initial_accuracy":report["heldout_exact_before"],
           "final_accuracy":report["heldout_exact_after"],
           "majority_accuracy":report["heldout_exact_majority_word"],
           "permuted_notes_accuracy":report["heldout_exact_trained_with_permuted_known_notes"],
           "weights_changed":report["native_weight_sha_before"] != report["native_weight_sha_after"]}),flush=True)
    (ROOT / "RESULTS.json").write_text(json.dumps(reports,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
