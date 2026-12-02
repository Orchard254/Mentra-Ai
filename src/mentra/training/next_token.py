"""Safe setup for a later, explicitly authorized foundational lesson.

A thin adapter over existing native ``train``; no new optimizer/model.  Never
reads/writes accepted ledger, calls ``record_decision``, or promotes candidate.
Nothing runs on import.
"""
from __future__ import annotations

from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import load, tokenizer_from_state
from ..curriculum.planner import accepted
from ..data.documents import load_documents, validate_documents
from ..data.next_token import DATASET_NAME, LESSON_ID, make_foundational_curriculum
from ..tokenization.byte_level import ByteLevelTokenizer
from .language import LanguageOptions, train


def _accepted_sources(state: dict, repository: Path) -> list[dict]:
    """Resolve every accepted receipt from project-local JSONL; fail closed."""
    receipts = state["sources"]["receipts"]
    wanted = {row[0]: row[1] for row in receipts}
    found: dict[str, dict] = {}
    datasets = repository / "datasets"
    if datasets.exists():
        for path in sorted(datasets.rglob("*.jsonl")):
            try:
                rows = load_documents(path)
            except (ValueError, KeyError, TypeError):
                continue
            for row in rows:
                if wanted.get(row["id"]) == row["sha256"]:
                    found[row["id"]] = row
    previous = [found[identity] for identity in sorted(wanted) if identity in found]
    if len(previous) != len(wanted):
        raise ValueError("cannot resolve all accepted sources; 15% rehearsal cannot be silently dropped")
    return previous


def train_foundational(ledger: str | Path, dataset_dir: str | Path, output: str | Path, *,
                        stage: int = 1, total_steps: int = 1, eval_every: int = 1,
                        batch_size: int = 1, sequence_length: int = 32, learning_rate: float = 3e-4,
                        max_runtime_seconds: float = 600.0, replay_percent: int = 15) -> dict:
    """Continue accepted V2 weights on one stage with 15% previous rehearsal.

    First experiment starts stage 1; later stages need separate gate/retention
    review. `output` must be fresh/isolated. No promotion is performed.
    """
    if type(stage) is not int or not 1 <= stage <= 26:
        raise ValueError("stage must be 1..26")
    if replay_percent != 15:
        raise ValueError("foundational curriculum requires declared 15% previous-lesson rehearsal")
    output = Path(output)
    if output.exists():
        raise ValueError("refusing to reuse output directory; accepted artifacts are never overwritten")
    ledger = Path(ledger)
    parent = accepted(ledger)
    state = load(parent["checkpoint"], expected_sha256=parent["checkpoint_sha256"])
    if state["config"]["profile"] != "foundation":
        raise ValueError("foundational next-token curriculum requires accepted foundation profile")
    checkpoint_sha256 = file_sha256(parent["checkpoint"])
    root = Path(dataset_dir)
    dataset = make_foundational_curriculum()
    disk_train = load_documents(root / "train.jsonl")
    disk_heldout = load_documents(root / "heldout.jsonl")
    if disk_train != list(dataset.train) or disk_heldout != list(dataset.heldout):
        raise ValueError("dataset differs from deterministic foundational curriculum")
    receipts = state["sources"]["receipts"]
    previous = _accepted_sources(state, Path.cwd())
    current_train = [row for row in dataset.train if row["curriculum_stage"] == stage]
    current_heldout = [row for row in dataset.heldout if row["curriculum_stage"] == stage]
    records = validate_documents(previous + list(dataset.train) + list(dataset.heldout))
    old_train = tuple(sorted(row[0] for row in receipts if row[2] == "train"))
    old_dev = tuple(sorted(row[0] for row in receipts if row[2] == "development"))
    if not old_train or not old_dev:
        raise ValueError("15% rehearsal requires accepted previous train + development sources")
    origin = {
        **state, "replay_ids": old_train, "retention_ids": old_dev,
        "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                   "lesson_id": state["lesson_id"], "path": parent["checkpoint"]},
    }
    options = LanguageOptions(
        total_steps=total_steps, sequence_length=sequence_length, batch_size=batch_size, eval_every=eval_every,
        profile="foundation", stages=("letters",), lesson_id=f"{LESSON_ID}/stage-{stage:02d}",
        training_ids=tuple(sorted(row["id"] for row in current_train)),
        development_ids=tuple(sorted(row["id"] for row in current_heldout)), answer_masked=False,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=max_runtime_seconds,
        replay_percent=replay_percent, learning_rate=learning_rate,
    )
    tokenizer = ByteLevelTokenizer(tokenizer_from_state(state))
    if tokenizer.sha256 != state["tokenizer_sha256"]:
        raise ValueError("frozen tokenizer identity changed")
    report = train(records, tokenizer, output, options, _continuation=origin)
    if file_sha256(parent["checkpoint"]) != checkpoint_sha256 or accepted(ledger)["digest"] != parent["digest"]:
        raise RuntimeError("accepted checkpoint/ledger changed; refusing candidate report")
    return {**report, "accepted_checkpoint_unchanged": True, "accepted_ledger_unchanged": True,
            "promotion": False, "candidate_only": True, "answer_masked": False, "replay_percent": 15,
            "dataset_source": f"datasets/curricula/{DATASET_NAME}", "stage": stage}
