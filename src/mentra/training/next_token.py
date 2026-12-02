"""Safe candidate-to-candidate foundational continuation; no accepted mutation.

Stage 1 starts from the verified accepted V2 checkpoint; every later stage
starts from the immediately preceding candidate.  Strict dataset equality,
checkpoint file SHA-256, weights SHA-256, tokenizer/profile identity, and
parent-child lineage are verified before continuation and hard-fail closed.
Native ``train`` uses a FRESH optimizer per new lesson; replay_percent=15
previous-lesson TRAIN rehearsal; development/held-out/retention data is never
trained or replayed.  Earlier stages are re-evaluated after each new stage.
Never calls ``record_decision``; never modifies accepted checkpoint/ledger;
never promotes; nothing runs on import.  No accepted fallback.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import load, restore_model, tokenizer_from_state
from ..curriculum.planner import accepted
from ..data.documents import load_documents, validate_documents
from ..data.next_token import DATASET_NAME, LESSON_ID, MAX_STAGE, make_foundational_curriculum
from ..tokenization.byte_level import ByteLevelTokenizer
from .language import LanguageOptions, train

REPLAY_PERCENT = 15
RETENTION_MAX_LOSS_INCREASE = 0.25
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _lesson_id(stage: int) -> str:
    return f"{LESSON_ID}/stage-{stage:02d}"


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


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _stage_train(dataset, stage: int) -> list[dict]:
    return [row for row in dataset.train if row["curriculum_stage"] == stage]


def _stage_heldout(dataset, stage: int) -> list[dict]:
    return [row for row in dataset.heldout if row["curriculum_stage"] == stage]


def _check_sha256(value, name: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"invalid {name}; strict 64-hex SHA-256 required")


def _load_verified_candidate(checkpoint, *, expected_checkpoint_sha256: str,
                             expected_weights_sha256: str) -> dict:
    """Missing/invalid/corrupt candidate => hard failure; no accepted fallback."""
    _check_sha256(expected_checkpoint_sha256, "expected previous checkpoint sha256")
    _check_sha256(expected_weights_sha256, "expected previous weights sha256")
    path = Path(checkpoint)
    if not path.is_file():
        raise ValueError(f"previous candidate checkpoint missing: {path}")
    actual_file = file_sha256(path)
    if actual_file != expected_checkpoint_sha256:
        raise ValueError("previous candidate checkpoint file SHA-256 mismatch")
    state = load(path, expected_sha256=expected_checkpoint_sha256)  # strict V2 schema + weights_only + weight digest
    if state["weights_sha256"] != expected_weights_sha256:
        raise ValueError("previous candidate weights SHA-256 mismatch")
    restore_model(state)  # re-verify strict native tensors + recomputed weights digest
    return state


def _verify_parent_artifact(state: dict, parent: dict) -> None:
    """Explicit parent-child lineage: recorded parent artifact + inherited weights."""
    parent_path = Path(parent["path"])
    if not parent_path.is_file():
        raise ValueError("parent checkpoint artifact missing for lineage verification")
    _check_sha256(parent["sha256"], "parent checkpoint sha256")
    if file_sha256(parent_path) != parent["sha256"]:
        raise ValueError("parent artifact SHA-256 does not match recorded parent-child lineage")
    _check_sha256(parent.get("weights_sha256", ""), "parent weights sha256")
    parent_state = load(parent_path, expected_sha256=parent["sha256"])
    if parent_state["weights_sha256"] != parent["weights_sha256"]:
        raise ValueError("parent artifact weights SHA-256 mismatch")
    if state["initial_weights_sha256"] != parent["weights_sha256"]:
        raise ValueError("child did not inherit exact parent weights; parent-child lineage broken")
    if parent_state["lesson_id"] != parent.get("lesson_id"):
        raise ValueError("parent lesson identity mismatch")


def _verify_candidate_lineage(prev: dict, *, stage: int, prev_lesson_id: str,
                              accepted_root_checkpoint_sha256: str, accepted_root_weights_sha256: str,
                              tokenizer_sha256: str, profile: str) -> None:
    """Previous candidate must be exactly the immediately preceding stage, chained to root."""
    if prev.get("lesson_id") != prev_lesson_id:
        raise ValueError(f"previous candidate lesson mismatch; expected {prev_lesson_id}, got {prev.get('lesson_id')}")
    if prev["config"]["profile"] != profile:
        raise ValueError("previous candidate profile mismatch")
    if prev["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("previous candidate tokenizer identity mismatch")
    parent = prev.get("parent")
    if not parent:
        raise ValueError("previous candidate has no parent lineage; cannot chain")
    if stage == 2:  # previous stage-1 candidate must itself start from the accepted immutable root
        if parent["sha256"] != accepted_root_checkpoint_sha256 or parent["weights_sha256"] != accepted_root_weights_sha256:
            raise ValueError("stage-1 candidate parent is not the verified accepted root; no accepted fallback")
    _verify_parent_artifact(prev, parent)


def _default_retention_evaluator(parent_checkpoint: str, child_checkpoint: str, tokenizer_sha256: str,
                                 dataset, *, prior_stage: int, stage: int, sequence_length: int) -> dict:
    """Read-only earlier-stage retention: parent loss vs child loss on unchanged data."""
    records = _stage_heldout(dataset, prior_stage) or _stage_train(dataset, prior_stage)
    split = "development" if _stage_heldout(dataset, prior_stage) else "train"
    tokenizer = ByteLevelTokenizer(tokenizer_from_state(load(parent_checkpoint, expected_sha256=None)))
    parent_model = restore_model(load(parent_checkpoint, expected_sha256=None))
    child_model = restore_model(load(child_checkpoint, expected_sha256=None))

    def loss(model) -> float:
        from ..evaluation.next_token import evaluate_next_token
        return float(evaluate_next_token(model, tokenizer, records, split=split,
                                          windows_length=min(sequence_length, model.cfg.context_size))["loss"])

    before, after = loss(parent_model), loss(child_model)
    change = after - before
    return {"prior_stage": prior_stage, "evaluated_after_stage": stage, "loss_before": before, "loss_after": after,
            "loss_change": change, "max_loss_increase": RETENTION_MAX_LOSS_INCREASE,
            "retained": change <= RETENTION_MAX_LOSS_INCREASE, "no_model_or_checkpoint_writes": True,
            "retention_data_split": split, "not_promotion": True}


def _evaluate_prior_stages(parent_checkpoint: str, child_checkpoint: str, tokenizer_sha256: str, dataset, *,
                           stage: int, sequence_length: int, evaluator=None) -> dict:
    """Re-evaluate every earlier stage after a new stage; read-only."""
    evaluate = evaluator or _default_retention_evaluator
    results: dict[str, dict] = {}
    for prior_stage in range(1, stage):
        results[str(prior_stage)] = evaluate(parent_checkpoint, child_checkpoint, tokenizer_sha256, dataset,
                                              prior_stage=prior_stage, stage=stage, sequence_length=sequence_length)
    return results


def continue_foundational_stage(ledger, dataset_dir, output, *, stage: int, previous_candidate=None,
                                expected_previous_checkpoint_sha256: str | None = None,
                                expected_previous_weights_sha256: str | None = None, previous_stage: int | None = None,
                                total_steps: int = 1, eval_every: int = 1, batch_size: int = 1,
                                sequence_length: int = 32, learning_rate: float = 3e-4,
                                max_runtime_seconds: float = 600.0, replay_percent: int = REPLAY_PERCENT,
                                evaluate_retention: bool = True, retention_evaluator=None,
                                repository=None) -> dict:
    """Safe candidate-to-candidate continuation; nothing trains on import.

    Stage 1: parent = verified accepted checkpoint. Stage N>=2: parent =
    immediately preceding stage N-1 candidate (strictly verified); no accepted
    fallback; explicit previous_stage; output must be fresh/isolated; accepted
    checkpoint + ledger verified unchanged afterwards; no promotion; no
    ``record_decision``; no accepted-ledger writes.
    """
    if type(stage) is not int or not 1 <= stage <= MAX_STAGE:
        raise ValueError("stage must be 1..26")
    if replay_percent != REPLAY_PERCENT:
        raise ValueError("foundational curriculum requires declared 15% previous-lesson rehearsal")
    ledger = Path(ledger)
    repository = Path.cwd() if repository is None else Path(repository)
    output = Path(output)
    if output.exists():
        raise ValueError("refusing to reuse output directory; candidates are isolated; accepted artifacts are never overwritten")

    # --- accepted immutable root: verify BEFORE anything; snapshot for after-check ---
    accepted_record = accepted(ledger)
    accepted_checkpoint = accepted_record["checkpoint"]
    accepted_checkpoint_sha256 = accepted_record["checkpoint_sha256"]
    accepted_weights_sha256 = accepted_record["weights_sha256"]
    accepted_ledger_digest = accepted_record["digest"]
    accepted_state = load(accepted_checkpoint, expected_sha256=accepted_checkpoint_sha256)
    if accepted_state["weights_sha256"] != accepted_weights_sha256:
        raise ValueError("accepted weight identity mismatch")
    restore_model(accepted_state)  # strict
    if accepted_state["config"]["profile"] != "foundation":
        raise ValueError("foundational next-token curriculum requires accepted foundation profile")
    accepted_tokenizer_sha256 = accepted_state["tokenizer_sha256"]
    accepted_ledger_path = ledger / "accepted.json"
    accepted_checkpoint_before = file_sha256(accepted_checkpoint)
    accepted_ledger_before = file_sha256(accepted_ledger_path)

    # --- strict dataset equality + isolation ---
    dataset = make_foundational_curriculum()
    root = Path(dataset_dir)
    disk_train = load_documents(root / "train.jsonl")
    disk_heldout = load_documents(root / "heldout.jsonl")
    if disk_train != list(dataset.train) or disk_heldout != list(dataset.heldout):
        raise ValueError("dataset differs from deterministic foundational curriculum; fail closed")
    current_train = _stage_train(dataset, stage)
    current_heldout = _stage_heldout(dataset, stage)
    if not current_train:
        raise ValueError("no current-stage training documents")
    training_ids = {row["id"] for row in current_train}
    heldout_ids = {row["id"] for row in dataset.heldout}
    heldout_texts = {_normalized(row["text"]) for row in dataset.heldout}
    if output.resolve() in {Path(accepted_checkpoint).resolve().parent, accepted_ledger_path.resolve().parent}:
        raise ValueError("candidate output cannot overlap accepted checkpoint/ledger location")

    # --- accepted previous sources (replay + retention + tokenizer receipts); fail closed ---
    previous_accepted = _accepted_sources(accepted_state, repository)
    accepted_receipts = accepted_state["sources"]["receipts"]
    old_train_ids = {row[0] for row in accepted_receipts if row[2] == "train"}
    old_dev_ids = sorted(row[0] for row in accepted_receipts if row[2] == "development")
    available = {d["id"]: d["sha256"] for d in previous_accepted}
    if any(available.get(row[0]) != row[1] for row in accepted_receipts):
        raise ValueError("previous accepted source hash changed or disappeared")
    if not old_train_ids or not old_dev_ids:
        raise ValueError("15% rehearsal + retention require accepted previous train + development sources")

    records = validate_documents(previous_accepted + list(dataset.train) + list(dataset.heldout))

    # --- parent selection: accepted root (stage 1) vs immediately preceding candidate (stage N-1) ---
    if stage == 1:
        if previous_candidate is not None or expected_previous_checkpoint_sha256 is not None or \
                expected_previous_weights_sha256 is not None or previous_stage is not None:
            raise ValueError("stage 1 must start from the accepted checkpoint; no previous candidate allowed")
        parent_state = accepted_state
        parent_checkpoint = accepted_checkpoint
        parent_checkpoint_sha256 = accepted_checkpoint_sha256
        parent_weights_sha256 = accepted_weights_sha256
        parent_lesson_id = accepted_state["lesson_id"]
        parent_kind = "accepted_root"
    else:
        if previous_candidate is None:
            raise ValueError("stage N>=2 requires immediately preceding candidate checkpoint; no accepted fallback")
        if not expected_previous_checkpoint_sha256 or not expected_previous_weights_sha256:
            raise ValueError("stage N>=2 requires expected previous checkpoint SHA-256 + weights SHA-256")
        if previous_stage is None:
            previous_stage = stage - 1
        if previous_stage != stage - 1:
            raise ValueError(f"previous_stage must be {stage - 1}; cannot skip or reuse stages")
        prev_path = Path(previous_candidate)
        if prev_path.resolve() == Path(accepted_checkpoint).resolve():
            raise ValueError("stage N>=2 cannot use accepted checkpoint; must use previous candidate")
        if prev_path.resolve() == output.resolve():
            raise ValueError("previous candidate cannot be the current output")
        parent_state = _load_verified_candidate(
            prev_path, expected_checkpoint_sha256=expected_previous_checkpoint_sha256,
            expected_weights_sha256=expected_previous_weights_sha256)
        _verify_candidate_lineage(
            parent_state, stage=stage, prev_lesson_id=_lesson_id(stage - 1),
            accepted_root_checkpoint_sha256=accepted_checkpoint_sha256,
            accepted_root_weights_sha256=accepted_weights_sha256,
            tokenizer_sha256=accepted_tokenizer_sha256, profile=accepted_state["config"]["profile"])
        parent_checkpoint = str(prev_path.resolve())
        parent_checkpoint_sha256 = expected_previous_checkpoint_sha256
        parent_weights_sha256 = expected_previous_weights_sha256
        parent_lesson_id = parent_state["lesson_id"]
        parent_kind = "previous_candidate"

    # --- replay: 15% previous-lesson TRAIN only; exclude current + all held-out/dev/retention ---
    foundational_prev_train = [row for row in dataset.train if row["curriculum_stage"] < stage]
    replay_ids = sorted((old_train_ids | {row["id"] for row in foundational_prev_train}) - training_ids - heldout_ids)
    # validate replay sources are train + not held-out + not current + not retention
    retention_ids = sorted(set(old_dev_ids) | {row["id"] for row in dataset.heldout if row["curriculum_stage"] < stage})
    retention_set = set(retention_ids)
    replay_pool = {d["id"]: d for d in records}
    for rid in replay_ids:
        src = replay_pool[rid]
        if src["split"] != "train" or rid in heldout_ids or rid in training_ids or rid in retention_set:
            raise ValueError(f"replay source {rid} is not previous TRAIN / leaks held-out or retention data")
        if _normalized(src["text"]) in heldout_texts:
            raise ValueError(f"replay source {rid} text leaks held-out evaluation data")
    if any(rid in training_ids for rid in retention_ids):
        raise ValueError("retention data must be separate from training")
    if retention_set & set(replay_ids):
        raise ValueError("retention data must not overlap replay")

    # --- fresh optimizer + native train; origin parent; replay/retention; no accepted writes ---
    origin = {
        **parent_state, "replay_ids": tuple(replay_ids), "retention_ids": tuple(retention_ids),
        "parent": {"sha256": parent_checkpoint_sha256, "weights_sha256": parent_weights_sha256,
                   "lesson_id": parent_lesson_id, "path": parent_checkpoint},
    }
    tokenizer = ByteLevelTokenizer(tokenizer_from_state(parent_state))
    if tokenizer.sha256 != parent_state["tokenizer_sha256"] or tokenizer.sha256 != accepted_tokenizer_sha256:
        raise ValueError("frozen tokenizer identity changed")
    options = LanguageOptions(
        total_steps=total_steps, sequence_length=sequence_length, batch_size=batch_size, eval_every=eval_every,
        profile="foundation", stages=("letters",), lesson_id=_lesson_id(stage),
        training_ids=tuple(sorted(training_ids)),
        development_ids=(tuple(sorted(current_heldout_ids(current_heldout)))
                         if stage > 1 else tuple(old_dev_ids)),
        answer_masked=False, allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=max_runtime_seconds,
        replay_percent=REPLAY_PERCENT, learning_rate=learning_rate,
    )
    report = train(records, tokenizer, output, options, _continuation=origin)  # fresh AdamW; _continuation != resume

    # --- re-evaluate earlier stages after this new stage (read-only) ---
    child_checkpoint = report["checkpoint"]
    retention_after = {}
    if evaluate_retention and stage > 1:
        retention_after = _evaluate_prior_stages(
            parent_checkpoint, child_checkpoint, accepted_tokenizer_sha256, dataset,
            stage=stage, sequence_length=sequence_length, evaluator=retention_evaluator)

    # --- accepted immutable root verified UNCHANGED after training + evaluation ---
    if file_sha256(accepted_checkpoint) != accepted_checkpoint_before or file_sha256(accepted_checkpoint) != accepted_checkpoint_sha256:
        raise RuntimeError("accepted checkpoint changed; refusing candidate report")
    if file_sha256(accepted_ledger_path) != accepted_ledger_before:
        raise RuntimeError("accepted ledger changed; refusing candidate report")
    if accepted(ledger)["digest"] != accepted_ledger_digest:
        raise RuntimeError("accepted ledger digest changed; refusing candidate report")

    return {**report, "accepted_checkpoint_unchanged": True, "accepted_ledger_unchanged": True,
            "promotion": False, "candidate_only": True, "answer_masked": False,
            "replay_percent": REPLAY_PERCENT, "dataset_source": f"datasets/curricula/{DATASET_NAME}",
            "stage": stage, "previous_stage": (stage - 1 if stage > 1 else None),
            "lesson_id": _lesson_id(stage), "parent_kind": parent_kind,
            "parent_checkpoint": parent_checkpoint, "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "parent_weights_sha256": parent_weights_sha256, "parent_lesson_id": parent_lesson_id,
            "accepted_root_checkpoint_sha256": accepted_checkpoint_sha256,
            "accepted_root_weights_sha256": accepted_weights_sha256,
            "previous_candidate_verified": stage > 1, "no_accepted_fallback": True, "no_record_decision": True,
            "fresh_optimizer_new_lesson": True, "replay_ids": list(replay_ids), "retention_ids": list(retention_ids),
            "replay_only_previous_train": True, "heldout_excluded_from_training_and_replay": True,
            "candidate_output_isolated": str(output), "retention_evaluated_after_stage": bool(retention_after),
            "prior_stage_retention": retention_after}


def current_heldout_ids(rows: list[dict]) -> list[str]:
    return sorted(row["id"] for row in rows)


def train_foundational(ledger, dataset_dir, output, *, stage: int = 1, total_steps: int = 1, eval_every: int = 1,
                       batch_size: int = 1, sequence_length: int = 32, learning_rate: float = 3e-4,
                       max_runtime_seconds: float = 600.0, replay_percent: int = REPLAY_PERCENT,
                       previous_candidate=None, expected_previous_checkpoint_sha256: str | None = None,
                       expected_previous_weights_sha256: str | None = None, previous_stage: int | None = None,
                       repository=None) -> dict:
    """Back-compatible safe adapter; stage 1 accepted root, stage N>=2 previous candidate.

    Original Task-1 accepted-reload-every-stage behavior is corrected: stage
    N>=2 no longer reloads accepted; see ``continue_foundational_stage``.
    """
    return continue_foundational_stage(
        ledger, dataset_dir, output, stage=stage, previous_candidate=previous_candidate,
        expected_previous_checkpoint_sha256=expected_previous_checkpoint_sha256,
        expected_previous_weights_sha256=expected_previous_weights_sha256, previous_stage=previous_stage,
        total_steps=total_steps, eval_every=eval_every, batch_size=batch_size, sequence_length=sequence_length,
        learning_rate=learning_rate, max_runtime_seconds=max_runtime_seconds, replay_percent=replay_percent,
        repository=repository)
