"""Native V2 teacher-directed micro-updates on one accepted student lineage."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import load
from ..curriculum.planner import accepted, ledger_lock
from ..data.documents import STAGES, validate_documents
from ..tokenization.bpe import ByteBPE
from .language import LanguageOptions, train


@dataclass(frozen=True)
class NativeMicroUpdateEvidence:
    student_id: str
    applied_target_ids: tuple[str, ...]
    parent_checkpoint_sha256: str
    child_checkpoint_sha256: str
    parent_weights_sha256: str
    child_weights_sha256: str
    optimizer_steps: int


class VerifiedTargetPort(Protocol):
    target_id: str
    concept_id: str
    source_ref: str
    verifier: object


def _valid_target(item: object) -> bool:
    verifier = getattr(getattr(item, "verifier", None), "value", None)
    return (
        all(isinstance(getattr(item, field, None), str) and getattr(item, field).strip()
            for field in ("target_id", "concept_id", "source_ref"))
        and verifier in {"curriculum_answer_key", "deterministic_verifier", "independent_review"}
    )


class NativeTeacherMicroTrainer:
    """Apply bounded teacher updates while preserving one V2 model and AdamW state.

    Each call writes an immutable candidate checkpoint step. The accepted ledger
    is read-only here; only the separate continuation review can promote a child.
    Verified target source_ref values must name exact authorized TRAIN documents.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer: ByteBPE,
        output: str | Path,
        options: LanguageOptions,
        ledger: str | Path,
        verified_target_catalog: tuple[VerifiedTargetPort, ...],
    ) -> None:
        self.records = validate_documents(deepcopy(records))
        self.tokenizer = tokenizer
        self.output = Path(output)
        if self.output.exists() and any(self.output.iterdir()):
            raise ValueError("teacher micro-update output must be empty; preserve prior candidates")
        self.options = options
        self.ledger = Path(ledger)
        with ledger_lock(self.ledger) as directory:
            self.parent = accepted(directory)
            self.parent_state = load(
                self.parent["checkpoint"], expected_sha256=self.parent["checkpoint_sha256"],
            )
        state = self.parent_state
        if options.lesson_id == state["lesson_id"]:
            raise ValueError("teacher micro-updates require a new lesson ID")
        if state["tokenizer_sha256"] != tokenizer.sha256 or state["config"]["profile"] != options.profile:
            raise ValueError("teacher micro-updates cannot change tokenizer or model lineage")
        available = {row["id"]: row["sha256"] for row in self.records}
        if any(available.get(row[0]) != row[1] for row in state["sources"]["receipts"]):
            raise ValueError("an accepted prior source is missing or has changed")
        exposed = state.get("curriculum_exposure", state["protocol"]["stages"])
        if max(STAGES.index(stage) for stage in options.stages) > max(STAGES.index(stage) for stage in exposed) + 1:
            raise ValueError("teacher micro-update lesson skips a curriculum prerequisite")
        old_ids = tuple(sorted({row[0] for row in state["sources"]["receipts"] if row[2] == "train"}))
        retention_ids = tuple(sorted({row[0] for row in state["sources"]["receipts"] if row[2] == "development"}))
        eligible = {
            row["id"] for row in self.records
            if row["stage"] in options.stages and row["split"] == "train"
        }
        current_ids = set(options.training_ids) if options.training_ids else eligible - set(old_ids)
        if (not current_ids or not current_ids.issubset(eligible) or
            current_ids.intersection(old_ids) or not old_ids or not retention_ids):
            raise ValueError("new lesson needs distinct authorized TRAIN sources and prior retention coverage")
        if options.training_ids and len(options.training_ids) != len(set(options.training_ids)):
            raise ValueError("current lesson TRAIN source IDs must be unique")
        self.options = replace(options, training_ids=tuple(sorted(current_ids)))
        if any(not _valid_target(item) for item in verified_target_catalog):
            raise ValueError("verified target catalog must contain valid verifier records")
        catalog_ids = [item.target_id for item in verified_target_catalog]
        if len(set(catalog_ids)) != len(catalog_ids):
            raise ValueError("verified target catalog contains duplicate IDs")
        self.verified_target_catalog = {item.target_id: item for item in verified_target_catalog}
        self.training_by_id = {
            row["id"]: row for row in self.records
            if row["id"] in current_ids and row["split"] == "train"
        }
        if len(self.training_by_id) != len(current_ids):
            raise ValueError("current lesson TRAIN source IDs are missing or duplicated")
        self.origin = {
            **state,
            "replay_ids": old_ids,
            "retention_ids": retention_ids,
            "parent": {
                "sha256": self.parent["checkpoint_sha256"],
                "weights_sha256": self.parent["weights_sha256"],
                "lesson_id": state["lesson_id"],
                "path": self.parent["checkpoint"],
            },
        }
        self._checkpoint: Path | None = None
        self._checkpoint_sha256 = self.parent["checkpoint_sha256"]
        self._weights_sha256 = self.parent["weights_sha256"]
        self._step = 0
        self._sequence = 0
        self._student_id: str | None = None
        self._used_target_ids: set[str] = set()

    @property
    def checkpoint_path(self) -> Path | None:
        """Latest immutable candidate checkpoint; never the accepted checkpoint."""
        return self._checkpoint

    @property
    def optimizer_step(self) -> int:
        return self._step

    def apply_update(
        self,
        student_id: str,
        parent_checkpoint_sha256: str,
        parent_weights_sha256: str,
        targets: tuple[VerifiedTargetPort, ...],
    ) -> NativeMicroUpdateEvidence:
        if not student_id.strip():
            raise ValueError("stable student identity is required")
        if self._student_id not in (None, student_id):
            raise ValueError("one micro-update session cannot switch student identity")
        if (parent_checkpoint_sha256 != self._checkpoint_sha256 or
            parent_weights_sha256 != self._weights_sha256):
            raise ValueError("micro-update request does not match the active candidate lineage")
        if self._step >= self.options.total_steps:
            raise ValueError("teacher micro-update exceeds the preregistered lesson step budget")
        with ledger_lock(self.ledger) as directory:
            current_parent = accepted(directory)
        if current_parent["digest"] != self.parent["digest"]:
            raise ValueError("accepted student moved during the micro-update session")
        if not targets or any(not _valid_target(item) for item in targets):
            raise ValueError("micro-update requires typed, independently verified targets")
        target_ids = tuple(item.target_id for item in targets)
        if len(set(target_ids)) != len(target_ids) or self._used_target_ids.intersection(target_ids):
            raise ValueError("target IDs must be unique and unused within this lesson")
        concepts = {item.concept_id for item in targets}
        if len(concepts) != 1:
            raise ValueError("one micro-update cannot mix concepts")

        source_ids: list[str] = []
        for target in targets:
            if self.verified_target_catalog.get(target.target_id) != target:
                raise ValueError("teacher target is not present in the independent verifier catalog")
            source_id = target.source_ref
            source = self.training_by_id.get(source_id)
            if source is None:
                raise ValueError("verified target must reference an authorized current-lesson TRAIN document")
            if source.get("concept_id", source["id"]) != target.concept_id:
                raise ValueError("verified target concept does not match its source document")
            if source_id not in source_ids:
                source_ids.append(source_id)

        next_step = self._step + 1
        update = {
            "sequence": self._sequence + 1,
            "action": "request_weight_update",
            "concept_id": next(iter(concepts)),
            "target_ids": list(target_ids),
            "source_ids": source_ids,
            "source_sha256": {identity: self.training_by_id[identity]["sha256"] for identity in source_ids},
            "optimizer_step_start": next_step,
            "optimizer_step_end": next_step,
        }
        kwargs = {
            "stop_after": next_step,
            "_micro_training_ids": tuple(source_ids),
            "_teacher_update": update,
        }
        if self._checkpoint is None:
            kwargs["_continuation"] = self.origin
        else:
            kwargs["resume_from"] = self._checkpoint
        report = train(self.records, self.tokenizer, self.output, self.options, **kwargs)
        child = load(report["checkpoint"])
        if child["parent"]["sha256"] != self.parent["checkpoint_sha256"]:
            raise ValueError("candidate no longer descends from the session's accepted parent")
        if child["initial_weights_sha256"] != self.parent["weights_sha256"]:
            raise ValueError("candidate did not inherit the exact accepted parent weights")
        if child["step"] != next_step or len(child["instructional_updates"]) != self._sequence + 1:
            raise ValueError("native trainer did not record the requested micro-update sequence")
        parent_checkpoint = self._checkpoint_sha256
        parent_weights = self._weights_sha256
        child_checkpoint = file_sha256(report["checkpoint"])
        child_weights = child["weights_sha256"]
        if child_checkpoint == parent_checkpoint or child_weights == parent_weights:
            raise RuntimeError("teacher micro-update did not produce a distinct checkpoint and changed weights")
        with ledger_lock(self.ledger) as directory:
            current_parent = accepted(directory)
        if current_parent["digest"] != self.parent["digest"]:
            raise ValueError("accepted student moved while the micro-update was executing")
        self._checkpoint = Path(report["checkpoint"])
        self._checkpoint_sha256 = child_checkpoint
        self._weights_sha256 = child_weights
        self._step = next_step
        self._sequence += 1
        self._student_id = student_id
        self._used_target_ids.update(target_ids)
        return NativeMicroUpdateEvidence(
            student_id=student_id,
            applied_target_ids=target_ids,
            parent_checkpoint_sha256=parent_checkpoint,
            child_checkpoint_sha256=child_checkpoint,
            parent_weights_sha256=parent_weights,
            child_weights_sha256=child_weights,
            optimizer_steps=1,
        )
