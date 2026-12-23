"""Config-driven adaptive V2 lesson entry point with authoritative curriculum input.

The configuration file is the caller-supplied curriculum/learner source of truth.
It cannot be changed by the teacher, does not contain sealed examination answers,
and never accepts a checkpoint. Probe catalogs are hash-pinned external files.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from ..curriculum.planner import accepted
from ..data.academy import AcademyCorpus
from ..data.documents import load_documents
from ..orchestration.sessions import append_session_record
from ..teachers.contracts import (
    ConceptEvidence,
    ConceptObjective,
    ConceptStatus,
    CurriculumContext,
    LearnerProfile,
    TeacherContext,
)
from ..training.language import LanguageOptions
from ..training.teacher_updates import NativeTeacherMicroTrainer
from .adaptive import (
    CurriculumProgressionVerifier,
    NativeCheckpointResolver,
    build_native_lesson_runner,
    build_verified_target_catalog,
)
from .probes import ProbeCatalog, build_native_probe_assessor

SCHEMA = "mentra-adaptive-lesson-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COUNT_FIELDS = (
    "attempts", "guided_attempts", "independent_attempts", "transfer_passes", "retention_passes",
)


def _path(base: Path, value: str, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty path")
    path = Path(value)
    return path if path.is_absolute() else base / path


def _status(value: str, field: str) -> ConceptStatus:
    if not isinstance(value, str) or value not in ConceptStatus.__members__:
        raise ValueError(f"{field} must name a learner evidence state")
    return ConceptStatus[value]


def load_lesson_config(path: str | Path) -> dict:
    """Read and strictly validate an adaptive lesson configuration."""
    config_path = Path(path)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError("unsupported adaptive lesson configuration schema")
    required = (
        "student_id", "ledger", "corpus", "output", "active_concept_id", "objectives",
        "learner", "identities_by_concept", "stage_by_concept", "probes", "training",
    )
    if any(field not in data for field in required):
        raise ValueError("adaptive lesson configuration is incomplete")
    if not str(data["student_id"]).strip():
        raise ValueError("a stable student identity is required")
    resolved = dict(data)
    base = config_path.parent.resolve()
    for field in ("ledger", "corpus", "output"):
        resolved[field] = _path(base, data[field], field)
    resolved["session_log"] = (
        _path(base, data["session_log"], "session_log") if data.get("session_log") else None
    )
    initial_pair = (
        data.get("initial_checkpoint_sha256") is not None,
        data.get("initial_weights_sha256") is not None,
    )
    if any(initial_pair) and not all(initial_pair):
        raise ValueError("an initial candidate requires both checkpoint and weight fingerprints")
    if all(initial_pair):
        if any(not _SHA256.fullmatch(str(data[key])) for key in (
            "initial_checkpoint_sha256", "initial_weights_sha256",
        )):
            raise ValueError("initial candidate fingerprints must be SHA-256 values")
    for probe_type in ("transfer", "retention"):
        entries = data["probes"].get(probe_type, [])
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"progression requires at least one {probe_type} probe catalog")
        fixed = []
        for entry in entries:
            if not isinstance(entry, dict) or not _SHA256.fullmatch(str(entry.get("sha256", ""))):
                raise ValueError(f"{probe_type} catalog requires a SHA-256 fingerprint")
            catalog_path = _path(base, entry["path"], f"{probe_type} probe path")
            if file_sha256(catalog_path) != entry["sha256"]:
                raise ValueError(f"{probe_type} probe catalog checksum mismatch")
            fixed.append({**entry, "path": catalog_path})
        resolved["probes"][probe_type] = fixed
    return resolved


def build_curriculum_context(config: dict) -> CurriculumContext:
    """Build the full prerequisite graph from the authoritative config only."""
    objectives = []
    for row in config["objectives"]:
        if not isinstance(row, dict) or not row.get("concept_id") or not row.get("learning_goal"):
            raise ValueError("each curriculum objective needs an ID and learning goal")
        objectives.append(ConceptObjective(
            concept_id=row["concept_id"],
            learning_goal=row["learning_goal"],
            prerequisites=tuple(row.get("prerequisites", ())),
            prerequisite_status=_status(row.get("prerequisite_status", "TRANSFER_VERIFIED"),
                                        "prerequisite_status"),
            mastery_status=_status(row.get("mastery_status", "RETENTION_VERIFIED"),
                                   "mastery_status"),
            mastery_criteria=tuple(row.get("mastery_criteria", ())),
        ))
    curriculum = CurriculumContext(tuple(objectives), config["active_concept_id"])
    concepts = set(config["identities_by_concept"])
    if concepts - {item.concept_id for item in objectives}:
        raise ValueError("lesson source concepts are missing from the curriculum graph")
    return curriculum


def build_learner_profile(config: dict) -> LearnerProfile:
    """Convert configured, count-backed learner evidence into the typed profile."""
    evidence = []
    for row in config["learner"]:
        if not isinstance(row, dict) or not row.get("concept_id"):
            raise ValueError("learner evidence requires a concept ID")
        counts = {}
        for field in _COUNT_FIELDS:
            value = row.get(field, 0)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError("learner evidence counts must be non-negative integers")
            counts[field] = value
        evidence.append(ConceptEvidence(
            concept_id=row["concept_id"],
            status=_status(row.get("status", "UNKNOWN"), "learner status"),
            association_ids=tuple(row.get("association_ids", ())),
            observed_errors=tuple(row.get("observed_errors", ())),
            **counts,
        ))
    return LearnerProfile(tuple(evidence))


def build_probe_catalogs(config: dict) -> tuple[tuple[ProbeCatalog, ...], tuple[ProbeCatalog, ...]]:
    result = []
    for probe_type in ("transfer", "retention"):
        catalogs = []
        for row in config["probes"][probe_type]:
            if not row.get("concept_id") or not 0.0 <= float(row["minimum_accuracy"]) <= 1.0:
                raise ValueError("probe catalog requires a concept and a valid accuracy threshold")
            catalogs.append(ProbeCatalog(
                concept_id=row["concept_id"], probe_type=probe_type, path=row["path"],
                sha256=row["sha256"], minimum_accuracy=float(row["minimum_accuracy"]),
                minimum_items_per_category=int(row["minimum_items_per_category"]),
            ))
        result.append(tuple(catalogs))
    return result[0], result[1]


class _ExistingCandidatePort:
    """Expose an already-produced candidate to the hash-checking resolver."""

    def __init__(self, path: Path) -> None:
        self.checkpoint_path = path


class _AssessmentOnlyTrainer:
    """Expose the candidate for inference but refuse further weight updates."""

    def __init__(self, path: Path) -> None:
        self.checkpoint_path = path

    def apply_update(self, *_args, **_kwargs):
        raise RuntimeError("candidate review sessions cannot apply further weight updates")


def _candidate_path(output: Path, checkpoint_sha256: str) -> Path:
    if not output.is_dir():
        raise ValueError("candidate review requires an existing immutable candidate directory")
    matches = [
        path for path in output.glob("*.pt")
        if path.is_file() and file_sha256(path) == checkpoint_sha256
    ]
    if len(matches) != 1:
        raise ValueError("initial candidate is missing from its immutable checkpoint directory")
    return matches[0]


def compose_lesson(config: dict) -> dict:
    """Construct all native ports; start no turn, update, assessment or promotion."""
    curriculum = build_curriculum_context(config)
    learner = build_learner_profile(config)
    transfer, retention = build_probe_catalogs(config)
    records = load_documents(config["corpus"])
    corpus = AcademyCorpus(records)
    identities = {
        concept: tuple(ids) for concept, ids in config["identities_by_concept"].items()
    }
    stages = dict(config["stage_by_concept"])
    if set(identities) != set(stages):
        raise ValueError("each lesson concept needs exactly one explicit training stage")
    selected_ids = [identity for ids in identities.values() for identity in ids]
    if not selected_ids or len(set(selected_ids)) != len(selected_ids):
        raise ValueError("lesson needs unique explicit TRAIN source IDs")
    target_catalog = build_verified_target_catalog(corpus, identities, stages)

    parent = accepted(config["ledger"])
    state = load(parent["checkpoint"], expected_sha256=parent["checkpoint_sha256"])
    tokenizer = tokenizer_from_state(state)
    reserved = {"profile", "stages", "training_ids"}
    if reserved.intersection(config["training"]):
        raise ValueError("lesson training config cannot override lineage, stages or source scope")
    options = LanguageOptions(
        profile=state["config"]["profile"],
        stages=tuple(sorted(set(stages.values()))),
        training_ids=tuple(sorted(selected_ids)),
        **config["training"],
    )
    if tokenizer.sha256 != state["tokenizer_sha256"]:
        raise ValueError("checkpoint tokenizer integrity mismatch")
    initial_checkpoint = config.get("initial_checkpoint_sha256") or parent["checkpoint_sha256"]
    initial_weights = config.get("initial_weights_sha256") or parent["weights_sha256"]
    if config.get("initial_checkpoint_sha256"):
        # Review mode: assess an already-produced, immutable candidate. It cannot
        # apply another update, so the accepted lineage stays untouched.
        existing_path = _candidate_path(config["output"], initial_checkpoint)
        resolver = NativeCheckpointResolver(
            config["ledger"], _ExistingCandidatePort(existing_path),
        )
        trainer = _AssessmentOnlyTrainer(existing_path)
    else:
        trainer = NativeTeacherMicroTrainer(
            records, tokenizer, config["output"], options, config["ledger"], target_catalog,
        )
        resolver = NativeCheckpointResolver(config["ledger"], trainer)
    if config.get("initial_checkpoint_sha256"):
        resolved_path = resolver.resolve(initial_checkpoint)
        candidate_state = load(resolved_path, expected_sha256=initial_checkpoint)
        if weights_digest(restore_model(candidate_state)) != initial_weights:
            raise ValueError("initial candidate weight fingerprint does not match its checkpoint")
    assessor = build_native_probe_assessor(
        resolver, records,
        parent_checkpoint_sha256=parent["checkpoint_sha256"],
        parent_weights_sha256=parent["weights_sha256"],
        transfer_catalogs=transfer, retention_catalogs=retention,
        max_new_tokens=int(config.get("max_new_tokens", 8)),
    )
    progression = CurriculumProgressionVerifier(assessor)
    runner = build_native_lesson_runner(
        records, tokenizer, config["output"], options, config["ledger"],
        identities, stages,
        max_new_tokens=int(config.get("max_new_tokens", 48)),
        seed=int(config.get("seed", 42)),
        progression=progression, trainer=trainer,
    )
    context = TeacherContext(
        curriculum, learner,
        min_targets_per_update=int(config.get("min_targets_per_update", 3)),
    )
    return {
        "runner": runner,
        "context": context,
        "progression": progression,
        "student_id": config["student_id"],
        "initial_checkpoint_sha256": initial_checkpoint,
        "initial_weights_sha256": initial_weights,
        "session_log": config["session_log"],
        "max_turns": int(config.get("max_turns", 32)),
    }


def execute_lesson(path: str | Path) -> dict:
    """Run one configured adaptive session and persist its answer-free evidence."""
    config = load_lesson_config(path)
    session = compose_lesson(config)
    result = session["runner"].run(
        session["student_id"], session["context"],
        initial_checkpoint_sha256=session["initial_checkpoint_sha256"],
        initial_weights_sha256=session["initial_weights_sha256"],
        max_turns=session["max_turns"],
    )
    record = None
    if session["session_log"] is not None:
        record = append_session_record(session["session_log"], result)
    return {
        "schema": "mentra-adaptive-lesson-result-v1",
        "status": result.status,
        "turns": result.turns,
        "student_id": result.student_id,
        "checkpoint_sha256": result.checkpoint_sha256,
        "weights_sha256": result.weights_sha256,
        "trace": [event.kind for event in result.trace],
        "assessment": session["progression"].last_evidence,
        "session_record_sha256": record["record_sha256"] if record else None,
        "scope": "engineering lesson session; no acceptance, promotion or learning claim",
    }
