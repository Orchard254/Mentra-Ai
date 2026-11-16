"""Hash-bound native transfer/retention assessment for progression decisions.

This module only reads verified checkpoints and sealed probe catalogs. It never
trains, mutates accepted weights, accepts a candidate or exposes probe answers
to the teacher. The progression verifier consumes the structured report.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from ..evaluation.academy import (
    compare_retention_reports,
    evaluate_probes,
    load_adaptive_probes,
    score_transfer_report,
)
from .adaptive import NativeCheckpointResolver

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ProbeCatalog:
    """Curriculum-owned, hash-pinned sealed assessment configuration."""

    concept_id: str
    probe_type: str
    path: Path
    sha256: str
    minimum_accuracy: float
    minimum_items_per_category: int

    def __post_init__(self) -> None:
        if not self.concept_id.strip() or self.probe_type not in {"transfer", "retention"}:
            raise ValueError("probe catalog requires a concept and a valid probe type")
        if not isinstance(self.path, Path) or not self.path.is_file():
            raise ValueError("probe catalog must reference an existing sealed catalog file")
        if not _SHA256.fullmatch(self.sha256):
            raise ValueError("probe catalog requires a SHA-256 fingerprint")
        if not 0.0 <= self.minimum_accuracy <= 1.0:
            raise ValueError("probe accuracy threshold must be within zero and one")
        if (not isinstance(self.minimum_items_per_category, int)
            or isinstance(self.minimum_items_per_category, bool)
            or self.minimum_items_per_category < 1):
            raise ValueError("probe category coverage must be a positive integer")


@dataclass(frozen=True)
class ModelBundle:
    """One verified checkpoint restored for read-only neural assessment."""

    checkpoint_sha256: str
    weights_sha256: str
    parent_checkpoint_sha256: str | None
    tokenizer_sha256: str
    model: object
    tokenizer: object


class CheckpointModelSource(Protocol):
    def model_for(self, checkpoint_sha256: str) -> ModelBundle: ...


class NativeCheckpointModelSource:
    """Resolve and restore only checkpoints inside the accepted/candidate lineage."""

    def __init__(self, resolver: NativeCheckpointResolver) -> None:
        self.resolver = resolver

    def model_for(self, checkpoint_sha256: str) -> ModelBundle:
        path = self.resolver.resolve(checkpoint_sha256)
        state = load(path, expected_sha256=checkpoint_sha256)
        model = restore_model(state)
        weights = weights_digest(model)
        if weights != state["weights_sha256"]:
            raise ValueError("checkpoint weight fingerprint does not match its restored model")
        tokenizer = tokenizer_from_state(state)
        if tokenizer.sha256 != state["tokenizer_sha256"]:
            raise ValueError("checkpoint tokenizer integrity mismatch")
        return ModelBundle(
            checkpoint_sha256, weights, state["parent"]["sha256"] if state["parent"] else None,
            tokenizer.sha256, model, tokenizer,
        )


class ProbeEvaluator(Protocol):
    def evaluate(self, model: object, tokenizer: object, probes: list[dict],
                 probe_sha256: str, max_new_tokens: int) -> dict: ...


class NativeProbeEvaluator:
    """Score raw student outputs; it cannot teach, train or accept a checkpoint."""

    def evaluate(self, model: object, tokenizer: object, probes: list[dict],
                 probe_sha256: str, max_new_tokens: int) -> dict:
        return evaluate_probes(model, tokenizer, probes, probe_sha256,
                               max_new_tokens=max_new_tokens)


class NativeProbeAssessor:
    """Independently assess sealed transfer and parent-relative retention."""

    def __init__(
        self,
        model_source: CheckpointModelSource,
        records: list[dict],
        *,
        parent_checkpoint_sha256: str,
        parent_weights_sha256: str,
        transfer_catalogs: tuple[ProbeCatalog, ...],
        retention_catalogs: tuple[ProbeCatalog, ...],
        evaluator: ProbeEvaluator | None = None,
        max_new_tokens: int = 8,
    ) -> None:
        if not _SHA256.fullmatch(parent_checkpoint_sha256) or not _SHA256.fullmatch(parent_weights_sha256):
            raise ValueError("assessment requires a verified parent checkpoint and weight fingerprint")
        if not transfer_catalogs or not retention_catalogs:
            raise ValueError("progression requires both transfer and retention catalogs")
        if any(item.probe_type != "transfer" for item in transfer_catalogs):
            raise ValueError("transfer catalogs must use sealed transfer probes")
        if any(item.probe_type != "retention" for item in retention_catalogs):
            raise ValueError("retention catalogs must use sealed retention probes")
        if not 1 <= max_new_tokens <= 64:
            raise ValueError("probe generation budget must be between one and 64 tokens")
        self.model_source = model_source
        self.records = records
        self.parent_checkpoint_sha256 = parent_checkpoint_sha256
        self.parent_weights_sha256 = parent_weights_sha256
        self.transfer_catalogs = transfer_catalogs
        self.retention_catalogs = retention_catalogs
        self.evaluator = evaluator or NativeProbeEvaluator()
        self.max_new_tokens = max_new_tokens

    def assess(self, context: object, checkpoint_sha256: str) -> dict:
        """Return evidence bound to this exact candidate; fail closed on any gap."""
        objective_id = context.curriculum.active_concept_id
        failed = {
            "checkpoint_sha256": checkpoint_sha256,
            "concept_id": objective_id,
            "transfer_passed": False,
            "retention_passed": False,
            "scope": "sealed transfer and parent-relative retention; fail closed",
        }
        if not _SHA256.fullmatch(checkpoint_sha256):
            return failed
        if checkpoint_sha256 == self.parent_checkpoint_sha256:
            return {**failed, "reason": "candidate is the accepted parent"}
        try:
            candidate = self.model_source.model_for(checkpoint_sha256)
        except Exception as error:
            return {**failed, "reason": f"candidate is outside the verified lineage: {error}"}
        if candidate.parent_checkpoint_sha256 != self.parent_checkpoint_sha256:
            return {**failed, "reason": "candidate does not descend from the accepted parent"}
        if not self.transfer_catalogs or not self.retention_catalogs:
            return failed
        try:
            transfer = self._transfer_evidence(candidate, objective_id)
            retention = self._retention_evidence(candidate)
        except Exception as error:
            return {**failed, "reason": f"invalid sealed assessment evidence: {error}"}
        return {
            "checkpoint_sha256": checkpoint_sha256,
            "candidate_weights_sha256": candidate.weights_sha256,
            "parent_checkpoint_sha256": self.parent_checkpoint_sha256,
            "parent_weights_sha256": self.parent_weights_sha256,
            "concept_id": objective_id,
            "transfer_passed": transfer["passed"],
            "retention_passed": retention["passed"],
            "transfer": transfer,
            "retention": retention,
            "scope": "read-only sealed probes; no training, promotion or mastery certification",
        }

    def _transfer_evidence(self, candidate: ModelBundle, objective_id: str) -> dict:
        reports = []
        for catalog in self.transfer_catalogs:
            if catalog.concept_id != objective_id:
                raise ValueError("transfer catalog is outside the active objective")
            probes = load_adaptive_probes(
                catalog.path, catalog.sha256, self.records, candidate.tokenizer,
                probe_type="transfer", concept_ids=(objective_id,),
            )
            report = self.evaluator.evaluate(
                candidate.model, candidate.tokenizer, probes, catalog.sha256, self.max_new_tokens,
            )
            reports.append(score_transfer_report(
                report, minimum_accuracy=catalog.minimum_accuracy,
                minimum_items_per_category=catalog.minimum_items_per_category,
            ))
        return {"passed": all(item["passed"] for item in reports), "reports": reports}

    def _retention_evidence(self, candidate: ModelBundle) -> dict:
        parent = self.model_source.model_for(self.parent_checkpoint_sha256)
        if parent.tokenizer_sha256 != candidate.tokenizer_sha256:
            raise ValueError("parent and candidate tokenizers differ")
        reports = []
        for catalog in self.retention_catalogs:
            probes = load_adaptive_probes(
                catalog.path, catalog.sha256, self.records, candidate.tokenizer,
                probe_type="retention", concept_ids=(catalog.concept_id,),
            )
            kwargs = {
                "minimum_accuracy": catalog.minimum_accuracy,
                "minimum_items_per_category": catalog.minimum_items_per_category,
            }
            parent_report = self.evaluator.evaluate(
                parent.model, parent.tokenizer, probes, catalog.sha256, self.max_new_tokens,
            )
            candidate_report = self.evaluator.evaluate(
                candidate.model, candidate.tokenizer, probes, catalog.sha256, self.max_new_tokens,
            )
            reports.append(compare_retention_reports(parent_report, candidate_report, **kwargs))
        return {"passed": all(item["passed"] is True for item in reports), "reports": reports}


def build_native_probe_assessor(
    resolver: NativeCheckpointResolver,
    records: list[dict],
    *,
    parent_checkpoint_sha256: str,
    parent_weights_sha256: str,
    transfer_catalogs: tuple[ProbeCatalog, ...],
    retention_catalogs: tuple[ProbeCatalog, ...],
    max_new_tokens: int = 8,
) -> NativeProbeAssessor:
    """Compose the real V2 assessor from verified checkpoints and sealed catalogs."""
    return NativeProbeAssessor(
        NativeCheckpointModelSource(resolver), records,
        parent_checkpoint_sha256=parent_checkpoint_sha256,
        parent_weights_sha256=parent_weights_sha256,
        transfer_catalogs=transfer_catalogs,
        retention_catalogs=retention_catalogs,
        max_new_tokens=max_new_tokens,
    )
