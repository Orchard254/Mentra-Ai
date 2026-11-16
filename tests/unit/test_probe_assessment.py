import hashlib

import pytest

from mentra.interfaces.adaptive import CurriculumProgressionVerifier
from mentra.interfaces.probes import (
    ModelBundle,
    NativeProbeAssessor,
    ProbeCatalog,
    build_native_probe_assessor,
)
from mentra.teachers.contracts import (
    ConceptEvidence,
    ConceptObjective,
    ConceptStatus,
    CurriculumContext,
    LearnerProfile,
    TeacherContext,
)

PARENT = "a" * 64
CANDIDATE = "b" * 64
PARENT_WEIGHTS = "c" * 64
CANDIDATE_WEIGHTS = "d" * 64
TOKENIZER = "e" * 64


def catalogs(tmp_path, *, accuracy=1.0, minimum_items=1):
    transfer_file = tmp_path / "transfer.jsonl"
    transfer_file.write_text('{"probe_type": "transfer"}\n', encoding="utf-8")
    retention_file = tmp_path / "retention.jsonl"
    retention_file.write_text('{"probe_type": "retention"}\n', encoding="utf-8")
    transfer = ProbeCatalog(
        "counting", "transfer", transfer_file,
        hashlib.sha256(transfer_file.read_bytes()).hexdigest(), accuracy, minimum_items,
    )
    retention = ProbeCatalog(
        "letters", "retention", retention_file,
        hashlib.sha256(retention_file.read_bytes()).hexdigest(), accuracy, minimum_items,
    )
    return (transfer,), (retention,)


def context(status=ConceptStatus.RETENTION_VERIFIED):
    objective = ConceptObjective("counting", "Count in order", prerequisites=("letters",))
    curriculum = CurriculumContext(
        (ConceptObjective("letters", "Recognize letters"), objective), "counting",
    )
    learner = LearnerProfile(concepts=(
        ConceptEvidence("letters", ConceptStatus.TRANSFER_VERIFIED, attempts=2,
                        independent_attempts=2, transfer_passes=2),
        ConceptEvidence("counting", status, attempts=2, independent_attempts=2,
                        transfer_passes=2, retention_passes=2),
    ))
    return TeacherContext(curriculum, learner)


class FakeSource:
    def __init__(self):
        self.calls = []
        self.parent_model = object()
        self.candidate_model = object()

    def model_for(self, checkpoint_sha256):
        self.calls.append(checkpoint_sha256)
        if checkpoint_sha256 == PARENT:
            return ModelBundle(PARENT, PARENT_WEIGHTS, None, TOKENIZER,
                               self.parent_model, object())
        if checkpoint_sha256 == CANDIDATE:
            return ModelBundle(CANDIDATE, CANDIDATE_WEIGHTS, PARENT, TOKENIZER,
                               self.candidate_model, object())
        raise ValueError("unknown checkpoint in fake source")


class FakeEvaluator:
    def __init__(self, source, *, transfer_correct=True, parent_correct=True, candidate_correct=True):
        self.source = source
        self.transfer_correct = transfer_correct
        self.parent_correct = parent_correct
        self.candidate_correct = candidate_correct
        self.calls = []

    def evaluate(self, model, tokenizer, probes, probe_sha256, max_new_tokens):
        self.calls.append((probe_sha256, max_new_tokens))
        probe_type = probes[0]["probe_type"]
        if probe_type == "transfer":
            correct = self.transfer_correct
        else:
            correct = (
                self.parent_correct if model is self.source.parent_model
                else self.candidate_correct
            )
        return {
            "probe_type": probe_type,
            "probe_sha256": probe_sha256,
            "items": [
                {"id": probe["id"], "concept_id": probe["concept_id"],
                 "category": probe["category"], "full_response_exact": bool(correct)}
                for probe in probes
            ],
        }


def install_probe_loading(monkeypatch):
    monkeypatch.setattr(
        "mentra.interfaces.probes.load_adaptive_probes",
        lambda path, sha, records, tokenizer, *, probe_type, concept_ids: [
            {"id": f"{probe_type}-1", "probe_type": probe_type, "concept_id": concept_ids[0],
             "category": "exact", "family": "heldout-family",
             "template_family": "heldout-template", "prompt": "unseen prompt",
             "choices": ["two", "one"], "answer": "two"}
        ],
    )


def assessor(tmp_path, evaluator, source=None, **kwargs):
    transfer, retention = catalogs(tmp_path, **kwargs)
    return NativeProbeAssessor(
        source or FakeSource(), [],
        parent_checkpoint_sha256=PARENT, parent_weights_sha256=PARENT_WEIGHTS,
        transfer_catalogs=transfer, retention_catalogs=retention,
        evaluator=evaluator,
    )


def test_sealed_assessment_requires_candidate_lineage_and_valid_hashes(tmp_path, monkeypatch):
    install_probe_loading(monkeypatch)
    source = FakeSource()
    subject = assessor(tmp_path, FakeEvaluator(source), source=source)
    invalid_hash = subject.assess(context(), "not-a-sha")
    assert invalid_hash["transfer_passed"] is False
    assert invalid_hash["retention_passed"] is False
    assert subject.assess(context(), PARENT)["reason"] == "candidate is the accepted parent"

    class WrongParent(FakeSource):
        def model_for(self, checkpoint_sha256):
            bundle = super().model_for(checkpoint_sha256)
            if checkpoint_sha256 == CANDIDATE:
                return ModelBundle(CANDIDATE, CANDIDATE_WEIGHTS, "f" * 64, TOKENIZER,
                                   self.candidate_model, object())
            return bundle

    wrong_source = WrongParent()
    wrong = assessor(tmp_path, FakeEvaluator(wrong_source), source=wrong_source).assess(context(), CANDIDATE)
    assert wrong["transfer_passed"] is False
    assert "does not descend" in wrong["reason"]


def test_transfer_and_retention_are_scored_separately_on_sealed_probes(tmp_path, monkeypatch):
    install_probe_loading(monkeypatch)
    source = FakeSource()
    evaluator = FakeEvaluator(source)
    subject = assessor(tmp_path, evaluator, source=source)
    report = subject.assess(context(), CANDIDATE)
    assert report["checkpoint_sha256"] == CANDIDATE
    assert report["candidate_weights_sha256"] == CANDIDATE_WEIGHTS
    assert report["parent_checkpoint_sha256"] == PARENT
    assert report["transfer_passed"] is True
    assert report["retention_passed"] is True
    assert report["transfer"]["reports"][0]["passed"] is True
    assert report["retention"]["reports"][0]["passed"] is True
    assert source.calls == [CANDIDATE, PARENT]
    assert len(evaluator.calls) == 3  # one transfer, one parent retention, one candidate retention
    assert CurriculumProgressionVerifier().independently_qualifies(context(), CANDIDATE) is False
    assert CurriculumProgressionVerifier(subject).independently_qualifies(context(), CANDIDATE) is True


def test_retention_regression_and_transfer_failure_block_progression(tmp_path, monkeypatch):
    install_probe_loading(monkeypatch)
    source = FakeSource()
    regressing = assessor(tmp_path, FakeEvaluator(source, candidate_correct=False), source=source)
    report = regressing.assess(context(), CANDIDATE)
    assert report["transfer_passed"] is True
    assert report["retention_passed"] is False
    assert report["retention"]["reports"][0]["regressed_ids"] == ["retention-1"]
    assert CurriculumProgressionVerifier(regressing).independently_qualifies(context(), CANDIDATE) is False

    source = FakeSource()
    failing_transfer = assessor(tmp_path, FakeEvaluator(source, transfer_correct=False), source=source)
    report = failing_transfer.assess(context(), CANDIDATE)
    assert report["transfer_passed"] is False
    assert CurriculumProgressionVerifier(failing_transfer).independently_qualifies(context(), CANDIDATE) is False


def test_unmet_curriculum_mastery_and_prerequisites_still_block_verified_progression(tmp_path, monkeypatch):
    install_probe_loading(monkeypatch)
    source = FakeSource()
    subject = assessor(tmp_path, FakeEvaluator(source), source=source)
    verifier = CurriculumProgressionVerifier(subject)
    assert verifier.independently_qualifies(context(ConceptStatus.INDEPENDENT), CANDIDATE) is False
    assert verifier.independently_qualifies(context(), "f" * 64) is False


def test_runner_progresses_only_on_independently_verified_evidence(tmp_path, monkeypatch):
    from mentra.orchestration.runner import LessonRunner
    from mentra.teachers import TeacherDecisionEngine

    install_probe_loading(monkeypatch)
    source = FakeSource()
    subject = assessor(tmp_path, FakeEvaluator(source), source=source)

    class NeverCalled:
        def provide(self, decision):
            raise AssertionError("an ADVANCE decision must not present a TRAIN task")

        def attempt(self, *args):
            raise AssertionError("an ADVANCE decision must not call the student")

        def evaluate(self, *args):
            raise AssertionError("an ADVANCE decision must not use TRAIN answer keys")

    runner = LessonRunner(
        TeacherDecisionEngine(), NeverCalled(), NeverCalled(), NeverCalled(),
        CurriculumProgressionVerifier(subject),
    )
    verified = runner.run(
        "one-student", context(), initial_checkpoint_sha256=CANDIDATE,
        initial_weights_sha256=CANDIDATE_WEIGHTS,
    )
    assert verified.status == "advance_verified"
    assert [event.kind for event in verified.trace] == ["teacher_decision", "progression_verified"]

    source = FakeSource()
    regressing = assessor(tmp_path, FakeEvaluator(source, candidate_correct=False), source=source)
    blocked = LessonRunner(
        TeacherDecisionEngine(), NeverCalled(), NeverCalled(), NeverCalled(),
        CurriculumProgressionVerifier(regressing),
    ).run("one-student", context(), initial_checkpoint_sha256=CANDIDATE,
          initial_weights_sha256=CANDIDATE_WEIGHTS)
    assert blocked.status == "progression_blocked"
    assert [event.kind for event in blocked.trace][-1] == "progression_blocked"


def test_probe_catalog_requires_hashed_sealed_configuration(tmp_path):
    path = tmp_path / "catalog.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    catalog = ProbeCatalog("counting", "transfer", path, sha, 0.9, 2)
    assert catalog.sha256 == sha
    with pytest.raises(ValueError, match="valid probe type"):
        ProbeCatalog("counting", "train", path, sha, 0.9, 2)
    with pytest.raises(ValueError, match="SHA-256"):
        ProbeCatalog("counting", "transfer", path, "short", 0.9, 2)
    with pytest.raises(ValueError, match="accuracy threshold"):
        ProbeCatalog("counting", "transfer", path, sha, 2.0, 2)
    with pytest.raises(ValueError, match="positive integer"):
        ProbeCatalog("counting", "transfer", path, sha, 0.9, 0)


def test_builder_rejects_missing_probe_catalogs():
    with pytest.raises(ValueError, match="both transfer and retention"):
        NativeProbeAssessor(
            FakeSource(), [], parent_checkpoint_sha256=PARENT,
            parent_weights_sha256=PARENT_WEIGHTS, transfer_catalogs=(), retention_catalogs=(),
        )
    assert callable(build_native_probe_assessor)
