import hashlib

from mentra.data.academy import AcademyCorpus
from mentra.interfaces.adaptive import (
    AuthoredPracticeProvider,
    CurriculumProgressionVerifier,
    NativeV2Student,
    CurriculumAnswerKeyEvaluator,
    build_verified_target_catalog,
)
from mentra.orchestration.runner import InstructionalMaterial
from mentra.teachers.contracts import (
    AssistanceLevel,
    IllustrationMode,
    ConceptObjective,
    ConceptStatus,
    ConceptEvidence,
    CurriculumContext,
    LearnerProfile,
    TeachingAction,
    TeachingDecision,
    TeachingStrategy,
    TeacherContext,
)


def make_corpus():
    text = """Lesson: Counting
Explanation:
Count one object, then the next object.
Examples:
1, 2, 3
Question: What number comes after one?
Answer: two
"""
    return AcademyCorpus([{
        "id": "counting-train-01",
        "text": text,
        "license": "CC0-1.0",
        "provenance": "authored test fixture",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "language": "en",
        "stage": "letters",
        "family": "counting-family",
        "template_family": "counting-template",
        "version": "test-v1",
        "storage_location": "tests",
        "split": "train",
        "approved": True,
        "concept_id": "counting",
    }])


def make_decision(action):
    return TeachingDecision(
        "counting", action, "counting",
        TeachingStrategy.WORKED_EXAMPLE if action is TeachingAction.INTRODUCE_CONCEPT
        else TeachingStrategy.INDEPENDENT_PRACTICE,
        IllustrationMode.NONE, (),
        "Present one counting task.", "Test the authored counting objective.",
    )


def test_authored_adapters_grade_only_exact_train_answer_and_issue_verified_target():
    corpus = make_corpus()
    identities = {"counting": ("counting-train-01",)}
    stages = {"counting": "letters"}
    catalog = build_verified_target_catalog(corpus, identities, stages)
    assert len(catalog) == 1
    provider = AuthoredPracticeProvider(corpus, identities, stages)
    material = provider.provide(make_decision(TeachingAction.INTRODUCE_CONCEPT))
    assert "two" not in material.prompt.casefold()
    evaluator = CurriculumAnswerKeyEvaluator(corpus, identities, stages, catalog)

    guided = evaluator.evaluate(
        make_decision(TeachingAction.INTRODUCE_CONCEPT), material, "two",
        LearnerProfile(),
    )
    assert guided.response.correct is True
    assert guided.response.assistance is AssistanceLevel.EXPLANATION
    assert guided.verified_targets == catalog
    assert guided.learner.status("counting") is ConceptStatus.GUIDED

    wrong = evaluator.evaluate(
        make_decision(TeachingAction.INDEPENDENT_ATTEMPT), material, "three",
        guided.learner,
    )
    assert wrong.response.correct is False
    assert wrong.verified_targets == ()


def test_authored_train_answer_key_cannot_certify_transfer_or_retention():
    import pytest

    corpus = make_corpus()
    identities = {"counting": ("counting-train-01",)}
    stages = {"counting": "letters"}
    catalog = build_verified_target_catalog(corpus, identities, stages)
    provider = AuthoredPracticeProvider(corpus, identities, stages)
    decision = make_decision(TeachingAction.ASSESS_TRANSFER)
    with pytest.raises(NotImplementedError, match="separate approved probe catalogs"):
        provider.provide(decision)
    evaluator = CurriculumAnswerKeyEvaluator(corpus, identities, stages, catalog)
    with pytest.raises(NotImplementedError, match="cannot certify transfer or retention"):
        evaluator.evaluate(decision, provider.provide(
            make_decision(TeachingAction.INTRODUCE_CONCEPT)
        ), "two", LearnerProfile())



def test_native_student_uses_the_checkpoint_supplied_by_the_runner(monkeypatch):
    calls = []

    class Resolver:
        def resolve(self, checkpoint_sha256):
            calls.append(("resolve", checkpoint_sha256))
            return "verified-candidate.pt"

    def fake_generate(checkpoint, prompt, **kwargs):
        calls.append(("generate", checkpoint, prompt, kwargs))
        return {"continuation": "two"}

    monkeypatch.setattr("mentra.interfaces.adaptive.generate", fake_generate)
    student = NativeV2Student(Resolver(), max_new_tokens=12, seed=7)
    answer = student.attempt(
        "student-1", "a" * 64,
        InstructionalMaterial("counting", "Question: What comes after one?", "Count forward."),
    )
    assert answer == "two"
    assert calls[0] == ("resolve", "a" * 64)
    assert calls[1][0:3] == (
        "generate", "verified-candidate.pt",
        "Count forward.\n\nQuestion: What comes after one?",
    )
    assert calls[1][3] == {"max_new_tokens": 12, "seed": 7, "greedy": True}



def test_train_answer_key_evidence_cannot_satisfy_transfer_and_retention_mastery():
    objective = ConceptObjective("counting", "Count in order")
    context = TeacherContext(
        CurriculumContext((objective,), "counting"),
        LearnerProfile(concepts=(
            ConceptEvidence(
                "counting", ConceptStatus.INDEPENDENT,
                attempts=2, independent_attempts=2,
            ),
        )),
    )
    # Without an independent assessor, TRAIN answer-key evidence cannot
    # certify mastery. Progression is bound to the exact active checkpoint.
    verifier = CurriculumProgressionVerifier()
    assert verifier.independently_qualifies(context, "a" * 64) is False
