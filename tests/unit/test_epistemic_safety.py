"""Questions and uncertain punctuation must not become factual claims."""
from mentra.memory.continual import ReadingMemory
from mentra.memory.evidence import EvidenceReader, parse_assertion


def test_interrogatives_and_exclamations_never_become_assertions():
    for sample in [
        "The cow is an animal?",
        "The cow eats grass?",
        "The cow is an animal!",
        "Does the cow eat grass?",
        "The cow is an animal؟",
        "The cow eats grass！",
    ]:
        assert parse_assertion(sample) is None, sample


def test_question_only_document_does_not_answer_as_fact(tmp_path):
    db = tmp_path / "question.sqlite"
    passage = "Is the goat an animal? The goat is an animal? Does the cow eat grass?"
    ReadingMemory(db).read(passage, "questions-only")
    reader = EvidenceReader(db)
    assert reader.ask("Is goat an animal?")["status"] == "insufficient_evidence"
    assert reader.ask("Does cow eat grass?")["status"] == "insufficient_evidence"


def test_conflict_abstains_despite_multiple_positive_sources(tmp_path):
    db = tmp_path / "conflict.sqlite"
    memory = ReadingMemory(db)
    for i in range(5):
        memory.read("The cow is an animal.", f"copy-{i}")
    memory.read("The cow is not an animal.", "denial")
    result = EvidenceReader(db).ask("Is cow an animal?")
    assert result["status"] == "conflicting_source_statements"
    assert result["answer"] is None
    assert result["positive_count"] == 5
    assert result["negative_count"] == 1


def test_repeated_questions_do_not_gain_truth_from_frequency(tmp_path):
    db = tmp_path / "frequency.sqlite"
    memory = ReadingMemory(db)
    for i in range(30):
        memory.read("Is the goat an animal? The goat is an animal?", f"faq-{i}")
    result = EvidenceReader(db).ask("Is goat an animal?")
    assert result["status"] == "insufficient_evidence"
    assert result["positive_count"] == 0


def test_exactly_once_source_identity(tmp_path):
    db = tmp_path / "source.sqlite"
    memory = ReadingMemory(db)
    memory.read("The cow eats grass.", "same")
    assert memory.read("The cow eats grass.", "same")["reimported"] is True
    res = EvidenceReader(db).ask("Does cow eat grass?")
    assert res["positive_count"] == 1

def test_altered_observation_cannot_forge_source_evidence(tmp_path):
    from mentra.memory.continual import connect
    db = tmp_path / "altered.sqlite"
    ReadingMemory(db).read("The cow is not an animal. The cow eats grass.", "original")
    with connect(db) as conn:
        conn.execute("UPDATE observations SET raw='The cow is an animal.' WHERE ordinal=0")
    got = EvidenceReader(db).ask("Is cow an animal?")
    assert got["status"] == "source_integrity_failure"
    assert got["answer"] is None and not got["evidence"]


def test_changed_document_content_invalidates_source_hash(tmp_path):
    from mentra.memory.continual import connect
    db = tmp_path / "changed.sqlite"
    ReadingMemory(db).read("The cow is an animal.", "original")
    with connect(db) as conn:
        conn.execute("UPDATE documents SET original='The cow is a vehicle.' WHERE source='original'")
    got = EvidenceReader(db).ask("Is cow an animal?")
    assert got["status"] == "source_integrity_failure"
    assert got["answer"] is None
