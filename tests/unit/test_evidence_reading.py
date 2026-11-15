"""Regression gates for *source assertions*, not learned semantics or factual truth."""
from __future__ import annotations

import json
from mentra.memory.continual import ReadingMemory, connect
from mentra.memory.evidence import EvidenceReader, parse_assertion, parse_question


READER = """# Farm observations
The cow eats grass.
Grass is eaten by the cow.
The goat is near an animal poster.
A poster says "the goat is an animal".
The cow is an animal.
The cow is not a vehicle.
The cow drinks water.
The goat is a type of animal was an incorrect printed example.
It is not true that the horse is an animal.
The cow is not near the tractor.
"""


def test_supported_grammar_and_directionality():
    assert parse_assertion("The cow is a type of animal.").relation == "type_of"
    assert parse_assertion("The cow is an animal.").object == "animal"
    assert parse_assertion("The cow is not an animal.").polarity == "negative"
    assert parse_assertion("It is not true that the cow is an animal.").polarity == "negative"
    assert parse_assertion("The cow does not eat grass.").polarity == "negative"
    assert parse_assertion("The cow never eats grass.").polarity == "negative"
    passive = parse_assertion("Grass is eaten by the cow.")
    assert (passive.subject, passive.relation, passive.object) == ("cow", "eat", "grass")
    assert parse_assertion("The goat is near the horse.").relation == "near"
    near_poster = parse_assertion("The goat is near an animal poster.")
    assert (near_poster.relation, near_poster.object) == ("near", "animal poster")
    assert parse_question("Does cow eat grass?").relation == "eat"
    assert parse_question("What does cow eat?") == ("cow", "eat")


def test_unsafe_contexts_abstain_even_with_lexical_overlap():
    rejected = [
        'The sign displayed "the goat is an animal".',
        'The poster says the goat is an animal.',
        'A witness claimed that the goat is an animal.',
        'The goat is an animal was an incorrect printed example.',
        'If the goat is an animal, it must breathe.',
        'The goat is an animal, but a witness disagreed.',
        'It is not true that the cow is not an animal.',
    ]
    assert all(parse_assertion(s) is None for s in rejected)
    assert parse_question('Why is a goat an animal?') is None


def test_source_cited_question_answer_and_denial(tmp_path):
    db = tmp_path / 'study.sqlite'
    reader = ReadingMemory(db)
    reader.read(READER, 'lesson-1')
    e = EvidenceReader(db)
    r = e.ask('Does cow eat grass?', 'lesson-1')
    assert r['status'] == 'source_asserts' and r['positive_count'] == 2
    assert r['negative_count'] == 0
    assert all(x['source'] == 'lesson-1' and 'span' in x and len(x['source_sha256']) == 64
               for x in r['evidence'])
    assert e.ask('Is goat an animal?', 'lesson-1')['status'] == 'insufficient_evidence'
    assert e.ask('Is the cow a vehicle?', 'lesson-1')['status'] == 'source_denies'
    assert e.ask('Is the horse an animal?', 'lesson-1')['status'] == 'source_denies'
    assert e.ask('Is cow near tractor?', 'lesson-1')['status'] == 'source_denies'
    assert e.ask('Is the animal a cow?', 'lesson-1')['status'] == 'insufficient_evidence'
    assert e.ask('What does cow eat?', 'lesson-1')['status'] == 'source_asserts'
    assert e.ask('Why did the goat eat?', 'lesson-1')['status'] == 'unsupported_question'
    with connect(db) as con:
        assert con.execute('SELECT COUNT(*) FROM proposals WHERE state != ?', ('provisional',)).fetchone()[0] == 0


def test_cross_document_conflict_and_scoped_evidence(tmp_path):
    db = tmp_path / 'cross.sqlite'
    mem = ReadingMemory(db)
    mem.read('The cow is an animal.', 'book-1')
    mem.read('The cow is not an animal.', 'book-2')
    e = EvidenceReader(db)
    got = e.ask('Is cow an animal?')
    assert got['status'] == 'conflicting_source_statements'
    assert got['answer'] is None
    assert {x['source'] for x in got['evidence']} == {'book-1', 'book-2'}
    assert e.ask('Is cow an animal?', 'book-1')['status'] == 'source_asserts'
    assert e.ask('Is cow an animal?', 'book-2')['status'] == 'source_denies'
    assert e.ask('Is cow an animal?', 'not-ingested')['status'] == 'insufficient_evidence'


def test_repeated_fiction_does_not_become_truth(tmp_path):
    db = tmp_path / 'repeat.sqlite'
    memory = ReadingMemory(db)
    for i in range(4):
        memory.read('The poster says "The goat is an animal". The goat is near an animal poster.', f'poster-{i}')
    query = EvidenceReader(db).ask('Is goat an animal?')
    assert query['status'] == 'insufficient_evidence'
    assert not query['evidence']


def test_study_pipeline_preserves_real_closed_book_boundary(tmp_path):
    db = tmp_path / 'flow.sqlite'
    passage = 'The cow eats grass. The cow drinks water. The goat eats grass. The meadow contains bright green flowers every morning.'
    e = EvidenceReader(db)
    before = e.study(passage, 'notes', question='What does cow eat?')
    assert before['reading']['observations'] == 4
    assert before['model_weights_updated'] is False
    assert all(len(x['memory']) == 4 for x in before['closed_book'])
    assert all('original' not in x for x in before['closed_book'])
    assert before['question']['status'] == 'source_asserts'
    after = e.study(passage, 'notes', review=True, question='Does goat eat grass?')
    assert after['reading']['reimported']
    assert after['review']['gaps_repaired'] == 1
    assert len(e.memory.recall('notes')[-1]['memory']) == 5
    assert after['question']['status'] == 'source_asserts'
    assert all(p['state'] == 'provisional_not_truth' for p in after['proposals_after_review'])


def test_open_question_handles_different_denials_without_false_conflict(tmp_path):
    db = tmp_path / "complex.sqlite"
    mem = ReadingMemory(db)
    mem.read("The cow eats grass. The cow does not eat stones.", "f1")
    e = EvidenceReader(db)
    response = e.ask("What does cow eat?")
    assert response["status"] == "source_asserts"
    assert "grass" in response["answer"]
    mem.read("The cow does not eat grass.", "f2")
    response = e.ask("What does cow eat?")
    assert response["status"] == "conflicting_source_statements"
    assert response["answer"] is None