"""Unified Academy lesson/practice views; never synthesize grammatical answers."""
from __future__ import annotations

import re
from pathlib import Path

from .documents import STAGES, load_documents, source_digest, validate_documents

QUESTION = re.compile(r'^(?:\d+[.)]\s*)?(?:Question|Q):\s*(.+)$')
ANSWER = re.compile(r'^(?:Worked answer|Answer|A):\s*(.+)$')


class AcademyCorpus:
    def __init__(self, records: list[dict]):
        validate_documents(records)
        if any(d['split'] not in {'train', 'development'} for d in records):
            raise ValueError('Academy teaching must not contain sealed examination records')
        for doc in records:
            concept_id = doc.get('concept_id', doc['id'])
            prerequisites = doc.get('prerequisites', ())
            if not isinstance(concept_id, str) or not concept_id.strip():
                raise ValueError('Academy concept IDs must be non-empty strings')
            if (not isinstance(prerequisites, (list, tuple)) or
                any(not isinstance(item, str) or not item.strip() for item in prerequisites) or
                len(set(prerequisites)) != len(prerequisites) or concept_id in prerequisites):
                raise ValueError('Academy prerequisite metadata must contain unique non-self concept IDs')
        self.records = records
        self.sha256 = source_digest(records)
        self.by_id = {d['id']: d for d in records}

    @classmethod
    def load(cls, path: str | Path) -> AcademyCorpus:
        return cls(load_documents(path))

    def lessons(self, identities: tuple[str, ...], stage: str) -> list[dict]:
        if stage not in STAGES or not identities or len(set(identities)) != len(identities):
            raise ValueError('explicit unique lesson IDs and native stage required')
        result = []
        for identity in identities:
            row = self.by_id.get(identity)
            if row is None or row['split'] != 'train' or row['stage'] != stage:
                raise ValueError('lesson ID is missing, heldout or incorrectly staged: ' + identity)
            result.append(row)
        return result

    def practice(self, identities: tuple[str, ...], stage: str) -> list[dict]:
        """Read authored Q/A fields from TRAIN text; no grammatical oracle or DEV feedback."""
        result = []
        for doc in self.lessons(identities, stage):
            pending = None
            for line in doc['text'].splitlines():
                question = QUESTION.fullmatch(line.strip())
                answer = ANSWER.fullmatch(line.strip())
                if question:
                    pending = question.group(1)
                elif answer and pending:
                    result.append({'id': f"{doc['id']}:practice:{sum(r['source_id'] == doc['id'] for r in result) + 1}",
                                   'prompt': 'Question: ' + pending + '\nWorked answer:',
                                   'answer': answer.group(1), 'source_id': doc['id'],
                                   'source_sha256': doc['sha256'],
                                   'concept_id': doc.get('concept_id', doc['id']), 'split': 'train'})
                    pending = None
        return result

    def materials(self, identity: str) -> dict:
        """Expose authored explanation/examples from a canonical TRAIN document only."""
        doc = self.by_id.get(identity)
        if doc is None or doc['split'] != 'train':
            raise ValueError('teaching materials must come from canonical TRAIN documents')
        sections = {'explanation': [], 'examples': [], 'teacher_note': []}
        headings = {
            'explanation:': 'explanation',
            'examples:': 'examples',
            'teacher note:': 'teacher_note',
            'guided practice and worked answers:': None,
        }
        active = None
        for line in doc['text'].splitlines():
            heading = headings.get(line.strip().casefold(), 'not_a_heading')
            if heading != 'not_a_heading':
                active = heading
                continue
            if active and line.strip():
                sections[active].append(line.strip())
        return {
            'source_id': identity,
            'source_sha256': doc['sha256'],
            'title': doc.get('title', identity),
            'explanation': ' '.join(sections['explanation']),
            'examples': tuple(sections['examples']),
            'teacher_note': ' '.join(sections['teacher_note']),
        }

    def correction_sources(self, report: dict, eligible_practice: tuple[str, ...],
                           identities: tuple[str, ...], stage: str) -> tuple[str, ...]:
        if report.get('schema') != 'mentra-academy-practice-v1' or report.get('corpus_sha256') != self.sha256:
            raise ValueError('correction feedback must be from this TRAIN corpus')
        authored = {r['id']: r for r in self.practice(identities, stage)}
        selected = set()
        for row in report['items']:
            source = authored.get(row['id'])
            if source is None or row.get('split') != 'train' or any(row.get(k) != source[k] for k in source):
                raise ValueError('unverified or heldout corrective answer')
            if row['id'] in eligible_practice and row['correct'] is False:
                selected.add(row['source_id'])
        if not selected:
            raise ValueError('no verified TRAIN mistakes eligible for corrective teaching')
        return tuple(sorted(selected))
