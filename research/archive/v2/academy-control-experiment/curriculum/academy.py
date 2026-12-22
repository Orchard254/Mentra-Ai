"""Preregistered V2 Academy lesson plans and task qualification, not grammar rules."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from ..data.academy import AcademyCorpus
from ..data.documents import STAGES
from ..tokenization.bpe import digest


@dataclass(frozen=True)
class AcademyPlan:
    lesson_id: str
    stage: str
    teaching_ids: tuple[str, ...]
    control_ids: tuple[str, ...]
    probes_sha256: str
    parent_sha256: str
    tokenizer_sha256: str
    steps: int = 128
    length: int = 128
    max_runtime_seconds: float = 300.
    max_new_tokens: int = 8
    min_accuracy: float = .75
    min_improvement: float = .25
    min_control_margin: float = .125
    safe_corrective_practice: tuple[str, ...] = ()
    mode: str = 'new-lesson'

    def __post_init__(self) -> None:
        if not self.lesson_id.startswith('V2/Academy/') or self.stage not in STAGES:
            raise ValueError('explicit V2 Academy lesson identity/stage required')
        if self.mode not in {'new-lesson', 'correction'} or min(self.steps, self.length, self.max_new_tokens) < 1:
            raise ValueError('invalid bounded Academy plan')
        if (not 2 <= self.length <= 1024 or not math.isfinite(self.max_runtime_seconds) or
            self.max_runtime_seconds <= 0 or self.max_new_tokens > 64):
            raise ValueError('invalid sequence/runtime/generation budget')
        if any(not 0 <= n <= 1 for n in (self.min_accuracy, self.min_improvement, self.min_control_margin)):
            raise ValueError('invalid preregistered qualification threshold')
        if set(self.teaching_ids) & set(self.control_ids):
            raise ValueError('teaching and unrelated control sources must differ')

    @classmethod
    def load(cls, path: str | Path) -> AcademyPlan:
        data = json.loads(Path(path).read_text())
        if data.pop('schema', None) != 'mentra-academy-plan-v1':
            raise ValueError('unsupported Academy plan schema')
        for key in ('teaching_ids', 'control_ids', 'safe_corrective_practice'):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    @property
    def sha256(self) -> str:
        return digest({'schema': 'mentra-academy-plan-v1', **asdict(self)})

    def validate_sources(self, corpus: AcademyCorpus) -> None:
        corpus.lessons(self.teaching_ids, self.stage)
        corpus.lessons(self.control_ids, self.stage)
        available = {row['id'] for row in corpus.practice(self.teaching_ids, self.stage)}
        if not set(self.safe_corrective_practice).issubset(available):
            raise ValueError('corrective practice ID has no verified authored TRAIN answer')


def qualify(plan: AcademyPlan, before: dict, after: dict, control: dict) -> dict:
    """Compare measured neural responses; examination answers never enter teaching."""
    reasons = []
    for assessment in (before, after, control):
        if not assessment['items'] or assessment['probe_sha256'] != plan.probes_sha256:
            raise ValueError('assessment does not match the preregistered examination')
        for key in ('first_answer_accuracy', 'choice_accuracy'):
            value = assessment[key]
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('nonfinite or invalid neural assessment')
    for assessment in (before, after, control):
        for metric, flag in [('first_answer_accuracy', 'correct'), ('choice_accuracy', 'choice_correct')]:
            values = [item.get(flag) for item in assessment['items']]
            if any(type(value) is not bool for value in values) or abs(assessment[metric] - sum(values) / len(values)) > 1e-12:
                raise ValueError('aggregate task metric disagrees with raw outcomes')
    def identities(assessment: dict) -> list[tuple]:
        return [(item['id'], item['prompt'], item['answer'], item['choices'])
                for item in assessment['items']]

    if identities(before) != identities(after) or identities(before) != identities(control):
        raise ValueError('task/control items differ')
    if not before['items'] or before['probe_sha256'] != after['probe_sha256'] or after['probe_sha256'] != control['probe_sha256']:
        raise ValueError('task/control examination identity mismatch')
    if after['first_answer_accuracy'] < plan.min_accuracy:
        reasons.append('unseen_accuracy_below_preregistered_threshold')
    if after['first_answer_accuracy'] - before['first_answer_accuracy'] < plan.min_improvement:
        reasons.append('insufficient_unseen_improvement_over_parent')
    if after['first_answer_accuracy'] - control['first_answer_accuracy'] < plan.min_control_margin:
        reasons.append('insufficient_skill_specific_margin_over_unrelated_control')
    if after['choice_accuracy'] < plan.min_accuracy:
        reasons.append('contrastive_choice_accuracy_below_threshold')
    return {'schema': 'mentra-academy-qualification-v1', 'plan_sha256': plan.sha256,
            'passed': not reasons, 'reasons': reasons,
            'criteria': {'min_accuracy': plan.min_accuracy, 'min_improvement': plan.min_improvement,
                         'min_control_margin': plan.min_control_margin},
            'before_accuracy': before['first_answer_accuracy'], 'after_accuracy': after['first_answer_accuracy'],
            'control_accuracy': control['first_answer_accuracy'], 'choice_accuracy': after['choice_accuracy'],
            'scope': 'one preregistered public diagnostic; not sealed or general-language qualification'}
