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
    identities = lambda r: [(x['id'], x['prompt'], x['answer'], x['choices']) for x in r['items']]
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


@dataclass(frozen=True)
class Stage:
    """One ordered, arbitrarily named stage; budgets count optimizer updates or data epochs."""
    name: str
    data_paths: tuple[str, ...]
    steps: int | None = None
    epochs: float | None = None
    replay_fraction: float = 0.
    replay_from: tuple[str, ...] = ()
    gate: dict | None = None
    optimizer_reset: bool = True
    learning_rate_scale: float = 1.

    def __post_init__(self):
        if (not isinstance(self.name,str) or not self.name.strip() or self.name in {'.','..'} or
            any(c in self.name for c in '/\\\0') or any(ord(c)<32 for c in self.name)):
            raise ValueError('stage name must be a nonempty safe filename component')
        if not self.data_paths or any(not isinstance(p,str) or not p.strip() for p in self.data_paths):
            raise ValueError('stage requires data_paths')
        if (self.steps is None) == (self.epochs is None): raise ValueError('specify exactly one of steps or epochs')
        if self.steps is not None and (type(self.steps) is not int or self.steps < 1):
            raise ValueError('steps must be a positive integer')
        if self.epochs is not None and (not math.isfinite(self.epochs) or self.epochs <= 0):
            raise ValueError('epochs must be positive and finite')
        if not math.isfinite(self.replay_fraction) or not 0 <= self.replay_fraction <= 1:
            raise ValueError('replay_fraction must be between zero and one')
        if not math.isfinite(self.learning_rate_scale) or self.learning_rate_scale <= 0:
            raise ValueError('learning_rate_scale must be positive and finite')
        if type(self.optimizer_reset) is not bool: raise ValueError('optimizer_reset must be true or false')
        gate = self.gate or {}
        if set(gate)-{'max_heldout_loss','target_perplexity','max_retention_regression'}:
            raise ValueError('unknown stage gate setting')
        limits = [key for key in ('max_heldout_loss','target_perplexity') if key in gate]
        if len(limits)!=1: raise ValueError('gate needs max_heldout_loss OR target_perplexity')
        value=gate[limits[0]]
        if not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError('invalid heldout gate threshold')
        if limits[0]=='target_perplexity' and value<1: raise ValueError('perplexity target must be >=1')
        retention=gate.get('max_retention_regression',{})
        values=retention.values() if isinstance(retention,dict) else [retention]
        if any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in values):
            raise ValueError('retention regression thresholds must be nonnegative finite losses')


@dataclass(frozen=True)
class Curriculum:
    """User configuration is the sole active stage registry; legacy labels are only defaults."""
    path: Path
    stages: tuple[Stage, ...]
    raw: dict

    @classmethod
    def load(cls, path):
        from ..modeling.language import LanguageConfig
        from ..training.language import LanguageOptions
        path=Path(path).resolve()
        raw=json.loads(path.read_text(encoding='utf-8'))
        allowed={'version','experiment','model','training','tokenizer','heldout_fraction','split_seed',
                 'stages','sample_prompts','generation_tokens','checkpoint_every','probes'}
        if not isinstance(raw,dict) or set(raw)-allowed: raise ValueError('unknown curriculum setting')
        if raw.get('version',1)!=1: raise ValueError('unsupported curriculum version')
        if type(raw.get('experiment',False)) is not bool: raise ValueError('experiment must be boolean')
        if not 0 < raw.get('heldout_fraction',.1) < 1: raise ValueError('heldout_fraction must lie between zero and one')
        if type(raw.get('split_seed',42)) is not int: raise ValueError('split_seed must be an integer')
        items=raw.get('stages',[])
        if not items: raise ValueError('curriculum needs stages')
        fields=set(Stage.__dataclass_fields__)
        stages=[];seen=set()
        for obj in items:
            if not isinstance(obj,dict) or set(obj)-fields: raise ValueError('unknown stage setting')
            stage=Stage(**{**obj,'data_paths':tuple(obj.get('data_paths',())),
                           'replay_from':tuple(obj.get('replay_from',()))})
            if stage.name in seen: raise ValueError('duplicate stage name')
            if len(set(stage.replay_from))!=len(stage.replay_from) or not set(stage.replay_from)<=seen:
                raise ValueError('replay_from must name unique earlier stages; order is strict')
            if stage.replay_fraction and not stage.replay_from: raise ValueError('positive replay needs earlier sources')
            retention=(stage.gate or {}).get('max_retention_regression',{})
            if isinstance(retention,dict) and not set(retention)<=seen:
                raise ValueError('retention gate references a non-earlier stage')
            stages.append(stage);seen.add(stage.name)
        for key in ('checkpoint_every','generation_tokens'):
            value=raw.get(key,10 if key=='checkpoint_every' else 40)
            if type(value) is not int or value<1: raise ValueError(key+' must be a positive integer')
        if not isinstance(raw.get('sample_prompts',['A']),list) or any(not isinstance(p,str) for p in raw.get('sample_prompts',[])):
            raise ValueError('sample_prompts must be strings')
        cfg=raw.get('model',{})
        if not isinstance(cfg,dict): raise TypeError('model must be an object')
        config=LanguageConfig(**({**cfg,'profile':'experiment'} if raw.get('experiment') else cfg))
        training=raw.get('training',{})
        if not isinstance(training,dict) or set(training)-{'learning_rate','betas','weight_decay','batch_size',
            'gradient_accumulation','sequence_length','seed','max_runtime_seconds','device','precision',
            'epsilon','clip_norm','warmup_fraction','final_lr_ratio'}:
            raise ValueError('unknown training setting')
        options=LanguageOptions(experiment=raw.get('experiment',False),profile=config.profile,
                                model=cfg if raw.get('experiment') else None,**training)
        if options.sequence_length>config.context_size: raise ValueError('sequence length exceeds model context')
        tokenizer=raw.get('tokenizer',{})
        if not isinstance(tokenizer,dict) or set(tokenizer)-{'vocab_size'}: raise ValueError('unknown tokenizer setting')
        vocab=tokenizer.get('vocab_size',config.vocab_size)
        if type(vocab) is not int or not 260<=vocab<=config.vocab_size:
            raise ValueError('tokenizer vocab_size must be >=260 and <= model vocab_size')
        return cls(path,tuple(stages),raw)

    @property
    def sha256(self):
        return digest(self.raw)

    def options(self, stage, steps, *, seed=None, device=None):
        from ..training.language import LanguageOptions
        settings=dict(self.raw.get('training',{}))
        if seed is not None: settings['seed']=seed
        if device is not None: settings['device']=device
        return LanguageOptions(experiment=self.raw.get('experiment',False),
            profile=self.raw.get('model',{}).get('profile','target'),
            model=self.raw.get('model') if self.raw.get('experiment') else None,
            total_steps=steps,eval_every=self.raw.get('checkpoint_every',10),lesson_id='V2/staged/'+stage.name,**settings)

    def resolve(self, path):
        return (self.path.parent/Path(path)).resolve()
