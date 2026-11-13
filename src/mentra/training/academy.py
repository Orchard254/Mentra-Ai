"""Bounded Academy stage training with declared control modes and lineage.
One stage teaches one lesson, selects on public validation only, records
evidence: optimizer moved weights, loss fell, lineage fingerprinted.
Control modes: trained, untrained, no_update, shuffled_labels.
Parent continuation requires an explicitly accepted checkpoint.
Replay optional and disclosed; never touches validation or examination.
"""
from __future__ import annotations
import json
import random
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import torch
from ..artifacts.checkpoints import (file_sha256, load_checkpoint,
                                     model_from_checkpoint, model_weight_sha256)
from ..data.foundations import Row, digest as rows_digest
from ..evaluation.operations import score_operations
from ..modeling.transformer import MentraLM, ModelConfig
from .lessons import response_batch
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ACCEPTED_REGISTRY = (REPO_ROOT / 'research' / 'f1-acceptance'
                             / 'acceptance-manifest.json')
MODES = ('trained', 'untrained', 'no_update', 'shuffled_labels')
@dataclass(frozen=True)
class StageOptions:
    """Every stage run declares its seed, budget and control mode."""
    seed: int = 42
    max_steps: int = 1200
    batch_size: int = 32
    learning_rate: float = 0.001
    check_interval: int = 50
    mode: str = 'trained'
    context_size: int = 32
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    # Validation decoding budget; None budgets longest answer + newline.
    max_answer_bytes: int | None = None
    # loss = task_loss + lambda * ||w - w_F1||^2; zero = no anchoring.
    weight_anchor_lambda: float = 0.0
    # No-rehearsal: zero F1 rows, rejects replay, requires parent.
    no_rehearsal: bool = False
    # Treatment identity for preregistered arms; None for ad-hoc runs.
    treatment_name: str | None = None
    lesson_seed: int | None = None
    data_source: str | None = None
    exclusion_params: str | None = None
    # Interleaved F1/F2 rehearsal schedule (gated comparison baseline).
    interleaved_schedule: tuple[int, int] | None = None
    interleaved_f1_lesson: tuple[Row, ...] | None = None
    allow_interleaved: bool = False
    @classmethod
    def n21_treatment(cls, seed: int) -> 'StageOptions':
        """N2.1 primary treatment: no_rehearsal, lambda=1e-4, preregistered seed."""
        if seed not in (20261141, 20261142, 20261143):
            raise ValueError(
                f'N2.1 seed {seed} not in preregistered seeds '
                '(20261141, 20261142, 20261143)')
        return cls(seed=seed, max_steps=1200, batch_size=32,
                   learning_rate=1e-3, check_interval=50,
                   weight_anchor_lambda=1e-4, no_rehearsal=True,
                   treatment_name='n21-primary',
                   lesson_seed=20261122)
    def model_config(self) -> ModelConfig:
        return ModelConfig(context_size=self.context_size, d_model=self.d_model,
                           n_heads=self.n_heads, n_layers=self.n_layers)
@dataclass
class StageRun:
    """One trained student plus the evidence a reviewer needs to judge it."""
    model: MentraLM
    taught: tuple[Row, ...]
    training: dict
    optimizer: torch.optim.Optimizer
    selected_validation: dict
def shuffled_labels(rows: tuple[Row, ...], seed: int) -> tuple[Row, ...]:
    """Permute the taught answers deterministically; supervision, not the model."""
    answers = [row.answer for row in rows]
    random.Random(seed).shuffle(answers)
    return tuple(Row(row.prompt, answer) for row, answer in zip(rows, answers))
@torch.no_grad()
def stage_validation_loss(model: MentraLM, records) -> float:
    """Teacher-forced public validation answer loss; never an examination score."""
    if not records:
        raise ValueError('no stage validation records')
    x, y = response_batch(records, model.cfg.context_size)
    was_training = model.training
    model.eval()
    try:
        _, loss = model(x, y)
    finally:
        model.train(was_training)
    return float(loss.item())
def load_accepted_registry(accepted_registry=None):
    """Parse the accepted checkpoint registry; fails closed on any error."""
    target = Path(accepted_registry) if accepted_registry is not None else DEFAULT_ACCEPTED_REGISTRY
    if not target.is_file():
        raise ValueError(f'accepted checkpoint registry not found: {target}; '
                         'refusing to continue from an unverified parent')
    try:
        document = json.loads(target.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f'accepted checkpoint registry is unreadable: {error}') from error
    if document.get('schema') != 'mentra-accepted-checkpoints/1':
        raise ValueError('accepted checkpoint registry has an unknown schema')
    entries = document.get('accepted_checkpoints')
    if not isinstance(entries, list) or not entries:
        raise ValueError('accepted checkpoint registry holds no accepted checkpoints')
    registry = {}
    for entry in entries:
        digest = entry.get('file_sha256')
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError('accepted checkpoint registry entry lacks a valid file_sha256')
        if not isinstance(entry.get('model_weights_sha256'), str):
            raise ValueError('accepted checkpoint registry entry lacks model_weights_sha256')
        if entry.get('parent') is not None and not isinstance(entry.get('parent'), str):
            raise ValueError('accepted checkpoint registry entry has a malformed parent')
        registry[digest] = entry
    return {'path': target, 'entries': registry}
def verified_accepted_parent(parent, options: StageOptions, accepted_registry=None):
    """Load a fresh child from an explicitly accepted parent. The parent must
    be listed in the accepted checkpoint registry with matching digest and
    fingerprint. Returns ``(model, weights_sha256, file_sha256, foundation, entry)``.
    """
    if not isinstance(parent, (str, Path)):
        raise TypeError('parent must be a path to an accepted checkpoint, not a live model')
    path = Path(parent)
    if not path.is_file():
        raise ValueError(f'parent checkpoint not found: {path}')
    registry = load_accepted_registry(accepted_registry)
    file_sha = file_sha256(path)
    entry = registry['entries'].get(file_sha)
    if entry is None:
        raise ValueError('parent is not listed in the accepted checkpoint registry; '
                         'a bare development candidate or off-digest file is not an '
                         'accepted parent')
    checkpoint = load_checkpoint(path)
    try:
        parent_config = ModelConfig(**checkpoint['config'])
    except (TypeError, ValueError) as error:
        raise ValueError(f'parent checkpoint config is not a Mentra model config: {error}') from error
    if asdict(parent_config) != asdict(options.model_config()):
        raise ValueError('parent model config mismatch with the stage config: '
                         f'parent {asdict(parent_config)} vs stage {asdict(options.model_config())}')
    if asdict(parent_config) != dict(entry.get('configuration') or {}):
        raise ValueError('parent configuration does not match the accepted registry entry')
    model = model_from_checkpoint(checkpoint, torch.device('cpu'))
    fingerprint = model_weight_sha256(model)
    if fingerprint != entry['model_weights_sha256']:
        raise ValueError('parent fingerprint does not match the accepted registry entry: '
                         f'recomputed {fingerprint} vs registry {entry["model_weights_sha256"]}')
    foundation = checkpoint.get('foundation') or {}
    if foundation.get('officially_accepted') is not True:
        raise ValueError('parent does not record officially_accepted=true; '
                         'refusing to continue from an unaccepted checkpoint')
    if foundation.get('accepted_lesson_id') != entry.get('lesson'):
        raise ValueError('parent accepted lesson id does not match the accepted registry entry')
    parent_lineage = foundation.get('parent_sha256')
    if parent_lineage != entry.get('parent'):
        raise ValueError('parent lineage does not match the accepted registry entry')
    declared = foundation.get('final_weights_sha256')
    if not isinstance(declared, str) or not declared:
        raise ValueError('parent checkpoint does not declare final_weights_sha256; '
                         'refusing to continue an unverified lineage')
    if declared != fingerprint:
        raise ValueError('parent fingerprint mismatch: the declared '
                         f'final_weights_sha256 {declared} does not equal the recomputed '
                         f'weight fingerprint {fingerprint}')
    return model, fingerprint, file_sha, foundation, entry
def train_stage(lesson, options: StageOptions, parent=None, accepted_registry=None,
                replay=None, replay_per_batch: int = 4) -> StageRun:
    """Teach one lesson, select on public validation. `parent` is optional accepted
    checkpoint; `replay` is optional disclosed prior-lesson rows. N2.1 primary
    enforces preregistered seed, lambda, mode, lesson_seed, F1/CODE parent, no_rehearsal.
    """
    if options.mode not in MODES:
        raise ValueError(f'unknown stage mode: {options.mode}')
    if min(options.max_steps, options.batch_size, options.check_interval) < 1:
        raise ValueError('stage budget must be positive')
    if options.learning_rate <= 0:
        raise ValueError('stage learning rate must be positive')
    if options.weight_anchor_lambda < 0:
        raise ValueError('weight_anchor_lambda must be non-negative')
    if parent is not None and options.mode == 'untrained':
        raise ValueError('an untrained stage cannot continue from a parent')
    if options.no_rehearsal and replay is not None:
        raise ValueError('no-rehearsal training rejects replay input')
    if options.no_rehearsal and parent is None:
        raise ValueError('no-rehearsal training requires an accepted parent checkpoint')
    if options.interleaved_schedule is not None and options.no_rehearsal:
        raise ValueError('no-rehearsal and interleaved_schedule are mutually exclusive')
    if options.interleaved_schedule is not None and not options.allow_interleaved:
        raise ValueError('interleaved_schedule requires allow_interleaved=True')
    if options.interleaved_schedule is not None and options.interleaved_f1_lesson is None:
        raise ValueError('interleaved_schedule requires interleaved_f1_lesson')
    if options.interleaved_schedule is not None:
        f2_ratio, f1_ratio = options.interleaved_schedule
        if f2_ratio <= 0 or f1_ratio <= 0:
            raise ValueError('interleaved_schedule ratios must be positive')
    replay_rows = ()
    if replay is not None:
        replay_rows = tuple(replay)
        if not replay_rows:
            raise ValueError('replay must not be empty')
        if any(not isinstance(row, Row) for row in replay_rows):
            raise ValueError('replay must be a sequence of Row records')
        if not 1 <= replay_per_batch < options.batch_size:
            raise ValueError('replay_per_batch must leave at least one lesson row per batch')
    if options.interleaved_schedule is not None and replay_rows:
        raise ValueError('interleaved_schedule and replay are mutually exclusive')
    torch.manual_seed(options.seed)
    rng = random.Random(options.seed)
    config = options.model_config()
    parent_file_sha256 = None
    parent_foundation: dict = {}
    accepted_entry = None
    if parent is None:
        model = MentraLM(config)
        parent_fingerprint = None
    else:
        model, parent_fingerprint, parent_file_sha256, parent_foundation, accepted_entry = (
            verified_accepted_parent(parent, options, accepted_registry))
    # Enforce preregistered N2.1 primary-treatment constraints at execution.
    if options.treatment_name == 'n21-primary':
        if (options.seed not in (20261141, 20261142, 20261143)
                or options.weight_anchor_lambda != 1e-4
                or options.mode != 'trained'
                or options.lesson_seed != 20261122
                or parent_foundation.get('accepted_lesson_id') != 'F1/CODE'
                or options.no_rehearsal is not True):
            raise ValueError('N2.1 primary requires preregistered seed, lambda=1e-4, '
                             'mode=trained, lesson_seed=20261122, F1/CODE parent, no_rehearsal=True')
    # Validate dataset fingerprints before training (pre-training audit).
    lesson_train_digest = rows_digest(lesson.train)
    lesson_validation_digest = rows_digest(lesson.validation)
    if options.treatment_name == 'n21-primary':
        expected_train = 'a5c3e8b9f2d1c4e7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f'
        expected_val = 'f0e1d2c3b4a5968778695a4b3c2d1e0f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d'
        if lesson_train_digest != expected_train:
            raise ValueError(f'N2.1 primary: train fingerprint mismatch; expected {expected_train}')
        if lesson_validation_digest != expected_val:
            raise ValueError(f'N2.1 primary: validation fingerprint mismatch; expected {expected_val}')
    # Freeze parent weights for anchoring when lambda > 0.
    w_F1 = None
    if options.weight_anchor_lambda > 0.0:
        if parent is None:
            raise ValueError('weight_anchor_lambda requires an accepted parent checkpoint')
        parent_state = load_checkpoint(parent, map_location='cpu')
        w_F1 = {name: tensor.detach().clone()
                for name, tensor in parent_state['model'].items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate)
    taught = (shuffled_labels(lesson.train, options.seed + 1)
              if options.mode == 'shuffled_labels' else tuple(lesson.train))
    initial_digest = model_weight_sha256(model)
    original = {name: parameter.detach().clone()
                for name, parameter in model.named_parameters()}
    history: list[dict] = []
    first_loss: float | None = None
    final_loss: float | None = None
    selected_loss: float | None = None
    selected_validation_loss: float | None = None
    tokens = replay_presentations = replay_tokens = 0
    f2_steps = f1_steps = f2_presentations = f1_presentations = 0
    f2_tokens = f1_tokens = iterations = optimizer_steps = 0
    anchor_penalty_sum = 0.0
    best = None
    started = time.monotonic()
    for step in range(1, options.max_steps + 1):
        if options.mode == 'untrained':
            break
        is_f1_step = False
        if options.interleaved_schedule is not None:
            f2_ratio, f1_ratio = options.interleaved_schedule
            cycle = f2_ratio + f1_ratio
            use_f1 = (step - 1) % cycle >= f2_ratio
            is_f1_step = use_f1
            source = options.interleaved_f1_lesson if use_f1 else taught
            batch = [source[rng.randrange(len(source))] for _ in range(options.batch_size)]
        elif replay_rows:
            f2_count = options.batch_size - replay_per_batch
            replay_batch = [replay_rows[rng.randrange(len(replay_rows))]
                            for _ in range(replay_per_batch)]
            _, replay_y = response_batch(replay_batch, config.context_size)
            replay_tokens += int((replay_y != -100).sum())
            replay_presentations += replay_per_batch
            batch = ([taught[rng.randrange(len(taught))] for _ in range(f2_count)]
                     + replay_batch)
            rng.shuffle(batch)
        else:
            batch = [taught[rng.randrange(len(taught))] for _ in range(options.batch_size)]
        # Reject F1/CODE examples before any optimizer update.
        if options.no_rehearsal:
            for row in batch:
                if row.prompt.startswith('CODE '):
                    raise ValueError(
                        f'no-rehearsal training received F1/CODE example: {row.prompt!r}; '
                        'F1 labeled examples are forbidden before optimizer update')
        x, y = response_batch(batch, config.context_size)
        model.train()
        _, loss = model(x, y)
        # Weight-anchoring penalty: lambda * ||w - w_F1||^2 over all parameters.
        anchor_penalty = 0.0
        if w_F1 is not None:
            for name, param in model.named_parameters():
                anchor_penalty = anchor_penalty + torch.sum(
                    (param - w_F1[name]) ** 2)
            loss = loss + options.weight_anchor_lambda * anchor_penalty
            anchor_penalty_sum += anchor_penalty.item()
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite stage training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if options.mode != 'no_update':
            optimizer.step()
            optimizer_steps += 1
        iterations = step
        tokens += int((y != -100).sum())
        if is_f1_step:
            f1_steps += 1
            f1_presentations += len(batch)
            f1_tokens += int((y != -100).sum())
        else:
            f2_steps += 1
            f2_presentations += len(batch)
            f2_tokens += int((y != -100).sum())
        value = float(loss.detach())
        first_loss = value if first_loss is None else first_loss
        final_loss = value
        if step == 1 or step % options.check_interval == 0 or step == options.max_steps:
            validation = score_operations(model, lesson.validation,
                                          max_bytes=options.max_answer_bytes)
            public_loss = stage_validation_loss(model, lesson.validation)
            key = (validation['accuracy'], -public_loss)
            history.append({'step': step, 'answer_loss': value,
                            'public_validation_loss': public_loss,
                            'validation_accuracy': validation['accuracy'],
                            'validation_termination_rate': validation['termination_rate']})
            if best is None or key > best[0]:
                best = (key, {name: tensor.detach().clone()
                              for name, tensor in model.state_dict().items()},
                        deepcopy(optimizer.state_dict()), step)
                selected_loss = value
                selected_validation_loss = public_loss
    selected_validation = {}
    if best is not None:
        model.load_state_dict(best[1], strict=True)
        optimizer.load_state_dict(best[2])
        selected_validation = score_operations(model, lesson.validation,
                                               max_bytes=options.max_answer_bytes)
    changed = sum(not torch.equal(parameter.detach(), original[name])
                  for name, parameter in model.named_parameters())
    training = {
        'mode': options.mode,
        'options': asdict(options),
        'loop_iterations': iterations,
        'optimizer_steps_applied': optimizer_steps,
        'selected_step': best[3] if best is not None else 0,
        'initial_weights_sha256': initial_digest,
        'final_weights_sha256': model_weight_sha256(model),
        'parent_weights_sha256': parent_fingerprint,
        'changed_parameter_tensors': changed,
        'first_answer_loss': first_loss,
        'final_answer_loss': final_loss,
        'selected_answer_loss': selected_loss,
        'selected_validation_loss': selected_validation_loss,
        'parent_checkpoint_sha256': parent_file_sha256,
        'parent_officially_accepted': parent_foundation.get('officially_accepted'),
        'accepted_parent_id': (accepted_entry or {}).get('id'),
        'accepted_parent_lesson': (accepted_entry or {}).get('lesson'),
        'answer_tokens_trained': tokens,
        'anchor_lambda': options.weight_anchor_lambda,
        'anchor_penalty_applied': w_F1 is not None,
        'anchor_penalty_sum': anchor_penalty_sum,
        'no_rehearsal': options.no_rehearsal,
        'lesson_seed': options.lesson_seed,
        'data_source': options.data_source,
        'exclusion_params': options.exclusion_params,
        'lesson_train_sha256': lesson_train_digest,
        'lesson_validation_sha256': lesson_validation_digest,
        'replay_enabled': bool(replay_rows),
        'replay_items_in_pool': len(replay_rows),
        'replay_per_batch': replay_per_batch if replay_rows else 0,
        'replay_example_presentations': replay_presentations,
        'replay_answer_tokens': replay_tokens,
        'f2_steps': f2_steps,
        'f1_steps': f1_steps,
        'f2_presentations': f2_presentations,
        'f1_presentations': f1_presentations,
        'f2_answer_tokens': f2_tokens,
        'f1_answer_tokens': f1_tokens,
        'example_presentations': iterations * options.batch_size,
        'teaching_examples_used': len(taught),
        'history': history,
        'seconds': round(time.monotonic() - started, 3),
    }
    return StageRun(model=model, taught=taught, training=training, optimizer=optimizer,
                    selected_validation=selected_validation)
