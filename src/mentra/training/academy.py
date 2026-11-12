"""Bounded Academy stage training with declared control modes and lineage.

One stage is one lesson. This module teaches a lesson to the native student,
selects the checkpoint on the **public validation** split, and records enough
evidence for a reviewer to judge the run without trusting the log:

* the optimizer actually moved the weights, and by how much;
* the loss really fell;
* the checkpoint that would be proposed was chosen on validation only, never
  on an examination;
* the parent and child weights are fingerprinted, so a later lesson can
  continue from the accepted child and a reviewer can prove the lineage.

Three declared control modes exist because a harness that cannot report a
failed run cannot be trusted to report a successful one:

``trained``
    Ordinary supervised training on the verified teaching answers.
``untrained``
    No optimizer step at all; the freshly initialized student is scored.
``no_update``
    Gradients are computed but the optimizer step is never applied, so the
    weights cannot change and the count of applied optimizer steps stays zero.
``shuffled_labels``
    The taught answers are permuted, so the student can memorise wrong answers
    and still fail the withheld examination.

The examination split is never read here. Only the caller opens it, once,
after training has finished.

Parent continuation is always verified and independent: the parent is a
**checkpoint path**, loaded fresh from verified trusted weights - never an
in-memory model object - its declared ``final_weights_sha256`` must match the
recomputed weight fingerprint, its recorded config must equal the stage
config, and a rejected or malformed parent fails before any optimizer step,
leaving the parent checkpoint byte-for-byte untouched.
"""
from __future__ import annotations

import random
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ..artifacts.checkpoints import (file_sha256, load_checkpoint,
                                     model_from_checkpoint, model_weight_sha256)
from ..data.foundations import Row
from ..evaluation.operations import score_operations
from ..modeling.transformer import MentraLM, ModelConfig
from .lessons import response_batch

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


def verified_child_from_parent(parent, options: StageOptions):
    """Load a fresh, independent child student from a verified parent checkpoint.

    `parent` must be a path to a checkpoint written by this project. The load
    is schema- and weights-limited (`load_checkpoint`), the recorded config
    must equal the stage config, and the checkpoint must declare a
    `final_weights_sha256` that matches the recomputed weight fingerprint.
    Any mismatch fails closed before a single optimizer step runs, so a
    rejected or malformed parent can never be mutated by the stage.
    Returns ``(model, weights_sha256, file_sha256, foundation_metadata)``.
    """
    if not isinstance(parent, (str, Path)):
        raise TypeError('parent must be a path to a verified checkpoint, not a live model')
    path = Path(parent)
    if not path.is_file():
        raise ValueError(f'parent checkpoint not found: {path}')
    file_sha = file_sha256(path)
    checkpoint = load_checkpoint(path)
    try:
        parent_config = ModelConfig(**checkpoint['config'])
    except (TypeError, ValueError) as error:
        raise ValueError(f'parent checkpoint config is not a Mentra model config: {error}') from error
    if asdict(parent_config) != asdict(options.model_config()):
        raise ValueError('parent model config mismatch with the stage config: '
                         f'parent {asdict(parent_config)} vs stage {asdict(options.model_config())}')
    model = model_from_checkpoint(checkpoint, torch.device('cpu'))
    fingerprint = model_weight_sha256(model)
    foundation = checkpoint.get('foundation') or {}
    declared = foundation.get('final_weights_sha256')
    if not isinstance(declared, str) or not declared:
        raise ValueError('parent checkpoint does not declare final_weights_sha256; '
                         'refusing to continue an unverified lineage')
    if declared != fingerprint:
        raise ValueError('parent fingerprint mismatch: the declared '
                         f'final_weights_sha256 {declared} does not equal the recomputed '
                         f'weight fingerprint {fingerprint}')
    return model, fingerprint, file_sha, foundation


def train_stage(lesson, options: StageOptions, parent=None) -> StageRun:
    """Teach one lesson to the native student and select on public validation.

    `parent` is an optional path to a checkpoint written by this project: the
    stage loads a fresh, independent child from the verified parent weights
    (fingerprint and config checked) instead of a fresh initialization, and
    the run records the parent fingerprint, file digest and acceptance flag so
    the lineage stays auditable. A live model object is rejected.
    """
    if options.mode not in MODES:
        raise ValueError(f'unknown stage mode: {options.mode}')
    if min(options.max_steps, options.batch_size, options.check_interval) < 1:
        raise ValueError('stage budget must be positive')
    if options.learning_rate <= 0:
        raise ValueError('stage learning rate must be positive')
    if parent is not None and options.mode == 'untrained':
        raise ValueError('an untrained stage cannot continue from a parent')
    torch.manual_seed(options.seed)
    rng = random.Random(options.seed)
    config = options.model_config()
    parent_file_sha256 = None
    parent_foundation: dict = {}
    if parent is None:
        model = MentraLM(config)
        parent_fingerprint = None
    else:
        model, parent_fingerprint, parent_file_sha256, parent_foundation = (
            verified_child_from_parent(parent, options))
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
    tokens = 0
    iterations = 0
    optimizer_steps = 0
    best = None
    started = time.monotonic()
    for step in range(1, options.max_steps + 1):
        if options.mode == 'untrained':
            break
        batch = [taught[rng.randrange(len(taught))] for _ in range(options.batch_size)]
        x, y = response_batch(batch, config.context_size)
        model.train()
        _, loss = model(x, y)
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
        value = float(loss.detach())
        first_loss = value if first_loss is None else first_loss
        final_loss = value
        if step == 1 or step % options.check_interval == 0 or step == options.max_steps:
            validation = score_operations(model, lesson.validation)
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
        selected_validation = score_operations(model, lesson.validation)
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
        'answer_tokens_trained': tokens,
        'example_presentations': iterations * options.batch_size,
        'teaching_examples_used': len(taught),
        'history': history,
        'seconds': round(time.monotonic() - started, 3),
    }
    return StageRun(model=model, taught=taught, training=training, optimizer=optimizer,
                    selected_validation=selected_validation)
