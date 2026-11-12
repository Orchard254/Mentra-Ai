"""Bounded readiness-probe training with declared diagnostic controls.

The readiness probe trains the native student on one small lesson so the
harness can be judged before any relationship lesson is attempted. Besides the
ordinary run it can inject one declared training fault, because a harness that
cannot report a failed run cannot be trusted to report a successful one:

``trained``
    Ordinary supervised training on the verified teaching answers.
``untrained``
    No optimizer step at all; the freshly initialized student is scored.
``no_update``
    Gradients are computed but the optimizer step is never applied, so the
    weights cannot change and the count of applied optimizer steps stays at
    zero.
``shuffled_labels``
    The taught answers are permuted, so the student can memorise wrong answers
    and still fail the held-out examination.

The held-out examination is never scored here. Only the caller opens it, once,
after training has finished.
"""
from __future__ import annotations

import random
import time
from copy import deepcopy
from dataclasses import asdict, dataclass

import torch

from ..artifacts.checkpoints import model_weight_sha256
from ..data.foundations import Row
from ..evaluation.operations import score_operations
from ..modeling.transformer import MentraLM, ModelConfig
from .lessons import response_batch

MODES = ('trained', 'untrained', 'no_update', 'shuffled_labels')


@dataclass(frozen=True)
class ReadinessOptions:
    """Every readiness run declares its seed, budget and control mode."""

    seed: int = 42
    max_steps: int = 400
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
class ReadinessRun:
    """One trained student plus the evidence a reviewer needs to judge it."""

    model: MentraLM
    taught: tuple[Row, ...]
    training: dict
    optimizer: torch.optim.Optimizer


def shuffled_labels(rows: tuple[Row, ...], seed: int) -> tuple[Row, ...]:
    """Permute the taught answers deterministically; supervision, not the model."""
    answers = [row.answer for row in rows]
    random.Random(seed).shuffle(answers)
    return tuple(Row(row.prompt, answer) for row, answer in zip(rows, answers))


@torch.no_grad()
def readiness_validation_loss(model: MentraLM, records) -> float:
    """Teacher-forced public validation answer loss; never an examination score."""
    if not records:
        raise ValueError('no readiness validation records')
    x, y = response_batch(records, model.cfg.context_size)
    was_training = model.training
    model.eval()
    try:
        _, loss = model(x, y)
    finally:
        model.train(was_training)
    return float(loss.item())


def train_readiness(lesson, options: ReadinessOptions) -> ReadinessRun:
    """Teach the readiness lesson to a fresh native student and score public data."""
    if options.mode not in MODES:
        raise ValueError(f'unknown readiness mode: {options.mode}')
    if min(options.max_steps, options.batch_size, options.check_interval) < 1:
        raise ValueError('readiness budget must be positive')
    if options.learning_rate <= 0:
        raise ValueError('readiness learning rate must be positive')
    # The native student is seeded here so a run is reproducible from its seed.
    torch.manual_seed(options.seed)
    rng = random.Random(options.seed)
    config = options.model_config()
    model = MentraLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate)
    taught = (shuffled_labels(lesson.train, options.seed + 1)
              if options.mode == 'shuffled_labels' else tuple(lesson.train))
    initial_digest = model_weight_sha256(model)
    original = {name: parameter.detach().clone()
                for name, parameter in model.named_parameters()}
    history: list[dict] = []
    first_loss: float | None = None
    final_loss: float | None = None
    tokens = 0
    iterations = 0
    optimizer_steps = 0
    selected_loss: float | None = None
    best: tuple[tuple[float, float], dict, dict, int] | None = None
    started = time.monotonic()
    for step in range(1, options.max_steps + 1):
        if options.mode == 'untrained':
            break
        batch = [taught[rng.randrange(len(taught))] for _ in range(options.batch_size)]
        x, y = response_batch(batch, config.context_size)
        model.train()
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite readiness training loss')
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
            history.append({'step': step, 'answer_loss': value,
                            'validation_accuracy': validation['accuracy'],
                            'validation_termination_rate': validation['termination_rate']})
            key = (validation['accuracy'], -value)
            if best is None or key > best[0]:
                # Keep the optimizer state that belongs to the selected weights.
                best = (key, {name: tensor.detach().clone()
                              for name, tensor in model.state_dict().items()},
                        deepcopy(optimizer.state_dict()), step)
                selected_loss = value
    if best is not None:
        model.load_state_dict(best[1], strict=True)
        optimizer.load_state_dict(best[2])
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
        'changed_parameter_tensors': changed,
        'first_answer_loss': first_loss,
        'final_answer_loss': final_loss,
        'selected_answer_loss': selected_loss,
        'answer_tokens_trained': tokens,
        'example_presentations': iterations * options.batch_size,
        'teaching_examples_used': len(taught),
        'history': history,
        'seconds': round(time.monotonic() - started, 3),
    }
    return ReadinessRun(model=model, taught=taught, training=training, optimizer=optimizer)
