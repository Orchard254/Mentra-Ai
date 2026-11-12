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
Parent continuation is restricted to **explicitly accepted** checkpoints: the
parent is a **checkpoint path**, loaded fresh from verified trusted weights -
never an in-memory model object - and it must be listed in the accepted
checkpoint registry (``research/f1-acceptance/acceptance-manifest.json``) with
the file digest recorded there, record ``officially_accepted: true``, carry a
declared ``final_weights_sha256`` matching both the recomputed weight
fingerprint and the registry entry, and present an equal recorded config.
A bare development candidate, an off-digest file or a mismatched fingerprint
fails before any optimizer step, leaving the parent checkpoint byte-for-byte
untouched.
Replay of prior-lesson verified rows is optional and **disclosed**: the
``replay`` argument carries the prior rows and ``replay_per_batch`` fixes how
many share every optimizer batch (the F2 contract uses 4 of 32, i.e. 12.5%).
Replay presentations and replay answer tokens are counted exactly in the
training record. Replay never touches validation or examination scoring and
never weakens the parent checks; with no ``replay`` the sampling path is
byte-for-byte the pre-replay path.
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
from ..data.foundations import Row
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
    # Decoding budget for validation scoring, including the terminating
    # newline. ``None`` budgets the longest expected validation answer plus
    # its newline (lesson-aware); an explicit budget smaller than that fails
    # closed inside score_operations. Copying 6 symbols + newline needs 7.
    max_answer_bytes: int | None = None
    # Weight-anchoring regularization coefficient. When > 0 and a parent is
    # provided, the loss becomes task_loss + lambda * ||w - w_F1||^2, where
    # w_F1 are the accepted parent weights frozen at the start of training.
    # Zero (default) means no anchoring - ordinary supervised training.
    weight_anchor_lambda: float = 0.0
    # No-rehearsal treatment flag. When True, training presents zero F1/CODE
    # labeled rows, rejects any replay input, and requires an accepted parent
    # checkpoint. This is the N2.1 primary treatment configuration; it fails
    # closed before any optimizer update if an F1 example would enter a batch.
    no_rehearsal: bool = False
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
    """Parse the accepted checkpoint registry; fails closed.
    `accepted_registry` is an explicit path to the manifest, or ``None`` for
    the committed default (``research/f1-acceptance/acceptance-manifest.json``).
    A missing, unreadable or malformed registry is an error: without it, no
    parent can be verified as accepted and continuation must refuse.
    """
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
    """Load a fresh, independent child from an explicitly accepted parent.
    `parent` must be a path to a checkpoint that is **listed in the accepted
    checkpoint registry** with the exact file digest recorded there, records
    ``officially_accepted: true``, carries a declared ``final_weights_sha256``
    matching both the recomputed weight fingerprint and the registry entry,
    presents an equal recorded config, and whose declared lineage parent
    matches the registry entry. A live model object, a bare development
    candidate, an off-digest file or a mismatched fingerprint fails before a
    single optimizer step runs, so a rejected or malformed parent can never
    be mutated by the stage.
    Returns ``(model, weights_sha256, file_sha256, foundation, entry)``.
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
    """Teach one lesson to the native student and select on public validation.
    `parent` is an optional path to a **checkpoint accepted by the owner** that
    is listed in the accepted checkpoint registry: the stage loads a fresh,
    independent child from the verified accepted parent weights instead of a
    fresh initialization, and the run records the parent fingerprint, file
    digest, acceptance flag and accepted-registry id so the lineage stays
    auditable. A live model object, a bare development candidate or an
    off-registry/off-digest file is rejected. `accepted_registry` overrides
    the committed default registry path (mainly for tests).
    `replay` is an optional sequence of frozen, verified rows of a prior
    lesson, offered to the stage as disclosed replay. Every optimizer batch
    then holds exactly ``options.batch_size - replay_per_batch`` lesson rows
    plus ``replay_per_batch`` replay rows (4 of 32 = 12.5% by default), with
    replay presentations and replay answer tokens counted exactly in the
    training record. Replay rows stay out of ``taught`` (selection and
    replay accounting are separate from the lesson copy), and replay never
    reaches validation or examination scoring. Omitting `replay` leaves the
    sampling path unchanged.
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
        raise ValueError(
            'no-rehearsal training rejects replay input: F1 labeled examples '
            'must never enter the training path')
    if options.no_rehearsal and parent is None:
        raise ValueError(
            'no-rehearsal training requires an accepted parent checkpoint; '
            'refusing to train from a fresh initialization')
    replay_rows = ()
    if replay is not None:
        replay_rows = tuple(replay)
        if not replay_rows:
            raise ValueError('replay must not be empty; omit it to train without replay')
        if any(not isinstance(row, Row) for row in replay_rows):
            raise ValueError('replay must be a sequence of Row records')
        if not 1 <= replay_per_batch < options.batch_size:
            raise ValueError('replay_per_batch must leave at least one lesson row per batch')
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
    # Freeze parent weights for weight anchoring when lambda > 0.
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
    tokens = 0
    replay_presentations = 0
    replay_tokens = 0
    iterations = 0
    optimizer_steps = 0
    anchor_penalty_sum = 0.0
    best = None
    started = time.monotonic()
    for step in range(1, options.max_steps + 1):
        if options.mode == 'untrained':
            break
        if replay_rows:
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
        # No-rehearsal enforcement: reject any batch containing F1/CODE
        # labeled examples before computing loss or applying updates.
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
        'replay_enabled': bool(replay_rows),
        'replay_items_in_pool': len(replay_rows),
        'replay_per_batch': replay_per_batch if replay_rows else 0,
        'replay_example_presentations': replay_presentations,
        'replay_answer_tokens': replay_tokens,
        'example_presentations': iterations * options.batch_size,
        'teaching_examples_used': len(taught),
        'history': history,
        'seconds': round(time.monotonic() - started, 3),
    }
    return StageRun(model=model, taught=taught, training=training, optimizer=optimizer,
                    selected_validation=selected_validation)
