"""Native V2 next-token gradients and strict same-run recovery."""
from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..artifacts.language import SCHEMA, atomic_json, load, restore_model, save, weights_digest
from ..data.documents import (
    STAGES, answer_windows, sample_complete_rows, sample_rows, sample_tokens, select, source_digest, windows,
)
from ..evaluation.language import next_token_metrics
from ..infrastructure.hardware import probe
from ..modeling.language import LanguageConfig, LanguageModel
from ..tokenization.bpe import ByteBPE
from .runtime import _attention_context, _autocast, _optimizer_to_device, preflight_t4


def _lesson_batch_loss(logits: torch.Tensor, targets: torch.Tensor,
                      phase_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Use ordinary CE for documents and equal six-phase CE for reasoning rows."""
    if phase_ids is None:
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=0)
    if phase_ids.shape != targets.shape:
        raise ValueError("phase-label tensor must match target tensor")
    per_row = []
    for row in range(targets.shape[0]):
        supervised = targets[row] != 0
        labels = phase_ids[row]
        if bool((labels >= 0).any()):
            phase_losses = []
            for phase in range(6):
                mask = (labels == phase) & supervised
                if not bool(mask.any()):
                    raise ValueError(f"reasoning row {row} has no supervised targets for phase {phase}")
                phase_losses.append(F.cross_entropy(logits[row, mask].float(), targets[row, mask]))
            per_row.append(torch.stack(phase_losses).mean())
        else:
            if not bool(supervised.any()):
                raise ValueError(f"ordinary replay row {row} has no supervised targets")
            per_row.append(F.cross_entropy(logits[row, supervised].float(), targets[row, supervised]))
    return torch.stack(per_row).mean()


@dataclass(frozen=True)
class LanguageOptions:
    total_steps: int = 40
    sequence_length: int = 128
    batch_size: int = 1
    eval_every: int = 10
    max_eval_rows: int | None = 256
    seed: int = 42
    learning_rate: float = 3e-4
    betas: tuple[float, float] = (.9, .95)
    epsilon: float = 1e-8
    weight_decay: float = .1
    clip_norm: float = 1.0
    warmup_fraction: float = .02
    final_lr_ratio: float = .1
    profile: str = 'target'
    stages: tuple[str, ...] = ('letters',)
    lesson_id: str = 'V2/letters-001'
    training_ids: tuple[str, ...] = ()
    max_runtime_seconds: float = 600.0
    allow_new_sources_with_frozen_tokenizer: bool = False
    answer_masked: bool = False
    phase_balanced: bool = False
    development_ids: tuple[str, ...] = ()
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.001
    replay_percent: int = 15

    def __post_init__(self) -> None:
        limit = 128 if self.profile == 'smoke' else 8192 if self.profile == 'student' else 1024
        if self.profile not in {'target', 'smoke', 'foundation', 'student'} or not 2 <= self.sequence_length <= limit:
            raise ValueError('invalid profile/sequence length')
        if min(self.total_steps, self.batch_size, self.eval_every) < 1 or not self.lesson_id:
            raise ValueError('invalid training budget/lesson')
        if self.max_eval_rows is not None and (type(self.max_eval_rows) is not int or self.max_eval_rows < 1):
            raise ValueError('max_eval_rows must be None or a positive integer')
        if not self.stages or any(stage not in STAGES for stage in self.stages):
            raise ValueError('unknown curriculum stage')
        if not math.isfinite(self.max_runtime_seconds) or self.max_runtime_seconds <= 0:
            raise ValueError('finite runtime budget required')
        if type(self.allow_new_sources_with_frozen_tokenizer) is not bool:
            raise ValueError('frozen-tokenizer source policy must be boolean')
        if type(self.answer_masked) is not bool:
            raise ValueError('answer-mask policy must be boolean')
        # The learning rate may be raised for bounded foundation warm-up runs;
        # all other optimizer settings remain on the locked V2 baseline.
        if not 1e-4 <= self.learning_rate <= 3e-3:
            raise ValueError('learning rate outside authorized foundation range')
        if (self.betas, self.epsilon, self.weight_decay, self.clip_norm,
            self.warmup_fraction, self.final_lr_ratio, self.seed) != ((.9, .95), 1e-8, .1, 1., .02, .1, 42):
            raise ValueError('optimizer differs from locked V2 baseline')
        if type(self.early_stopping_patience) is not int or self.early_stopping_patience < 1:
            raise ValueError('early_stopping_patience must be a positive integer')
        if not math.isfinite(self.early_stopping_min_delta) or self.early_stopping_min_delta < 0:
            raise ValueError('early_stopping_min_delta must be a non-negative finite number')
        if type(self.replay_percent) is not int or not (0 <= self.replay_percent <= 50):
            raise ValueError('replay_percent must be an int in [0, 50]')


def engine_fingerprint() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(str(torch.__version__).encode())
    for name in ("training/language.py", "training/runtime.py", "training/continuation.py",
                 "data/documents.py", "data/reasoning.py", "modeling/language.py",
                 "tokenization/bpe.py", "evaluation/language.py"):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def learning_rate(step: int, options: LanguageOptions) -> float:
    warmup = max(1, math.ceil(options.total_steps * options.warmup_fraction))
    if step <= warmup:
        return options.learning_rate * step / warmup
    progress = (step - warmup) / max(1, options.total_steps - warmup)
    return options.learning_rate * (options.final_lr_ratio + (1 - options.final_lr_ratio) *
                                     .5 * (1 + math.cos(math.pi * progress)))


def train(records: list[dict], tokenizer: ByteBPE, output: str | Path, options: LanguageOptions,
          *, resume_from: str | Path | None = None, stop_after: int | None = None,
          _continuation: dict | None = None, _micro_training_ids: tuple[str, ...] | None = None,
          _teacher_update: dict | None = None) -> dict:
    """Train a fixed lesson source scope; optional teacher micro-updates select a verified subset."""
    output = Path(output)
    cfg = (LanguageConfig.smoke() if options.profile == 'smoke' else
           LanguageConfig.foundation() if options.profile == 'foundation' else
           LanguageConfig.student() if options.profile == 'student' else LanguageConfig())
    if cfg.profile == 'target' and tokenizer.vocab_size != 4096:
        raise ValueError('canonical V2 needs the frozen 4096-ID tokenizer')
    training = select(records, 'train', options.stages)
    if options.training_ids:
        training = [d for d in training if d['id'] in options.training_ids]
        if len(training) != len(options.training_ids):
            raise ValueError('missing or duplicated current lesson sources')
    development = select(records, 'development', options.stages)
    if options.development_ids:
        development = [d for d in development if d['id'] in options.development_ids]
        if len(development) != len(options.development_ids):
            raise ValueError('missing or duplicated current lesson development sources')
    if not training or not development:
        raise ValueError('lesson requires both training and development documents')
    training_by_id = {row['id']: row for row in training}
    if _micro_training_ids is None:
        if _teacher_update is not None:
            raise ValueError('teacher update metadata requires a selected micro-training source set')
        micro_training = training
    else:
        if not _micro_training_ids or len(set(_micro_training_ids)) != len(_micro_training_ids):
            raise ValueError('micro-training sources must be non-empty and unique')
        if not set(_micro_training_ids).issubset(training_by_id):
            raise ValueError('micro-training sources must be inside the fixed current TRAIN lesson')
        if not isinstance(_teacher_update, dict):
            raise ValueError('micro-training requires a validated teacher weight-update decision')
        micro_training = [training_by_id[identity] for identity in _micro_training_ids]
    if {d['sha256'] for d in development} & {s[1] for s in tokenizer.sources}:
        raise ValueError('development source leaked into tokenizer fitting')
    # New lessons may contain new text, but only when continuing existing weights.
    tokenizer_receipts = set(tokenizer.sources)
    unseen_train = [d for d in training if (d['id'], d['sha256']) not in tokenizer_receipts]
    if (not _continuation and not resume_from and unseen_train and
            not options.allow_new_sources_with_frozen_tokenizer):
        raise ValueError(
            'initial teaching sources absent from tokenizer fitting receipts; '
            'explicit frozen-tokenizer reuse is required for new TRAIN sources'
        )
    if options.allow_new_sources_with_frozen_tokenizer:
        for document in unseen_train:
            encoded = tokenizer.encode(document['text'])
            if tokenizer.decode(encoded) != document['text']:
                raise ValueError('new TRAIN source does not round-trip through the frozen tokenizer')
    saved = load(resume_from) if resume_from else None
    origin = saved or _continuation or {}
    instructional_updates = [] if _continuation else list(origin.get('instructional_updates', ()))
    if _teacher_update is None and saved and instructional_updates:
        raise ValueError('teacher-guided recovery requires the next recorded teacher update')
    if _teacher_update is not None:
        required = {'sequence', 'action', 'concept_id', 'target_ids', 'source_ids',
                    'source_sha256', 'optimizer_step_start', 'optimizer_step_end'}
        if not required.issubset(_teacher_update):
            raise ValueError('incomplete teacher micro-update provenance')
        targets = _teacher_update['target_ids']
        source_ids = _teacher_update['source_ids']
        hashes = _teacher_update['source_sha256']
        if (type(_teacher_update['sequence']) is not int or
            _teacher_update['sequence'] != len(instructional_updates) + 1 or
            _teacher_update['action'] != 'request_weight_update' or
            not isinstance(_teacher_update['concept_id'], str) or not _teacher_update['concept_id'].strip() or
            not isinstance(targets, (list, tuple)) or not targets or
            any(not isinstance(value, str) or not value.strip() for value in targets) or
            len(set(targets)) != len(targets) or
            not isinstance(source_ids, (list, tuple)) or
            tuple(source_ids) != tuple(_micro_training_ids or ()) or
            not isinstance(hashes, dict) or set(hashes) != set(source_ids) or
            any(hashes[key] != training_by_id[key]['sha256'] for key in source_ids)):
            raise ValueError('invalid teacher update target/source provenance')
    replay_ids = tuple(origin.get('replay_ids', ()))
    retention_ids = tuple(origin.get('retention_ids', ()))
    replay = [d for d in records if d['id'] in replay_ids]
    retention = [d for d in records if d['id'] in retention_ids]
    if len(replay) != len(replay_ids) or len(retention) != len(retention_ids):
        raise ValueError('missing previous-lesson sources')
    if {d['id'] for d in training} & set(replay_ids):
        raise ValueError('new lesson must declare distinct current and replay sources')
    sources = {'replay': source_digest(replay), 'retention': source_digest(retention), 'train': source_digest(training), 'development': source_digest(development),
               'receipts': [(d['id'], d['sha256'], d['split']) for d in training + development + replay + retention]}
    protocol = asdict(options)
    if _continuation and resume_from:
        raise ValueError('recovery and new lesson are separate operations')
    if saved:
        if saved.get('engine_fingerprint') != engine_fingerprint():
            raise ValueError('exact recovery requires the same native engine/Torch revision')
        if (saved['config'] != asdict(cfg) or saved['tokenizer_sha256'] != tokenizer.sha256 or
            saved['sources'] != sources or saved['protocol'] != protocol):
            raise ValueError('exact recovery protocol/source/tokenizer/config mismatch')
    if stop_after is not None and (stop_after < 1 or stop_after > options.total_steps):
        raise ValueError('stop_after must be within predeclared total-step schedule')
    hardware = {'scope': 'disposable CPU smoke only', 'canonical_initialized': False}
    device = torch.device('cpu')
    if cfg.profile == 'student':
        hardware = preflight_t4(context_size=cfg.context_size, config=cfg)
        device = torch.device('cuda:0')
    elif cfg.profile == 'target':
        hardware = probe(length=options.sequence_length)
        estimated = hardware.get('seconds_per_step', float('inf')) * options.total_steps * options.batch_size
        if not hardware['feasible'] or estimated > options.max_runtime_seconds:
            atomic_json({'status': 'hardware_blocked', 'hardware': hardware,
                         'estimated_seconds': estimated}, output / 'hardware-blocker.json')
            raise RuntimeError('measured target exceeds declared CPU/memory/runtime budget')
    torch.manual_seed(options.seed)
    random.seed(options.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(options.seed)
    if _continuation:
        parent_cfg = origin.get('config', {})
        compatible = all(parent_cfg.get(key) == asdict(cfg)[key] for key in (
            'vocab_size', 'n_layers', 'd_model', 'n_heads', 'intermediate', 'dropout', 'norm_eps', 'rope_base'
        )) and int(parent_cfg.get('context_size', 0)) <= cfg.context_size
        if not compatible:
            raise ValueError('new lesson cannot change the accepted student parameterization')
        model = restore_model(origin)
        model.cfg = cfg
    else:
        model = restore_model(origin) if origin else LanguageModel(cfg)
    model.to(device)
    model.gradient_checkpointing = device.type == 'cuda'
    rng = torch.Generator().manual_seed(options.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate, betas=options.betas,
                                 eps=options.epsilon, weight_decay=options.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda')
    state = origin
    parent = state.get('parent')
    global_step = state.get('global_step', 0)
    tokens_seen = state.get('tokens', 0)
    initial_hash = state.get('initial_weights_sha256') if saved else weights_digest(model)
    start = saved['step'] if saved else 0
    history = list(saved['loss_history']) if saved else []
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        _optimizer_to_device(optimizer, device)
        if device.type == 'cuda' and saved.get('grad_scaler'):
            scaler.load_state_dict(saved['grad_scaler'])
        rng.set_state(saved['sampler_rng'])
        torch.set_rng_state(saved['cpu_rng'])
        random.setstate(saved['python_rng'])
        if device.type == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
    if options.answer_masked:
        train_data = answer_windows(training, tokenizer, options.sequence_length, split='train')
        micro_train_data = answer_windows(micro_training, tokenizer, options.sequence_length, split='train')
    else:
        train_data = windows(training, tokenizer, options.sequence_length, split='train')
        micro_train_data = windows(micro_training, tokenizer, options.sequence_length, split='train')
    if not len(micro_train_data.inputs):
        raise ValueError('teacher micro-update has no usable TRAIN windows')
    if options.phase_balanced != (train_data.phase_ids is not None):
        raise ValueError('phase_balanced option must match the dataset phase annotations')
    if options.phase_balanced and (options.answer_masked or 'reasoning' not in options.stages):
        raise ValueError('six-phase training requires the reasoning stage and full unmasked trajectories')
    replay_data = windows(replay, tokenizer, options.sequence_length, split='train') if replay else None
    phase_aware_batch_mode = (train_data.phase_ids is not None or
                              (replay_data is not None and replay_data.phase_ids is not None))
    dev_data = (answer_windows(development, tokenizer, options.sequence_length, split='development')
                if options.answer_masked else
                windows(development, tokenizer, options.sequence_length, split='development'))
    if not history:
        history.append({'step': 0, 'train': next_token_metrics(model, train_data, max_rows=options.max_eval_rows),
                        'development': next_token_metrics(model, dev_data, max_rows=options.max_eval_rows)})
    stop = stop_after or options.total_steps
    if start >= stop:
        raise ValueError('no remaining optimizer steps in requested run')
    if _teacher_update is not None and (
        type(_teacher_update['optimizer_step_start']) is not int or
        type(_teacher_update['optimizer_step_end']) is not int or
        _teacher_update['optimizer_step_start'] != start + 1 or
        _teacher_update['optimizer_step_end'] != stop
    ):
        raise ValueError('teacher update step range does not match the optimizer segment')
    started = time.perf_counter()
    replay_presented = state.get('replay_presented', 0) if saved else 0
    new_presented = state.get('new_presented', 0) if saved else 0
    last_checkpoint = None
    # Early stopping state: reset for each training call
    es_best_loss = float('inf')
    es_patience_count = 0
    for step in range(start + 1, stop + 1):
        if time.perf_counter() - started > options.max_runtime_seconds:
            raise RuntimeError('runtime budget reached; recover last immutable checkpoint')
        budget = options.batch_size if options.answer_masked or phase_aware_batch_mode else options.batch_size * options.sequence_length
        old_budget = (step * budget * options.replay_percent // 100 - replay_presented) if replay_data else 0
        new_budget = budget - old_budget
        phase_ids = None
        if phase_aware_batch_mode:
            x, y, phase_ids = sample_complete_rows(micro_train_data, new_budget, rng) if new_budget else (None, None, None)
            if old_budget:
                old_x, old_y, old_phase_ids = sample_complete_rows(replay_data, old_budget, rng)
                x, y, phase_ids = ((old_x, old_y, old_phase_ids) if x is None else
                                   (torch.cat((x, old_x)), torch.cat((y, old_y)),
                                    torch.cat((phase_ids, old_phase_ids))))
        elif options.answer_masked:
            x, y = sample_rows(micro_train_data, new_budget, rng) if new_budget else (None, None)
            if old_budget:
                old_x, old_y = sample_rows(replay_data, old_budget, rng)
                x, y = (old_x, old_y) if x is None else (torch.cat((x, old_x)), torch.cat((y, old_y)))
        else:
            x, y = sample_tokens(micro_train_data, new_budget, rng)
            if old_budget:
                old_x, old_y = sample_tokens(replay_data, old_budget, rng)
                width = max(x.shape[1], old_x.shape[1])
                pad = torch.nn.functional.pad
                x = torch.cat((pad(x, (0, width - x.shape[1])), pad(old_x, (0, width - old_x.shape[1]))))
                y = torch.cat((pad(y, (0, width - y.shape[1])), pad(old_y, (0, width - old_y.shape[1]))))
        x, y = x.to(device), y.to(device)
        if phase_ids is not None:
            phase_ids = phase_ids.to(device)
        model.train()
        for group in optimizer.param_groups:
            group['lr'] = learning_rate(step, options)
        optimizer.zero_grad(set_to_none=True)
        with _attention_context(device), _autocast(device):
            logits, _ = model(x)
            loss = _lesson_batch_loss(logits, y, phase_ids)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('nonfinite training loss')
        if device.type == 'cuda':
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), options.clip_norm, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), options.clip_norm, error_if_nonfinite=True)
            optimizer.step()
        global_step += 1
        tokens_seen += int((y != 0).sum()) if phase_aware_batch_mode else budget
        new_presented += new_budget
        replay_presented += old_budget
        if step % options.eval_every == 0 or step == stop:
            current_hash = weights_digest(model)
            if current_hash == initial_hash:
                raise RuntimeError('no native weight update; refusing candidate checkpoint')
            history.append({'step': step, 'batch_loss': float(loss.detach()), 'grad_norm': float(norm),
                            'learning_rate': optimizer.param_groups[0]['lr'],
                            'train': next_token_metrics(model, train_data, max_rows=options.max_eval_rows),
                            'development': next_token_metrics(model, dev_data, max_rows=options.max_eval_rows),
                            **({'teacher_update': _teacher_update} if _teacher_update else {})})
            current_updates = [*instructional_updates, *([dict(_teacher_update)] if _teacher_update else [])]
            # Early stopping: stop if development loss has not improved for
            # early_stopping_patience consecutive evaluations.
            dev_loss = history[-1]['development'].get('loss', float('inf'))
            if dev_loss < es_best_loss - options.early_stopping_min_delta:
                es_best_loss = dev_loss
                es_patience_count = 0
            else:
                es_patience_count += 1
            early_stopped = es_patience_count >= options.early_stopping_patience
            checkpoint = {'schema': SCHEMA, 'engine_fingerprint': engine_fingerprint(), 'config': asdict(cfg), 'tokenizer': tokenizer.payload(),
                          'tokenizer_sha256': tokenizer.sha256, 'model': model.state_dict(),
                          'optimizer': optimizer.state_dict(), 'grad_scaler': scaler.state_dict(),
                          'step': step, 'global_step': global_step,
                          'tokens': tokens_seen, 'cpu_rng': torch.get_rng_state(), 'sampler_rng': rng.get_state(),
                          'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                          'python_rng': random.getstate(), 'protocol': protocol, 'sources': sources,
                          'loss_history': history, 'weights_sha256': current_hash, 'parent': parent,
                          'lesson_id': options.lesson_id, 'initial_weights_sha256': initial_hash,
                          'curriculum_exposure': tuple(sorted(set(state.get('curriculum_exposure',
                          state.get('protocol', {}).get('stages', ()))) | set(options.stages))),
                          'hardware': hardware, 'sampling_manifest': {'seed': 42, 'greedy': True,
                          'max_new_tokens': 40, 'prompt': 'The'}, 'replay_presented': replay_presented,
                          'new_presented': new_presented, 'replay_ids': replay_ids,
                          'retention_ids': retention_ids, 'optimizer_reset_at_lesson': bool(_continuation) or
                          bool(state.get('optimizer_reset_at_lesson')), 'replay_policy_percent': options.replay_percent if replay else 0,
                          'replay_unit': 'examples' if phase_aware_batch_mode else ('rows' if options.answer_masked else 'tokens'),
                          'instructional_updates': current_updates, 'early_stopped': early_stopped}
            last_checkpoint = save(checkpoint, output)
            if early_stopped:
                stop = step
                break
    report = {'status': 'candidate_only', 'checkpoint': str(last_checkpoint), 'step': stop,
              'tokens': tokens_seen, 'new_presented': new_presented, 'replay_presented': replay_presented,
              'weights_sha256': current_hash, 'initial_weights_sha256': initial_hash,
              'tokenizer_source_coverage': {
                  'train_sources_total': len(training),
                  'train_sources_in_tokenizer_receipts': len(training) - len(unseen_train),
                  'train_sources_outside_tokenizer_receipts': [d['id'] for d in unseen_train],
                  'policy': ('explicit_frozen_tokenizer_reuse' if options.allow_new_sources_with_frozen_tokenizer
                             else 'tokenizer_fit_receipts_required'),
              },
              'loss_history': history, 'hardware': hardware, 'elapsed_seconds': time.perf_counter() - started,
              'instructional_updates': [*instructional_updates, *([dict(_teacher_update)] if _teacher_update else [])]}
    atomic_json(report, output / 'run.json')
    return report
