"""Native V2 next-token gradients and strict same-run recovery."""
from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ..artifacts.language import (SCHEMA, atomic_json, load, restore_model, save,
                                  stable_weights_digest, weights_digest)
from ..data.documents import STAGES, answer_windows, sample_tokens, select, source_digest, windows
from ..evaluation.language import next_token_metrics
from ..infrastructure.hardware import probe
from ..modeling.language import LanguageConfig, LanguageModel
from ..tokenization.bpe import ByteBPE


@dataclass(frozen=True)
class LanguageOptions:
    total_steps: int = 40
    sequence_length: int = 128
    batch_size: int = 1
    eval_every: int = 10
    seed: int = 42
    learning_rate: float = 3e-4
    betas: tuple[float, float] = (.9, .95)
    epsilon: float = 1e-8
    weight_decay: float = .1
    clip_norm: float = 1.0
    warmup_fraction: float = .02
    final_lr_ratio: float = .1
    profile: str = 'target'
    device: str = 'cpu'
    stages: tuple[str, ...] = ('letters',)
    lesson_id: str = 'V2/letters-001'
    training_ids: tuple[str, ...] = ()
    max_runtime_seconds: float = 600.0
    allow_new_sources_with_frozen_tokenizer: bool = False
    answer_masked: bool = False
    development_ids: tuple[str, ...] = ()
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.001
    lr_plateau_patience: int = 3
    lr_plateau_factor: float = 0.5
    min_learning_rate: float = 1e-5
    replay_percent: int = 15

    def __post_init__(self) -> None:
        limit = 128 if self.profile == 'smoke' else 512
        if self.profile not in {'target', 'smoke', 'foundation'} or not 2 <= self.sequence_length <= limit:
            raise ValueError('invalid profile/sequence length')
        if self.device not in {'cpu', 'cuda', 'auto'}:
            raise ValueError('device must be cpu, cuda or auto')
        if min(self.total_steps, self.batch_size, self.eval_every) < 1 or not self.lesson_id:
            raise ValueError('invalid training budget/lesson')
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
        if type(self.lr_plateau_patience) is not int or self.lr_plateau_patience < 1:
            raise ValueError('lr_plateau_patience must be a positive integer')
        if (not math.isfinite(self.lr_plateau_factor) or
            not 0 < self.lr_plateau_factor < 1):
            raise ValueError('lr_plateau_factor must be in (0, 1)')
        if (not math.isfinite(self.min_learning_rate) or
            not 0 < self.min_learning_rate <= self.learning_rate):
            raise ValueError('min_learning_rate must be positive and no greater than learning_rate')
        if type(self.replay_percent) is not int or not (0 <= self.replay_percent <= 50):
            raise ValueError('replay_percent must be an int in [0, 50]')


def resolve_device(requested: str) -> torch.device:
    """Resolve the training device; an explicit CUDA request never falls back silently."""
    if requested == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if requested == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is not available in this runtime')
        return torch.device('cuda')
    if requested == 'cpu':
        return torch.device('cpu')
    raise ValueError('device must be cpu, cuda or auto')


def engine_fingerprint() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(str(torch.__version__).encode())
    for name in ("training/language.py", "data/documents.py", "modeling/language.py",
                 "tokenization/bpe.py", "evaluation/language.py", "inference/language.py"):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def learning_rate(step: int, options: LanguageOptions) -> float:
    warmup = max(1, math.ceil(options.total_steps * options.warmup_fraction))
    if step <= warmup:
        return options.learning_rate * step / warmup
    progress = (step - warmup) / max(1, options.total_steps - warmup)
    return options.learning_rate * (options.final_lr_ratio + (1 - options.final_lr_ratio) *
                                     .5 * (1 + math.cos(math.pi * progress)))


def _advance_validation_control(control: dict, dev_loss: float, step: int,
                                options: LanguageOptions) -> tuple[dict, bool, bool]:
    """Update foundation LR/early-stop state from development loss.

    A strict new minimum selects the checkpoint. A minimum-delta improvement
    resets patience. Repeated plateaus reduce the LR before stopping.
    """
    if not math.isfinite(dev_loss):
        raise RuntimeError('nonfinite development loss')
    state = dict(control)
    best_loss = float(state.get('best_development_loss', float('inf')))
    patience_best_loss = float(state.get('patience_best_loss', best_loss))
    best_step = int(state.get('best_step', 0))
    current_lr = float(state.get('current_learning_rate', options.learning_rate))
    bad_evaluations = int(state.get('bad_evaluations', 0))
    lr_bad_evaluations = int(state.get('lr_bad_evaluations', 0))
    lr_reductions = int(state.get('lr_reductions', 0))
    if not math.isfinite(current_lr) or current_lr <= 0:
        raise ValueError('invalid saved plateau learning rate')

    is_new_best = dev_loss < best_loss
    meaningful_improvement = (not math.isfinite(patience_best_loss) or
                               dev_loss < patience_best_loss - options.early_stopping_min_delta)
    if is_new_best:
        best_loss = dev_loss
        best_step = step
    if meaningful_improvement:
        patience_best_loss = dev_loss
        bad_evaluations = 0
        lr_bad_evaluations = 0
    else:
        bad_evaluations += 1
        lr_bad_evaluations += 1
        if lr_bad_evaluations >= options.lr_plateau_patience:
            reduced_lr = max(options.min_learning_rate, current_lr * options.lr_plateau_factor)
            if reduced_lr < current_lr:
                current_lr = reduced_lr
                lr_reductions += 1
            lr_bad_evaluations = 0

    state.update({
        'best_development_loss': best_loss,
        'patience_best_loss': patience_best_loss,
        'best_step': best_step,
        'best_weights_sha256': state.get('best_weights_sha256'),
        'bad_evaluations': bad_evaluations,
        'lr_bad_evaluations': lr_bad_evaluations,
        'current_learning_rate': current_lr,
        'lr_reductions': lr_reductions,
    })
    return state, is_new_best, bad_evaluations >= options.early_stopping_patience


def train(records: list[dict], tokenizer: ByteBPE, output: str | Path, options: LanguageOptions,
          *, resume_from: str | Path | None = None, stop_after: int | None = None,
          _continuation: dict | None = None, _micro_training_ids: tuple[str, ...] | None = None,
          _teacher_update: dict | None = None) -> dict:
    """Train a fixed lesson source scope; optional teacher micro-updates select a verified subset."""
    output = Path(output)
    cfg = (LanguageConfig.smoke() if options.profile == 'smoke' else
           LanguageConfig.foundation() if options.profile == 'foundation' else LanguageConfig())
    device = resolve_device(options.device)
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
    if options.allow_new_sources_with_frozen_tokenizer or (_continuation and unseen_train):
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
    hardware = {'scope': 'native V2 development training', 'device': str(device),
                'initialized_from_parent': bool(_continuation or resume_from), 'precision': 'float32'}
    if device.type == 'cuda':
        properties = torch.cuda.get_device_properties(device)
        hardware.update({'accelerator': properties.name, 'accelerator_memory_bytes': properties.total_memory})
    if cfg.profile == 'target' and device.type == 'cpu':
        hardware = probe(length=options.sequence_length)
        hardware.update({'device': str(device), 'precision': 'float32',
                         'initialized_from_parent': bool(_continuation or resume_from)})
        estimated = hardware.get('seconds_per_step', float('inf')) * options.total_steps * options.batch_size
        if not hardware['feasible'] or estimated > options.max_runtime_seconds:
            atomic_json({'status': 'hardware_blocked', 'hardware': hardware,
                         'estimated_seconds': estimated}, output / 'hardware-blocker.json')
            raise RuntimeError('measured target exceeds declared CPU/memory/runtime budget')
    torch.manual_seed(options.seed)
    random.seed(options.seed)
    if _continuation and _continuation['config'] != asdict(cfg):
        raise ValueError('new lesson cannot change target/smoke lineage shape')
    model = (restore_model(origin) if origin else LanguageModel(cfg)).to(device)
    rng = torch.Generator().manual_seed(options.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate, betas=options.betas,
                                 eps=options.epsilon, weight_decay=options.weight_decay)
    state = origin
    parent = state.get('parent')
    global_step = state.get('global_step', 0)
    tokens_seen = state.get('tokens', 0)
    digest_model = stable_weights_digest if cfg.profile == 'foundation' else weights_digest
    digest_algorithm = 'stable-tensor-v1' if cfg.profile == 'foundation' else 'torch-save-v1'
    initial_hash = state.get('initial_weights_sha256') if saved else digest_model(model.state_dict()) if cfg.profile == 'foundation' else digest_model(model)
    start = saved['step'] if saved else 0
    history = list(saved['loss_history']) if saved else []
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        rng.set_state(saved['sampler_rng'])
        torch.set_rng_state(saved['cpu_rng'])
        random.setstate(saved['python_rng'])
    if options.answer_masked:
        train_data = answer_windows(training, tokenizer, options.sequence_length, split='train')
        micro_train_data = answer_windows(micro_training, tokenizer, options.sequence_length, split='train')
    else:
        train_data = windows(training, tokenizer, options.sequence_length, split='train')
        micro_train_data = windows(micro_training, tokenizer, options.sequence_length, split='train')
    if not len(micro_train_data.inputs):
        raise ValueError('teacher micro-update has no usable TRAIN windows')
    replay_data = windows(replay, tokenizer, options.sequence_length, split='train') if replay else None
    dev_data = (answer_windows(development, tokenizer, options.sequence_length, split='development')
                if options.answer_masked else
                windows(development, tokenizer, options.sequence_length, split='development'))
    if not history:
        history.append({'step': 0, 'train': next_token_metrics(model, train_data),
                        'development': next_token_metrics(model, dev_data)})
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
    stopping_reason = 'max_steps'
    legacy_best_loss = float('inf')
    legacy_patience_count = 0
    validation_control = {
        'best_development_loss': float('inf'),
        'best_step': 0,
        'best_weights_sha256': None,
        'bad_evaluations': 0,
        'lr_bad_evaluations': 0,
        'current_learning_rate': options.learning_rate,
        'lr_reductions': 0,
    }
    if cfg.profile == 'foundation' and saved:
        validation_control.update(saved.get('validation_control', {}))
    best_step = int(validation_control['best_step'])
    best_checkpoint_path = (output / f"step-{best_step:08d}.pt") if best_step else None
    if best_checkpoint_path is not None and not best_checkpoint_path.is_file():
        raise ValueError('saved best-checkpoint reference is missing')
    for step in range(start + 1, stop + 1):
        if time.perf_counter() - started > options.max_runtime_seconds:
            raise RuntimeError('runtime budget reached; recover last immutable checkpoint')
        # Replay quotas are measured in supervised target tokens for every loss mode.
        # Answer-only rows can be much shorter than ordinary causal-text rows.
        budget = options.batch_size * options.sequence_length
        old_budget = (step * budget * options.replay_percent // 100 - replay_presented) if replay_data else 0
        new_budget = budget - old_budget
        x, y = sample_tokens(micro_train_data, new_budget, rng)
        if old_budget:
            old_x, old_y = sample_tokens(replay_data, old_budget, rng)
            width = max(x.shape[1], old_x.shape[1])
            pad = torch.nn.functional.pad
            x = torch.cat((pad(x, (0, width - x.shape[1])), pad(old_x, (0, width - old_x.shape[1]))))
            y = torch.cat((pad(y, (0, width - y.shape[1])), pad(old_y, (0, width - old_y.shape[1]))))
        x, y = x.to(device), y.to(device)
        model.train()
        if cfg.profile == 'foundation':
            warmup_steps = max(1, min(100, math.ceil(options.total_steps * options.warmup_fraction)))
            step_lr = (options.learning_rate * step / warmup_steps
                       if step <= warmup_steps else validation_control['current_learning_rate'])
        else:
            step_lr = learning_rate(step, options)
        for group in optimizer.param_groups:
            group['lr'] = step_lr
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('nonfinite training loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), options.clip_norm, error_if_nonfinite=True)
        optimizer.step()
        global_step += 1
        tokens_seen += budget
        new_presented += new_budget
        replay_presented += old_budget
        if step % options.eval_every == 0 or step == stop:
            current_hash = (stable_weights_digest(model.state_dict()) if cfg.profile == 'foundation'
                            else weights_digest(model))
            if current_hash == initial_hash:
                raise RuntimeError('no native weight update; refusing candidate checkpoint')
            history.append({'step': step, 'batch_loss': float(loss.detach()), 'grad_norm': float(norm),
                            'learning_rate': optimizer.param_groups[0]['lr'],
                            'train': next_token_metrics(model, train_data),
                            'development': next_token_metrics(model, dev_data),
                            **({'teacher_update': _teacher_update} if _teacher_update else {})})
            current_updates = [*instructional_updates, *([dict(_teacher_update)] if _teacher_update else [])]
            dev_loss = history[-1]['development'].get('loss', float('inf'))
            if cfg.profile == 'foundation':
                validation_control, is_new_best, early_stopped = _advance_validation_control(
                    validation_control, dev_loss, step, options)
                if is_new_best:
                    validation_control['best_weights_sha256'] = current_hash
            else:
                # Preserve the existing target/smoke stopping behavior.
                if dev_loss < legacy_best_loss - options.early_stopping_min_delta:
                    legacy_best_loss = dev_loss
                    legacy_patience_count = 0
                else:
                    legacy_patience_count += 1
                is_new_best = False
                early_stopped = legacy_patience_count >= options.early_stopping_patience
            checkpoint = {'schema': SCHEMA, 'engine_fingerprint': engine_fingerprint(), 'config': asdict(cfg), 'tokenizer': tokenizer.payload(),
                          'tokenizer_sha256': tokenizer.sha256, 'model': model.state_dict(),
                          'optimizer': optimizer.state_dict(), 'step': step, 'global_step': global_step,
                          'tokens': tokens_seen, 'cpu_rng': torch.get_rng_state(), 'sampler_rng': rng.get_state(),
                          'python_rng': random.getstate(), 'protocol': protocol, 'sources': sources,
                          'loss_history': history, 'weights_sha256': current_hash, 'weight_digest_algorithm': digest_algorithm, 'parent': parent,
                          'lesson_id': options.lesson_id, 'initial_weights_sha256': initial_hash,
                          'curriculum_exposure': tuple(sorted(set(state.get('curriculum_exposure',
                          state.get('protocol', {}).get('stages', ()))) | set(options.stages))),
                          'hardware': hardware, 'sampling_manifest': {'seed': 42, 'greedy': True,
                          'max_new_tokens': 40, 'prompt': 'The'}, 'replay_presented': replay_presented,
                          'new_presented': new_presented, 'replay_ids': replay_ids,
                          'retention_ids': retention_ids, 'optimizer_reset_at_lesson': bool(_continuation) or
                          bool(state.get('optimizer_reset_at_lesson')), 'replay_policy_percent': options.replay_percent if replay else 0,
                          'instructional_updates': current_updates, 'early_stopped': early_stopped,
                          **({'validation_control': validation_control} if cfg.profile == 'foundation' else {})}
            last_checkpoint = save(checkpoint, output)
            if cfg.profile == 'foundation' and is_new_best:
                best_checkpoint_path = last_checkpoint
                from ..artifacts.checkpoints import file_sha256
                atomic_json({
                    'checkpoint': last_checkpoint.name,
                    'sha256': file_sha256(last_checkpoint),
                    'step': step,
                    'development_loss': dev_loss,
                    'weights_sha256': current_hash,
                }, output / 'best.json')
            if early_stopped:
                stopping_reason = 'early_stopping'
                stop = step
                break
    selected_checkpoint = (best_checkpoint_path if cfg.profile == 'foundation' else last_checkpoint)
    report = {'status': 'candidate_only', 'checkpoint': str(selected_checkpoint or last_checkpoint),
              'last_checkpoint': str(last_checkpoint), 'step': stop,
              'stopping_reason': stopping_reason,
              **({'best_step': validation_control['best_step'],
                  'best_development_loss': validation_control['best_development_loss'],
                  'learning_rate_after_plateau': validation_control['current_learning_rate'],
                  'learning_rate_reductions': validation_control['lr_reductions']}
                 if cfg.profile == 'foundation' else {}),
              'tokens': tokens_seen, 'new_presented': new_presented, 'replay_presented': replay_presented,
              'replay_objective': 'full_causal_text',
              'new_objective': 'answer_only_response' if options.answer_masked else 'full_causal_text',
              'weights_sha256': (validation_control.get('best_weights_sha256')
                                  if cfg.profile == 'foundation' else current_hash),
              'last_weights_sha256': current_hash,
              'initial_weights_sha256': initial_hash,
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
