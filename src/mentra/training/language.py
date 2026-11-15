"""Native V2 next-token gradients and strict same-run recovery."""
from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ..artifacts.language import SCHEMA, atomic_json, load, restore_model, save, weights_digest
from ..data.documents import STAGES, sample_tokens, select, source_digest, windows
from ..evaluation.language import next_token_metrics
from ..infrastructure.devices import (
    execution_identity,
    numerical_context,
    optimizer_devices,
    resolve_device,
    synchronize,
)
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
    stages: tuple[str, ...] = ('letters',)
    lesson_id: str = 'V2/letters-001'
    training_ids: tuple[str, ...] = ()
    max_runtime_seconds: float = 600.0
    device: str = 'cpu'
    objective: str = 'next-token'
    labels_per_step: int | None = None
    curriculum: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if self.curriculum:
            if self.objective != 'answer-only':
                raise ValueError('staged answer curriculum requires explicit answer-only supervision')
            names, ends = zip(*self.curriculum)
            if len(set(names)) != len(names) or list(ends) != sorted(set(ends)) or ends[0] < 1 or ends[-1] != self.total_steps:
                raise ValueError('curriculum must partition the full preregistered step budget')
        if self.objective not in {'next-token', 'answer-only'}:
            raise ValueError('unknown explicit training objective')
        if self.labels_per_step is not None and not 1 <= self.labels_per_step <= self.sequence_length * self.batch_size:
            raise ValueError('invalid supervised-label budget')
        if self.device not in {'cpu', 'cuda', 'auto'}:
            raise ValueError('invalid execution device')
        limit = 128 if self.profile == 'smoke' else 1024
        if self.profile not in {'target', 'smoke'} or not 2 <= self.sequence_length <= limit:
            raise ValueError('invalid profile/sequence length')
        if min(self.total_steps, self.batch_size, self.eval_every) < 1 or not self.lesson_id:
            raise ValueError('invalid training budget/lesson')
        if not self.stages or any(stage not in STAGES for stage in self.stages):
            raise ValueError('unknown curriculum stage')
        if not math.isfinite(self.max_runtime_seconds) or self.max_runtime_seconds <= 0:
            raise ValueError('finite runtime budget required')
        if (self.learning_rate, self.betas, self.epsilon, self.weight_decay, self.clip_norm,
            self.warmup_fraction, self.final_lr_ratio, self.seed) != (3e-4, (.9, .95), 1e-8, .1, 1., .02, .1, 42):
            raise ValueError('optimizer differs from locked V2 baseline')


def engine_fingerprint() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(str(torch.__version__).encode())
    for name in ("training/language.py", "data/documents.py", "modeling/language.py", "tokenization/bpe.py",
                 "infrastructure/devices.py", "evaluation/language.py", "artifacts/language.py", "data/supervision.py"):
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
          _continuation: dict | None = None, snapshot_directory: str | Path | None = None) -> dict:
    """Recovery is same device/environment; new lessons may port verified weights."""
    selected = resolve_device(options.device)
    with numerical_context(selected):
        return _train(records, tokenizer, output, options, selected, resume_from=resume_from,
                      stop_after=stop_after, _continuation=_continuation, snapshot_directory=snapshot_directory)


def _train(records, tokenizer, output, options, selected, *, resume_from, stop_after, _continuation, snapshot_directory):
    output = Path(output)
    cfg = LanguageConfig.smoke() if options.profile == 'smoke' else LanguageConfig()
    if cfg.profile == 'target' and tokenizer.vocab_size != 4096:
        raise ValueError('canonical V2 needs the frozen 4096-ID tokenizer')
    training = select(records, 'train', options.stages)
    if options.training_ids:
        training = [d for d in training if d['id'] in options.training_ids]
        if len(training) != len(options.training_ids):
            raise ValueError('missing or duplicated current lesson sources')
    development = select(records, 'development', options.stages)
    if not training or not development:
        raise ValueError('lesson requires both training and development documents')
    if {d['sha256'] for d in development} & {s[1] for s in tokenizer.sources}:
        raise ValueError('development source leaked into tokenizer fitting')
    if options.objective == 'answer-only' and not (_continuation or resume_from):
        raise ValueError('supervised feedback requires existing student weights; no new canonical initialization')
    # New lessons may contain new text, but only when continuing existing weights.
    if not _continuation and not resume_from and not {d['sha256'] for d in training}.issubset(
        {s[1] for s in tokenizer.sources}
    ):
        raise ValueError('initial teaching sources absent from tokenizer fitting receipts')
    saved = load(resume_from) if resume_from else None
    origin = saved or _continuation or {}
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
    execution = execution_identity(selected)
    if saved:
        if saved.get('execution') != execution:
            raise ValueError('exact recovery requires identical device/environment; use a new lesson for weight portability')
        if saved.get('engine_fingerprint') != engine_fingerprint():
            raise ValueError('exact recovery requires the same native engine/Torch revision')
        if (saved['config'] != asdict(cfg) or saved['tokenizer_sha256'] != tokenizer.sha256 or
            saved['sources'] != sources or saved['protocol'] != protocol):
            raise ValueError('exact recovery protocol/source/tokenizer/config mismatch')
    if stop_after is not None and (stop_after < 1 or stop_after > options.total_steps):
        raise ValueError('stop_after must be within predeclared total-step schedule')
    hardware = {'scope': 'disposable smoke only', 'canonical_initialized': False, 'execution': execution}
    if cfg.profile == 'target':
        hardware = probe(length=options.sequence_length, device=options.device)
        estimated = hardware.get('seconds_per_step', float('inf')) * options.total_steps * options.batch_size
        if not hardware['feasible'] or estimated > options.max_runtime_seconds:
            atomic_json({'status': 'hardware_blocked', 'hardware': hardware,
                         'estimated_seconds': estimated}, output / 'hardware-blocker.json')
            raise RuntimeError('measured target exceeds declared device/memory/runtime budget')
    torch.manual_seed(options.seed)
    random.seed(options.seed)
    if _continuation and _continuation['config'] != asdict(cfg):
        raise ValueError('new lesson cannot change target/smoke lineage shape')
    model = restore_model(origin, device=options.device) if origin else LanguageModel(cfg).to(selected)
    rng = torch.Generator().manual_seed(options.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate, betas=options.betas,
                                 eps=options.epsilon, weight_decay=options.weight_decay, foreach=False, fused=False)
    state = origin
    parent = state.get('parent')
    global_step = state.get('global_step', 0)
    tokens_seen = state.get('tokens', 0)
    initial_hash = state.get('initial_weights_sha256') if saved else weights_digest(model)
    start = saved['step'] if saved else 0
    history = list(saved['loss_history']) if saved else []
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        rng.set_state(saved['sampler_rng'])
        torch.set_rng_state(saved['cpu_rng'])
        random.setstate(saved['python_rng'])
        if selected.type == 'cuda':
            if not isinstance(saved.get('cuda_rng'), torch.Tensor):
                raise ValueError('missing exact CUDA recovery RNG')
            torch.cuda.set_rng_state(saved['cuda_rng'], selected)
    if options.objective == 'answer-only':
        from ..data.supervision import supervised_windows
        train_data = supervised_windows(training, tokenizer, options.sequence_length)
    else:
        train_data = windows(training, tokenizer, options.sequence_length, split='train')
    level_data = {}
    for level, _ in options.curriculum:
        subset = [d for d in training if d.get('lesson_level') == level]
        if not subset:
            raise ValueError('curriculum has missing TRAIN coverage')
        level_data[level] = supervised_windows(subset, tokenizer, options.sequence_length)
    replay_data = windows(replay, tokenizer, options.sequence_length, split='train') if replay else None
    dev_data = windows(development, tokenizer, options.sequence_length, split='development')
    if not history:
        history.append({'step': 0, 'train': next_token_metrics(model, train_data),
                        'development': next_token_metrics(model, dev_data)})
    stop = stop_after or options.total_steps
    if start >= stop:
        raise ValueError('no remaining optimizer steps in requested run')
    synchronize(selected)
    if selected.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(selected)
    started = time.perf_counter()
    replay_presented = state.get('replay_presented', 0) if saved else 0
    new_presented = state.get('new_presented', 0) if saved else 0
    last_checkpoint = None
    context_tokens_presented = state.get('context_tokens_presented', 0) if saved else 0
    for step in range(start + 1, stop + 1):
        if time.perf_counter() - started > options.max_runtime_seconds:
            raise RuntimeError('runtime budget reached; recover last immutable checkpoint')
        budget = options.labels_per_step or options.batch_size * options.sequence_length
        old_budget = (step * budget * 15 // 100 - replay_presented) if replay_data else 0
        new_budget = budget - old_budget
        current_data = train_data
        if options.curriculum:
            current_data = level_data[next(level for level, end in options.curriculum if step <= end)]
        x, y = sample_tokens(current_data, new_budget, rng)
        if old_budget:
            old_x, old_y = sample_tokens(replay_data, old_budget, rng)
            width = max(x.shape[1], old_x.shape[1])
            pad = torch.nn.functional.pad
            x = torch.cat((pad(x, (0, width - x.shape[1])), pad(old_x, (0, width - old_x.shape[1]))))
            y = torch.cat((pad(y, (0, width - y.shape[1])), pad(old_y, (0, width - old_y.shape[1]))))
        context_tokens_presented += int((x != 0).sum())
        x, y = x.to(selected), y.to(selected)
        model.train()
        for group in optimizer.param_groups:
            group['lr'] = learning_rate(step, options)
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
            current_hash = weights_digest(model)
            if current_hash == initial_hash:
                raise RuntimeError('no native weight update; refusing candidate checkpoint')
            history.append({'step': step, 'batch_loss': float(loss.detach()), 'grad_norm': float(norm),
                            'learning_rate': optimizer.param_groups[0]['lr'],
                            'train': next_token_metrics(model, train_data),
                            'development': next_token_metrics(model, dev_data)})
            checkpoint = {'execution': execution,
                          'cuda_rng': torch.cuda.get_rng_state(selected) if selected.type == 'cuda' else None,
                          'schema': SCHEMA, 'engine_fingerprint': engine_fingerprint(), 'config': asdict(cfg), 'tokenizer': tokenizer.payload(),
                          'tokenizer_sha256': tokenizer.sha256, 'model': model.state_dict(),
                          'optimizer': optimizer.state_dict(), 'step': step, 'global_step': global_step,
                          'tokens': tokens_seen, 'cpu_rng': torch.get_rng_state(), 'sampler_rng': rng.get_state(),
                          'python_rng': random.getstate(), 'protocol': protocol, 'sources': sources,
                          'loss_history': history, 'weights_sha256': current_hash, 'parent': parent,
                          'lesson_id': options.lesson_id, 'initial_weights_sha256': initial_hash,
                          'curriculum_exposure': tuple(sorted(set(state.get('curriculum_exposure',
                          state.get('protocol', {}).get('stages', ()))) | set(options.stages))),
                          'hardware': hardware, 'sampling_manifest': {'seed': 42, 'greedy': True,
                          'max_new_tokens': 40, 'prompt': 'The'}, 'replay_presented': replay_presented,
                          'context_tokens_presented': context_tokens_presented,
                          'new_presented': new_presented, 'replay_ids': replay_ids,
                          'retention_ids': retention_ids, 'optimizer_reset_at_lesson': bool(_continuation) or
                          bool(state.get('optimizer_reset_at_lesson')), 'replay_policy_percent': 15 if replay else 0}
            last_checkpoint = save(checkpoint, output)
            if snapshot_directory is not None:
                from ..artifacts.snapshots import snapshot_checkpoint
                snapshot_checkpoint(last_checkpoint, snapshot_directory)
    synchronize(selected)
    device_evidence = {'model': str(next(model.parameters()).device), 'inputs': str(x.device),
                       'targets': str(y.device), 'gradients': str(model.embedding.weight.grad.device),
                       'optimizer': optimizer_devices(optimizer, selected),
                       'peak_allocated_vram_bytes': torch.cuda.max_memory_allocated(selected) if selected.type == 'cuda' else 0}
    report = {'context_tokens_presented': context_tokens_presented, 'execution': execution, 'device_evidence': device_evidence, 'status': 'candidate_only', 'checkpoint': str(last_checkpoint), 'step': stop,
              'tokens': tokens_seen, 'new_presented': new_presented, 'replay_presented': replay_presented,
              'weights_sha256': current_hash, 'initial_weights_sha256': initial_hash,
              'loss_history': history, 'hardware': hardware, 'elapsed_seconds': time.perf_counter() - started}
    atomic_json(report, output / 'run.json')
    return report
