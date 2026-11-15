"""Native V2 next-token gradients and strict same-run recovery."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import time

import torch

from ..artifacts.language import SCHEMA, atomic_json, load, restore_model, save, weights_digest
from ..data.documents import STAGES, sample_tokens, select, source_digest, windows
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
    stages: tuple[str, ...] = ('letters',)
    lesson_id: str = 'V2/letters-001'
    max_runtime_seconds: float = 600.0

    def __post_init__(self) -> None:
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


def learning_rate(step: int, options: LanguageOptions) -> float:
    warmup = max(1, math.ceil(options.total_steps * options.warmup_fraction))
    if step <= warmup:
        return options.learning_rate * step / warmup
    progress = (step - warmup) / max(1, options.total_steps - warmup)
    return options.learning_rate * (options.final_lr_ratio + (1 - options.final_lr_ratio) *
                                     .5 * (1 + math.cos(math.pi * progress)))


def train(records: list[dict], tokenizer: ByteBPE, output: str | Path, options: LanguageOptions,
          *, resume_from: str | Path | None = None, stop_after: int | None = None,
          _continuation: dict | None = None) -> dict:
    """Recovery enforces all protocol/data/tokenizer identity; lessons use a separate API."""
    output = Path(output)
    cfg = LanguageConfig.smoke() if options.profile == 'smoke' else LanguageConfig()
    if cfg.profile == 'target' and tokenizer.vocab_size != 4096:
        raise ValueError('canonical V2 needs the frozen 4096-ID tokenizer')
    training = select(records, 'train', options.stages)
    development = select(records, 'development', options.stages)
    if not training or not development:
        raise ValueError('lesson requires both training and development documents')
    if not {d['sha256'] for d in training}.issubset({s[1] for s in tokenizer.sources}):
        # New lessons may contain new text but must explicitly continue accepted weights.
        if not _continuation and not resume_from:
            raise ValueError('initial teaching sources absent from tokenizer fitting receipts')
    sources = {'train': source_digest(training), 'development': source_digest(development),
               'receipts': [(d['id'], d['sha256'], d['split']) for d in training + development]}
    protocol = asdict(options)
    if _continuation and resume_from:
        raise ValueError('recovery and new lesson are separate operations')
    saved = load(resume_from) if resume_from else None
    if saved:
        if (saved['config'] != asdict(cfg) or saved['tokenizer_sha256'] != tokenizer.sha256 or
            saved['sources'] != sources or saved['protocol'] != protocol):
            raise ValueError('exact recovery protocol/source/tokenizer/config mismatch')
    if stop_after is not None and (stop_after < 1 or stop_after > options.total_steps):
        raise ValueError('stop_after must be within predeclared total-step schedule')
    hardware = {'scope': 'disposable CPU smoke only', 'canonical_initialized': False}
    if cfg.profile == 'target':
        hardware = probe(length=options.sequence_length)
        estimated = hardware.get('seconds_per_step', float('inf')) * options.total_steps * options.batch_size
        if not hardware['feasible'] or estimated > options.max_runtime_seconds:
            atomic_json({'status': 'hardware_blocked', 'hardware': hardware,
                         'estimated_seconds': estimated}, output / 'hardware-blocker.json')
            raise RuntimeError('measured target exceeds declared CPU/memory/runtime budget')
    torch.manual_seed(options.seed)
    random.seed(options.seed)
    model = restore_model(saved) if saved else LanguageModel(cfg)
    rng = torch.Generator().manual_seed(options.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate, betas=options.betas,
                                 eps=options.epsilon, weight_decay=options.weight_decay)
    state = saved or {}
    if _continuation:
        model.load_state_dict(_continuation['model'], strict=True)
        state = _continuation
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
    train_data = windows(training, tokenizer, options.sequence_length, split='train')
    dev_data = windows(development, tokenizer, options.sequence_length, split='development')
    if not history:
        history.append({'step': 0, 'train': next_token_metrics(model, train_data),
                        'development': next_token_metrics(model, dev_data)})
    stop = stop_after or options.total_steps
    if start >= stop:
        raise ValueError('no remaining optimizer steps in requested run')
    started = time.perf_counter()
    replay_presented = state.get('replay_presented', 0) if saved else 0
    new_presented = state.get('new_presented', 0) if saved else 0
    last_checkpoint = None
    for step in range(start + 1, stop + 1):
        if time.perf_counter() - started > options.max_runtime_seconds:
            raise RuntimeError('runtime budget reached; recover last immutable checkpoint')
        budget = options.batch_size * options.sequence_length
        x, y = sample_tokens(train_data, budget, rng)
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
        new_presented += budget
        if step % options.eval_every == 0 or step == stop:
            current_hash = weights_digest(model)
            if current_hash == initial_hash:
                raise RuntimeError('no native weight update; refusing candidate checkpoint')
            history.append({'step': step, 'batch_loss': float(loss.detach()), 'grad_norm': float(norm),
                            'learning_rate': optimizer.param_groups[0]['lr'],
                            'train': next_token_metrics(model, train_data),
                            'development': next_token_metrics(model, dev_data)})
            checkpoint = {'schema': SCHEMA, 'config': asdict(cfg), 'tokenizer': tokenizer.payload(),
                          'tokenizer_sha256': tokenizer.sha256, 'model': model.state_dict(),
                          'optimizer': optimizer.state_dict(), 'step': step, 'global_step': global_step,
                          'tokens': tokens_seen, 'cpu_rng': torch.get_rng_state(), 'sampler_rng': rng.get_state(),
                          'python_rng': random.getstate(), 'protocol': protocol, 'sources': sources,
                          'loss_history': history, 'weights_sha256': current_hash, 'parent': parent,
                          'lesson_id': options.lesson_id, 'initial_weights_sha256': initial_hash,
                          'hardware': hardware, 'sampling_manifest': {'seed': 42, 'greedy': True,
                          'max_new_tokens': 40, 'prompt': 'The'}, 'replay_presented': replay_presented,
                          'new_presented': new_presented}
            last_checkpoint = save(checkpoint, output)
    report = {'status': 'candidate_only', 'checkpoint': str(last_checkpoint), 'step': stop,
              'tokens': tokens_seen, 'new_presented': new_presented, 'replay_presented': replay_presented,
              'weights_sha256': current_hash, 'initial_weights_sha256': initial_hash,
              'loss_history': history, 'hardware': hardware, 'elapsed_seconds': time.perf_counter() - started}
    atomic_json(report, output / 'run.json')
    return report
