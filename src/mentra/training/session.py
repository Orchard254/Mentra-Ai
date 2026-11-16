"""Shared V2 experiment session: real updates, accumulation, AMP and portable native state."""
from __future__ import annotations

import math
import random
from dataclasses import asdict

import torch
import torch.nn.functional as F

from ..artifacts.language import SCHEMA, restore_model, weights_digest
from ..infrastructure.runtime import Runtime
from ..modeling.language import LanguageModel


def first_label_weighted_loss(logits: torch.Tensor, targets: torch.Tensor,
                              weight: float | torch.Tensor) -> tuple[torch.Tensor, float]:
    """Full-answer CE with a scalar or per-row first-answer-token weight.

    Suffix/EOS targets remain supervised. A row-weight vector lets the current
    lesson emphasize its decision while keeping prior-skill replay at weight 1.
    PAD and prompt tokens always have zero contribution.
    """
    if logits.shape[:-1] != targets.shape or targets.dtype != torch.long:
        raise ValueError("logits/targets shape mismatch")
    if isinstance(weight, torch.Tensor):
        if weight.dtype == torch.bool or weight.ndim != 1 or weight.shape[0] != targets.shape[0]:
            raise ValueError("first-label row weights must match the batch")
        row_weights = weight.detach().to(device=targets.device, dtype=torch.float32)
        if not bool(torch.isfinite(row_weights).all()) or bool(((row_weights < 1) | (row_weights > 32)).any()):
            raise ValueError("first-label weights must be finite in [1, 32]")
        first_weights = row_weights.unsqueeze(-1)
    else:
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not math.isfinite(weight) or not 1 < weight <= 32:
            raise ValueError("first-label weight must be finite in (1, 32]")
        first_weights = float(weight)
    active = targets != 0
    if not bool(active.any()):
        raise ValueError("weighted loss requires supervised labels")
    first = active & (active.long().cumsum(dim=-1) == 1)
    token_weights = active.float() + (first_weights - 1) * first.float()
    nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                          targets.reshape(-1), ignore_index=0, reduction="none").reshape_as(targets)
    effective = float(token_weights.sum().item())
    return (nll * token_weights).sum() / effective, effective


class Session:
    def __init__(self, options, tokenizer, *, origin=None, exact=False, carry=False):
        self.options, self.tokenizer = options, tokenizer
        self.runtime = Runtime(options.device, options.precision)
        torch.manual_seed(options.seed); random.seed(options.seed)
        self.rng = torch.Generator().manual_seed(options.seed)
        cfg = options.configuration()
        if tokenizer.vocab_size > cfg.vocab_size: raise ValueError('tokenizer exceeds configured model vocabulary')
        self.model = LanguageModel(cfg)
        if origin:
            restore_model(origin)
            old = {k:v for k,v in origin['config'].items() if k != 'profile'}
            new = {k:v for k,v in asdict(cfg).items() if k != 'profile'}
            if old != new or origin['tokenizer_sha256'] != tokenizer.sha256:
                raise ValueError('checkpoint model shape or frozen tokenizer differs')
            self.model.load_state_dict(origin['model'])
        self.model.to(self.runtime.device)
        self.global_step = origin.get('global_step', 0) if origin else 0
        self.tokens = origin.get('tokens', 0) if origin else 0
        self.initial_hash = weights_digest(self.model)
        self.optimizer_steps = 0
        self.optimizer = self.new_optimizer(options.learning_rate)
        if exact or carry:
            if exact and origin.get('execution') != self.runtime.identity():
                raise ValueError('exact recovery requires same device, precision and environment')
            self.optimizer.load_state_dict(origin['optimizer'])
            self.optimizer_steps = origin.get('optimizer_steps', origin['step'])
            if carry and not exact:
                for group in self.optimizer.param_groups:
                    group.update(lr=options.learning_rate,betas=options.betas,eps=options.epsilon,weight_decay=options.weight_decay)
            self.rng.set_state(origin['sampler_rng']); torch.set_rng_state(origin['cpu_rng'])
            random.setstate(origin['python_rng'])
            self.runtime.scaler.load_state_dict(origin.get('scaler', {}))
            if self.runtime.device.type == 'cuda' and origin.get('cuda_rng') is not None:
                torch.cuda.set_rng_state(origin['cuda_rng'], self.runtime.device)
            if exact:self.initial_hash = origin['initial_weights_sha256']

    def new_optimizer(self, rate):
        o = self.options
        return torch.optim.AdamW(self.model.parameters(), lr=rate, betas=o.betas, eps=o.epsilon,
                                 weight_decay=o.weight_decay, foreach=False)

    def reset_optimizer(self, rate):
        self.optimizer = self.new_optimizer(rate)
        self.optimizer_steps = 0

    def update(self, batches, *, first_label_weight: float = 1.0,
               first_label_weights: list[torch.Tensor] | None = None):
        """One update with optional scalar or per-row first-answer emphasis.

        Per-row weights are used by the Same/Different lesson: new target-skill
        rows receive its declared emphasis, while prior-skill replay stays at
        weight 1. The default and scalar-weight paths remain backward compatible.
        """
        if not isinstance(first_label_weight, (int, float)) or isinstance(first_label_weight, bool) or not math.isfinite(first_label_weight) or not 1 <= first_label_weight <= 32:
            raise ValueError("first-label weight must be finite in [1, 32]")
        if first_label_weights is not None:
            if first_label_weight != 1.0 or len(first_label_weights) != len(batches):
                raise ValueError("provide either one scalar first-label weight or one row-weight vector per batch")
            for (_, y), row_weights in zip(batches, first_label_weights):
                if (not isinstance(row_weights, torch.Tensor) or row_weights.dtype == torch.bool or
                        row_weights.ndim != 1 or row_weights.shape[0] != y.shape[0] or
                        not bool(torch.isfinite(row_weights).all()) or
                        bool(((row_weights < 1) | (row_weights > 32)).any())):
                    raise ValueError("first-label row weights must match batches and be finite in [1, 32]")
        total = sum(int((y != 0).sum()) for _, y in batches)
        if total < 1: raise ValueError('update requires labels')
        effective_total = float(total)
        if first_label_weights is None:
            effective_total += sum(
                (first_label_weight - 1) * int((y != 0).any(dim=1).sum())
                for _, y in batches
            )
            row_weight_values = [float(first_label_weight)] * sum(y.shape[0] for _, y in batches)
        else:
            effective_total += sum(
                float(((weights.detach().to(device=y.device, dtype=torch.float32) - 1) *
                       (y != 0).any(dim=1).float()).sum().item())
                for (_, y), weights in zip(batches, first_label_weights)
            )
            row_weight_values = [float(value) for weights in first_label_weights for value in weights.tolist()]
        weighted = effective_total > total
        model, optimizer, scaler = self.model, self.optimizer, self.runtime.scaler
        model.train()
        for attempt in range(10):
            optimizer.zero_grad(set_to_none=True); measured = 0.
            for index, (x, y) in enumerate(batches):
                count = int((y != 0).sum())
                if not count: continue
                x, y = x.to(self.runtime.device), y.to(self.runtime.device)
                with self.runtime.autocast():
                    if weighted:
                        logits, _ = model(x)
                        weight = (first_label_weights[index].to(self.runtime.device)
                                  if first_label_weights is not None else first_label_weight)
                        loss, contribution = first_label_weighted_loss(logits, y, weight)
                    else:
                        _, loss = model(x, y)
                        contribution = count
                if not bool(torch.isfinite(loss)): raise RuntimeError('nonfinite experiment loss')
                measured += float(loss.detach()) * contribution / effective_total
                scaler.scale(loss * (contribution / effective_total)).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.options.clip_norm)
            if bool(torch.isfinite(norm)):
                scaler.step(optimizer); scaler.update(); break
            if not scaler.is_enabled(): raise RuntimeError('nonfinite gradients')
            scaler.step(optimizer); scaler.update()
        else: raise RuntimeError('FP16 overflow did not recover; use bf16/fp32')
        self.optimizer_steps += 1; self.global_step += 1; self.tokens += total
        return {'loss': measured, 'grad_norm': float(norm), 'labels': total,
                'first_label_weight': max(row_weight_values, default=1.0),
                'first_label_weighted_rows': sum(value > 1 for value in row_weight_values),
                'first_label_unweighted_rows': sum(value == 1 for value in row_weight_values),
                'weighted_labels': effective_total, 'overflow_retries': attempt,
                'input_tokens': sum(int((x != 0).sum()) for x, _ in batches),
                'model_device':str(next(model.parameters()).device),'input_device':str(x.device),
                'optimizer_device':str(next(iter(optimizer.state.values()))['exp_avg'].device)}

    def snapshot(self, *, step, history, sources, parent=None, extra=None):
        o = self.options
        return {'schema': SCHEMA, 'config': asdict(self.model.cfg), 'tokenizer': self.tokenizer.payload(),
                'tokenizer_sha256': self.tokenizer.sha256, 'model': self.model.state_dict(),
                'optimizer': self.optimizer.state_dict(), 'optimizer_steps': self.optimizer_steps,
                'step': step, 'global_step': self.global_step, 'tokens': self.tokens,
                'cpu_rng': torch.get_rng_state(), 'sampler_rng': self.rng.get_state(),
                'python_rng': random.getstate(),
                'cuda_rng': torch.cuda.get_rng_state(self.runtime.device) if self.runtime.device.type == 'cuda' else None,
                'scaler': self.runtime.scaler.state_dict(), 'execution': self.runtime.identity(),
                'protocol': asdict(o), 'sources': sources, 'loss_history': history,
                'weights_sha256': weights_digest(self.model), 'initial_weights_sha256': self.initial_hash,
                'parent': parent, 'lesson_id': o.lesson_id, 'hardware': self.runtime.memory(),
                'sampling_manifest': {'seed': o.seed, 'greedy': True}, **(extra or {})}
