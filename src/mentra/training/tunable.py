"""Explicit experiment-mode adapter for the existing native document trainer."""
from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import torch

from ..artifacts.language import atomic_json, load, save
from ..data.documents import select, source_digest, windows
from ..evaluation.language import next_token_metrics
from .language import engine_fingerprint, learning_rate
from .session import Session


def train_experiment(records, tokenizer, output, options, *, resume_from=None, stop_after=None, origin=None):
    if origin and resume_from: raise ValueError('new lesson and exact recovery are distinct')
    training, dev = select(records, 'train', options.stages), select(records, 'development', options.stages)
    if not training or not dev: raise ValueError('TRAIN and heldout documents required')
    sources = {'train': source_digest(training), 'development': source_digest(dev),
               'receipts': [(d['id'], d['sha256'], d['split']) for d in training + dev]}
    state = load(resume_from) if resume_from else origin
    if resume_from and (state['protocol'] != asdict(options) or state['sources'] != sources or
                        state.get('engine_fingerprint') != engine_fingerprint()):
        raise ValueError('exact recovery protocol/source/engine mismatch')
    session = Session(options, tokenizer, origin=state, exact=bool(resume_from))
    train_data = windows(training, tokenizer, options.sequence_length, split='train')
    dev_data = windows(dev, tokenizer, options.sequence_length, split='development')
    history = list(state['loss_history']) if resume_from else []
    if not history: history.append({'step':0, 'train':next_token_metrics(session.model, train_data),
                                   'development':next_token_metrics(session.model, dev_data)})
    start = state['step'] if resume_from else 0
    stop = stop_after or options.total_steps
    if not start < stop <= options.total_steps: raise ValueError('invalid remaining step budget')
    started = time.perf_counter()
    for step in range(start + 1, stop + 1):
        if options.max_runtime_seconds is not None and time.perf_counter()-started > options.max_runtime_seconds:
            raise RuntimeError('configured runtime limit reached; recover the last checkpoint')
        batches = []
        for _ in range(options.gradient_accumulation):
            indices = torch.randint(len(train_data.inputs), (options.batch_size,), generator=session.rng)
            batches.append((train_data.inputs[indices], train_data.targets[indices]))
        for group in session.optimizer.param_groups: group['lr'] = learning_rate(step, options)
        update = session.update(batches)
        if step % options.eval_every == 0 or step == stop:
            history.append({'step':step, **update, 'train':next_token_metrics(session.model, train_data),
                            'development':next_token_metrics(session.model, dev_data)})
            checkpoint = session.snapshot(step=step, history=history, sources=sources,
                                          extra={'engine_fingerprint':engine_fingerprint()})
            path = save(checkpoint, output)
    report = {'status':'experiment_candidate', 'checkpoint':str(path), 'step':stop, 'tokens':session.tokens,
              'weights_sha256':checkpoint['weights_sha256'], 'settings':asdict(options),
              'execution':session.runtime.identity(), 'loss_history':history,
              'parameters':session.model.parameter_count(), 'elapsed_seconds':time.perf_counter()-started}
    atomic_json(report, Path(output)/'run.json')
    return report
