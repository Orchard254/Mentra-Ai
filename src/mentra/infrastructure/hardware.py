"""Disposable CPU feasibility measurement, before canonical V2 initialization."""
from __future__ import annotations

import ctypes
import math
import os
import platform
import time
from pathlib import Path

import torch

from ..modeling.language import LanguageConfig, LanguageModel
from .devices import execution_identity, numerical_context, optimizer_devices, resolve_device, synchronize


def available_memory() -> int:
    if platform.system() == 'Windows':
        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ('total', 'available', 'page_total', 'page_available',
                                                  'virtual_total', 'virtual_available', 'extended')]
        status = Status()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise RuntimeError('cannot measure available RAM')
        return status.available
    info = Path('/proc/meminfo')
    if info.exists():
        value = next(line for line in info.read_text().splitlines() if line.startswith('MemAvailable:'))
        available = int(value.split()[1]) * 1024
        limit, current = Path('/sys/fs/cgroup/memory.max'), Path('/sys/fs/cgroup/memory.current')
        if limit.exists() and current.exists() and limit.read_text().strip().isdigit():
            available = min(available, int(limit.read_text()) - int(current.read_text()))
        return available
    return int(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))


def probe(*, length: int = 128, steps: int = 3, device: str = 'cpu') -> dict:
    if not 2 <= length <= 1024 or steps < 1:
        raise ValueError('invalid hardware probe budget')
    selected = resolve_device(device)
    memory = available_memory()
    # Conservative working set allowance for batch-one float32 model/AdamW/activations.
    minimum = 1024 ** 3
    report = {'platform': platform.platform(), 'cpu_count': os.cpu_count(),
              'torch_threads': torch.get_num_threads(), 'available_ram_bytes': memory,
              'cuda_available': torch.cuda.is_available(), 'required_ram_bytes': minimum,
              'profile': 'target', 'sequence_length': length, 'probe_steps': steps,
              'canonical_initialized': False, 'requested_device': device,
              'execution': execution_identity(selected)}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        report.update(gpu=torch.cuda.get_device_name(), free_vram_bytes=free, total_vram_bytes=total)
    if selected.type == 'cuda' and report['free_vram_bytes'] < minimum:
        return {**report, 'feasible': False, 'reason': 'insufficient measured free VRAM'}
    if memory < minimum:
        return {**report, 'feasible': False, 'reason': 'insufficient measured available RAM'}
    with torch.random.fork_rng(devices=[selected.index] if selected.type == 'cuda' else []), numerical_context(selected):
        torch.manual_seed(42)
        model = LanguageModel(LanguageConfig()).to(selected)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .95), eps=1e-8, weight_decay=.1, foreach=False, fused=False)
        tokens = torch.randint(4, 260, (1, length), device=selected)
        initial = model.embedding.weight.detach().clone()
        synchronize(selected)
        started = time.perf_counter()
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(tokens, tokens.roll(-1, 1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        synchronize(selected)
        seconds = time.perf_counter() - started
        report.update(execution=execution_identity(selected), model_device=str(next(model.parameters()).device),
                      input_device=str(tokens.device), gradient_device=str(model.embedding.weight.grad.device),
                      optimizer_devices=optimizer_devices(optimizer, selected),
                      real_weight_update=not torch.equal(initial, model.embedding.weight))
        if selected.type == 'cuda':
            report['peak_allocated_vram_bytes'] = torch.cuda.max_memory_allocated(selected)
    return {**report, 'feasible': math.isfinite(float(loss.detach())) and seconds > 0,
            'seconds': seconds, 'tokens_per_second': steps * length / seconds,
            'seconds_per_step': seconds / steps, 'parameters': 12194688,
            'scope': f'disposable {selected} target probe only; no accepted weights'}
