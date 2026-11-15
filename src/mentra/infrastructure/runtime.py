"""Explicit device/precision selection and conservative same-runtime recovery identity."""
from __future__ import annotations

import contextlib
import platform

import torch


def device_for(requested: str) -> torch.device:
    if requested not in {'auto', 'cpu', 'cuda'}:
        raise ValueError('device must be auto, cpu or cuda')
    if requested == 'auto': requested = 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; choose a GPU runtime or --device cpu')
    return torch.device('cuda:0' if requested == 'cuda' else 'cpu')


class Runtime:
    """FP32 parameters; GPU autocast and FP16 scaling are explicitly recorded."""
    def __init__(self, device='auto', precision='fp32'):
        self.device = device_for(device)
        if precision not in {'fp32', 'bf16', 'fp16'}: raise ValueError('precision must be fp32, bf16 or fp16')
        if precision != 'fp32' and self.device.type != 'cuda': raise ValueError('bf16/fp16 autocast requires CUDA')
        if precision == 'bf16' and not torch.cuda.is_bf16_supported(): raise RuntimeError('GPU does not support bf16')
        self.precision = precision
        if hasattr(torch.amp, 'GradScaler'):
            self.scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16')
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=precision == 'fp16')

    def autocast(self):
        if self.precision == 'fp32': return contextlib.nullcontext()
        return torch.autocast('cuda', dtype=torch.bfloat16 if self.precision == 'bf16' else torch.float16)

    def identity(self):
        identity = {'device': str(self.device), 'precision': self.precision, 'torch': str(torch.__version__),
                    'python': platform.python_version(), 'platform': platform.platform(),
                    'cuda': torch.version.cuda, 'threads': torch.get_num_threads(),
                    'deterministic': torch.are_deterministic_algorithms_enabled()}
        if self.device.type == 'cuda':
            p = torch.cuda.get_device_properties(self.device)
            identity.update(gpu=p.name, uuid=str(getattr(p, 'uuid', 'unknown')),
                            cudnn=torch.backends.cudnn.version())
        return identity

    def synchronize(self):
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)

    def memory(self):
        return {'peak_cuda_bytes': torch.cuda.max_memory_allocated(self.device) if self.device.type == 'cuda' else 0}
