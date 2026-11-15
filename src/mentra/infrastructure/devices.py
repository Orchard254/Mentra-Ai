"""Explicit native device execution, conservative recovery identity and CUDA RNG."""
from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import sys

import torch

from ..tokenization.bpe import canonical_json


def resolve_device(requested: str = 'cpu') -> torch.device:
    if requested not in {'cpu', 'cuda', 'auto'}:
        raise ValueError('device must be cpu, cuda or auto')
    selected = 'cuda' if requested == 'auto' and torch.cuda.is_available() else requested
    if selected == 'auto':
        selected = 'cpu'
    if selected == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; select a GPU runtime or explicitly choose CPU')
    return torch.device('cuda', torch.cuda.current_device()) if selected == 'cuda' else torch.device('cpu')


def execution_identity(device: torch.device) -> dict:
    """Strict same-environment recovery; portable new lessons reset optimizer explicitly."""
    identity = {'device': str(device), 'torch': str(torch.__version__), 'python': sys.version,
                'platform': platform.platform(), 'threads': torch.get_num_threads(),
                'interop_threads': torch.get_num_interop_threads(), 'cuda_build': torch.version.cuda,
                'deterministic': torch.are_deterministic_algorithms_enabled(),
                'dtype': str(torch.get_default_dtype()), 'mkldnn': torch.backends.mkldnn.enabled,
                'cublas_workspace': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                'kernel_policy': 'CUDA math SDPA, FP32, TF32 off; CPU native defaults'}
    if device.type == 'cuda':
        p = torch.cuda.get_device_properties(device)
        identity.update(gpu=p.name, capability=list(torch.cuda.get_device_capability(device)),
                        uuid=str(getattr(p, 'uuid', 'unavailable')), cudnn=torch.backends.cudnn.version(),
                        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_tf32=torch.backends.cudnn.allow_tf32)
    return {**identity, 'sha256': hashlib.sha256(canonical_json(identity)).hexdigest()}


@contextlib.contextmanager
def numerical_context(device: torch.device):
    """No mixed precision or architecture change; fail on unsupported deterministic CUDA ops."""
    if device.type == 'cpu':
        yield
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    previous = (torch.are_deterministic_algorithms_enabled(), torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32)
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.use_deterministic_algorithms(previous[0])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous[1:]


def synchronize(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def optimizer_devices(optimizer, device: torch.device) -> dict:
    moments, counters = set(), set()
    for values in optimizer.state.values():
        for key in ('exp_avg', 'exp_avg_sq'):
            if values[key].device != device:
                raise RuntimeError('AdamW moments do not reside on the selected execution device')
            moments.add(str(values[key].device))
        # Unfused, noncapturable AdamW deliberately hosts scalar counters on CPU.
        counters.add(str(values['step'].device))
    return {'moments': sorted(moments), 'step_counters': sorted(counters),
            'counter_policy': 'PyTorch unfused/noncapturable AdamW scalar CPU counters are intentional'}
