"""Strict, atomic native V2 checkpoint recovery; compatible with existing backups."""
from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import re
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from ..modeling.language import LanguageConfig, LanguageModel
from ..tokenization.bpe import ByteBPE, canonical_json
from .checkpoints import atomic_torch_save, file_sha256

SCHEMA = 'mentra-native-v2'
_REQUIRED = {'config', 'tokenizer', 'tokenizer_sha256', 'model', 'optimizer', 'step', 'global_step',
             'tokens', 'cpu_rng', 'sampler_rng', 'python_rng', 'protocol', 'sources', 'loss_history',
             'weights_sha256', 'parent', 'lesson_id', 'initial_weights_sha256', 'hardware', 'sampling_manifest'}


def weights_digest(model: LanguageModel) -> str:
    """Keep the original V2 fingerprint algorithm; do not rehash accepted lineages."""
    stream = io.BytesIO()
    tensors = {k: v.detach().cpu() for k, v in sorted(model.state_dict().items())}
    # torch.save encodes storage sharing. Moving tied tensors from CUDA to
    # CPU separately creates two allocations, unlike a restored CPU model.
    # Check the values before restoring the original CPU alias layout.
    embedding = tensors["embedding.weight"]
    head = tensors["head.weight"]
    if embedding.dtype != head.dtype or not torch.equal(embedding, head):
        raise ValueError("tied embedding weights disagree")
    tensors["head.weight"] = embedding.detach()
    torch.save(tensors, stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def stable_weights_digest(tensors: dict) -> str:
    """Version-independent digest of tensors: name, shape, dtype and raw bytes.

    Unlike ``torch.save`` serialization, raw tensor bytes are identical across
    PyTorch versions, so a checkpoint can be verified on a different machine.
    Used by portable handoffs; does not replace the legacy V2 digest.
    """
    h = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        cpu = tensor.detach().cpu()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(cpu.shape)).encode("ascii"))
        h.update(str(cpu.dtype).encode("ascii"))
        h.update(cpu.numpy().tobytes())
    return h.hexdigest()


def atomic_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.mentra-json-', delete=False) as handle:
            name = handle.name
            handle.write(canonical_json(obj) + b'\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def tokenizer_from_state(state: dict) -> ByteBPE:
    try:
        payload = state['tokenizer']
        tokenizer = ByteBPE(tuple(tuple(p) for p in payload['merges']),
                            tuple(tuple(p) for p in payload['training_sources']))
        if payload != tokenizer.payload() or state['tokenizer_sha256'] != tokenizer.sha256:
            raise ValueError('checkpoint tokenizer integrity mismatch')
        return tokenizer
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError('malformed checkpoint tokenizer') from error


def _validate_header(state: dict) -> LanguageConfig:
    if not isinstance(state, dict) or state.get('schema') != SCHEMA or not _REQUIRED <= state.keys():
        raise ValueError('unsupported or incomplete native V2 checkpoint')
    try:
        cfg = LanguageConfig(**state['config'])
        tokenizer = tokenizer_from_state(state)
        if cfg.profile != 'smoke' and tokenizer.vocab_size != 4096:
            raise ValueError('the maintained student requires the frozen 4,096-ID tokenizer')
        if any(type(state[k]) is not int or state[k] < 0 for k in ('step', 'global_step', 'tokens')):
            raise ValueError('invalid progress counters')
        if state['global_step'] < state['step'] or not state['lesson_id']:
            raise ValueError('invalid global progress or lesson identity')
        for key in ('weights_sha256', 'initial_weights_sha256', 'tokenizer_sha256'):
            if not isinstance(state[key], str) or not re.fullmatch('[0-9a-f]{64}', state[key]):
                raise ValueError('invalid checkpoint digest: ' + key)
        protocol = state['protocol']
        if (not isinstance(protocol, dict) or protocol['profile'] != cfg.profile or
            type(protocol['total_steps']) is not int or protocol['total_steps'] < state['step'] or
            not 2 <= protocol['sequence_length'] <= cfg.context_size):
            raise ValueError('invalid checkpoint training protocol')
        if not isinstance(state['sources'], dict) or not isinstance(state['loss_history'], list):
            raise TypeError('invalid checkpoint provenance/history')
        for key in ('cpu_rng', 'sampler_rng'):
            value = state[key]
            if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or value.ndim != 1:
                raise ValueError('invalid recovery RNG state')
        if state['parent'] is not None:
            parent = state['parent']
            if not isinstance(parent, dict) or not re.fullmatch('[0-9a-f]{64}', parent.get('sha256', '')):
                raise ValueError('invalid checkpoint parent identity')
        return cfg
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('malformed native V2 checkpoint metadata') from error


def _validate_optimizer(state: dict, model: LanguageModel) -> None:
    """Reject malformed AdamW recovery tensors before a training operation trusts them."""
    try:
        optimizer = state['optimizer']
        groups = optimizer['param_groups']
        if len(groups) != 1 or len(groups[0]['params']) != len(list(model.parameters())):
            raise ValueError('optimizer parameter coverage mismatch')
        ids = groups[0]['params']
        if len(set(ids)) != len(ids) or set(optimizer['state']) - set(ids):
            raise ValueError('invalid optimizer parameter identities')
        if state['step'] and set(optimizer['state']) != set(ids):
            raise ValueError('incomplete optimizer recovery state')
        for identity, parameter in zip(ids, model.parameters()):
            if identity not in optimizer['state']:
                continue
            values = optimizer['state'][identity]
            for key in ('exp_avg', 'exp_avg_sq'):
                value = values[key]
                if (not isinstance(value, torch.Tensor) or value.shape != parameter.shape or
                    value.dtype != parameter.dtype or not bool(torch.isfinite(value).all())):
                    raise ValueError('optimizer recovery tensor mismatch')
            step = values['step']
            if (not isinstance(step, torch.Tensor) or step.numel() != 1 or
                not bool(torch.isfinite(step).all()) or float(step) != state['step']):
                raise ValueError('invalid optimizer step state')
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('malformed optimizer recovery state') from error


def restore_model(state: dict) -> LanguageModel:
    cfg = _validate_header(state)
    # Verification must not consume the caller's training RNG or mutate saved tensors.
    with torch.random.fork_rng(devices=[]):
        model = LanguageModel(cfg)
    tensors = state['model']
    try:
        expected = model.state_dict()
        if not isinstance(tensors, dict) or tensors.keys() != expected.keys():
            raise ValueError('native model state keys mismatch')
        for name, value in tensors.items():
            if (not isinstance(value, torch.Tensor) or value.shape != expected[name].shape or
                value.dtype != expected[name].dtype or not bool(torch.isfinite(value).all())):
                raise ValueError('native model tensor mismatch: ' + name)
        if not torch.equal(tensors['embedding.weight'], tensors['head.weight']):
            raise ValueError('tied embedding weights disagree')
        model.load_state_dict(tensors, strict=True)
    except (KeyError, TypeError, RuntimeError) as error:
        raise ValueError('invalid native V2 model state') from error
    if weights_digest(model) != state['weights_sha256']:
        raise ValueError('checkpoint weight hash mismatch')
    protocol = state.get("protocol")
    exposure = state.get("curriculum_exposure")
    if exposure is None and isinstance(protocol, dict):
        exposure = protocol.get("stages", ())
    model._mentra_reasoning_exposed = isinstance(exposure, (list, tuple, set)) and "reasoning" in exposure
    plan = (protocol.get("reasoning_plan") or {}) if isinstance(protocol, dict) else {}
    # Historical checkpoints keep their previous rendering behaviour.
    model._mentra_reasoning_template_version = "v2.5" if plan.get("template_version") == "v2.5" else None
    return model


def _validate_state(state: dict) -> None:
    model = restore_model(state)
    _validate_optimizer(state, model)


def load(path: str | Path, *, expected_sha256: str | None = None) -> dict:
    """Safe tensor-only loading plus schema, native weight and recovery integrity."""
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise ValueError('checkpoint file hash mismatch')
    try:
        obj = torch.load(Path(path), map_location='cpu', weights_only=True)
    except (RuntimeError, EOFError, pickle.UnpicklingError) as error:
        raise ValueError('unreadable or corrupt native V2 checkpoint') from error
    _validate_state(obj)
    return obj


def save(state: dict, output: str | Path) -> Path:
    """Never replace a step file; publish latest only after durable checkpoint bytes."""
    _validate_state(state)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"step-{state['step']:08d}.pt"
    lock = output / '.checkpoint-write-lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        if target.exists():
            raise ValueError('refusing to overwrite immutable checkpoint')
        sha = atomic_torch_save(state, target)
        atomic_json({'checkpoint': target.name, 'sha256': sha, 'step': state['step'],
                     'config': asdict(LanguageConfig(**state['config']))}, output / 'latest.json')
    finally:
        os.close(descriptor)
        lock.unlink()
    return target


def resolve_latest(output: str | Path) -> Path:
    output = Path(output)
    pointer = json.loads((output / 'latest.json').read_text(encoding='utf-8'))
    try:
        name = pointer['checkpoint']
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError('latest checkpoint pointer escapes run directory')
        path = output / name
        if path.resolve().parent != output.resolve():
            raise ValueError('latest checkpoint pointer escapes run directory')
        state = load(path, expected_sha256=pointer['sha256'])
        if name != f"step-{state['step']:08d}.pt" or pointer['step'] != state['step'] or pointer['config'] != state['config']:
            raise ValueError('latest checkpoint pointer metadata mismatch')
        return path
    except (KeyError, TypeError) as error:
        raise ValueError('malformed latest checkpoint pointer') from error


def save_candidate_checkpoint(state: dict, output: str | Path) -> Path:
    """Write the selected candidate without moving latest.json's recovery pointer."""
    _validate_state(state)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "candidate-best.pt"
    lock = output / ".candidate-write-lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        if target.exists():
            raise ValueError("refusing to overwrite immutable selected candidate")
        atomic_torch_save(state, target)
    finally:
        os.close(descriptor)
        lock.unlink()
    return target


def select_candidate_checkpoint(latest_checkpoint: str | Path, output: str | Path,
                                history: list[dict], control: dict, *, training_steps_completed: int,
                                completed: bool, early_stopped: bool) -> tuple[Path, dict, int]:
    """Select the best trained DEVELOPMENT checkpoint; keep latest recovery state separate."""
    latest = load(latest_checkpoint)
    if not completed:
        return Path(latest_checkpoint), latest, int(latest["step"])
    output = Path(output)
    name = control.get("best_checkpoint")
    best_path = Path(control.get("best_checkpoint_path") or (output / name if name else ""))
    if (not name or Path(name).name != name or best_path.name != name or not best_path.is_file()):
        raise ValueError("no valid best trained checkpoint is available for candidate selection")
    selected = load(best_path)
    from ..evaluation.learning_control import validate_selected_checkpoint

    validate_selected_checkpoint(latest, selected, history, control)
    selected_step = int(control["best_step"])
    metrics = next((row for row in history if int(row["step"]) == selected_step), None)
    if metrics is None or selected_step < 1:
        raise ValueError("selected checkpoint has no matching trained evaluation")
    selected["training_loss_history"] = history
    selected["selected_metrics"] = {"train": metrics["train"], "development": metrics["development"]}
    selected["selected_step"] = selected_step
    selected["training_steps_completed"] = training_steps_completed
    selected["candidate_selected"] = True
    selected["early_stopped"] = early_stopped
    selected["early_stopping_reason"] = control["last_action"] if early_stopped else "full_budget"
    selected["learning_control"] = control
    selected["training_instructional_updates"] = latest.get("instructional_updates", [])
    target = output / "candidate-best.pt"
    if target.exists():
        existing = load(target)
        same_candidate = (
            existing.get("candidate_selected") is True
            and existing.get("weights_sha256") == selected.get("weights_sha256")
            and existing.get("selected_step") == selected_step
            and existing.get("training_steps_completed") == training_steps_completed
            and existing.get("training_loss_history") == history
            and existing.get("learning_control") == control
        )
        if not same_candidate:
            raise ValueError("an incompatible selected candidate already exists in this run")
        return target, existing, selected_step
    return save_candidate_checkpoint(selected, output), selected, selected_step
