"""Private Drive-compatible immutable snapshots with verified completion receipts."""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from .checkpoints import file_sha256
from .language import atomic_json, load


def snapshot_checkpoint(checkpoint: str | Path, destination: str | Path) -> Path:
    """A disconnected/FUSE partial copy has no valid receipt and is never recoverable."""
    source = Path(checkpoint)
    state = load(source)
    expected = file_sha256(source)
    target = Path(destination) / ('snapshot-' + uuid.uuid4().hex)
    target.mkdir(parents=True, exist_ok=False)
    copied = target / source.name
    shutil.copyfile(source, copied)
    if file_sha256(copied) != expected or file_sha256(source) != expected:
        raise ValueError('snapshot copy checksum mismatch; incomplete snapshot is not recoverable')
    load(copied, expected_sha256=expected)
    receipt = {'schema': 'mentra-private-snapshot-v1', 'checkpoint': source.name, 'sha256': expected,
               'weights_sha256': state['weights_sha256'], 'parent': state['parent'],
               'tokenizer_sha256': state['tokenizer_sha256'], 'step': state['step'],
               'execution': state.get('execution'), 'acceptance': 'candidate only; never an accepted-pointer backup'}
    atomic_json(receipt, target / 'COMPLETED.json')
    # Read back through the mounted filesystem. A receipt alone is never trusted.
    verified_snapshot(target)
    return target


def verified_snapshot(directory: str | Path) -> Path:
    directory = Path(directory)
    receipt = json.loads((directory / 'COMPLETED.json').read_text())
    name = receipt.get('checkpoint')
    if (receipt.get('schema') != 'mentra-private-snapshot-v1' or not isinstance(name, str)
        or Path(name).name != name or not name.endswith('.pt')):
        raise ValueError('invalid snapshot receipt/path')
    checkpoint = directory / name
    if checkpoint.resolve().parent != directory.resolve() or checkpoint.is_symlink():
        raise ValueError('snapshot checkpoint escapes private directory')
    state = load(checkpoint, expected_sha256=receipt['sha256'])
    if any(receipt[key] != state.get(key) for key in ('weights_sha256', 'tokenizer_sha256', 'step', 'parent')):
        raise ValueError('snapshot metadata mismatch')
    return checkpoint


def restore_snapshot(directory: str | Path, destination: str | Path) -> Path:
    """Restore to a NEW local directory; never overwrite a student, ledger or existing run."""
    source = verified_snapshot(directory)
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=False)
    copied = target / source.name
    shutil.copyfile(source, copied)
    load(copied, expected_sha256=file_sha256(source))
    return copied
