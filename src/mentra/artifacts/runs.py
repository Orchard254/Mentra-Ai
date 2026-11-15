"""Immutable run-local native snapshots and atomic recovery cursors; no accepted-student mutation."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

from .checkpoints import file_sha256
from .language import atomic_json, load, save

SCHEMA='mentra-staged-run-v1'


def engine_hash():
    root=Path(__file__).resolve().parents[1]
    h=hashlib.sha256()
    for name in ('training/staged.py','training/session.py','training/language.py','artifacts/runs.py',
                 'artifacts/language.py','data/stages.py','data/packing.py','curriculum/academy.py',
                 'modeling/language.py','evaluation/staged.py','tokenization/bpe.py','infrastructure/runtime.py','evaluation/language.py'):
        h.update(name.encode());h.update((root/name).read_bytes())
    return h.hexdigest()


@contextmanager
def run_lock(folder):
    """OS-released advisory lock survives process crashes without a stale lock barrier."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.run-lock').open('a+b') as handle:
        if os.name=='nt':
            import msvcrt
            handle.seek(0);handle.write(b'0');handle.flush();handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            if os.name=='nt':
                handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(handle,fcntl.LOCK_UN)


def snapshot(session, folder, progress, *, step, parent):
    """Publish checkpoint bytes first; a crash cannot point at a partial candidate."""
    state=session.snapshot(step=step,history=progress['curves'],sources=progress['sources'],parent=parent,
        extra={'run_schema':SCHEMA,'run':progress,'engine_sha256':engine_hash()})
    target=save(state,Path(folder)/'snapshots'/uuid.uuid4().hex)
    pointer={'checkpoint':str(target.relative_to(folder)),'sha256':file_sha256(target)}
    atomic_json(pointer,Path(folder)/'progress.json')
    return target,pointer


def recover(folder):
    folder=Path(folder).resolve()
    pointer=json.loads((folder/'progress.json').read_text())
    path=(folder/pointer['checkpoint']).resolve()
    if not path.is_relative_to(folder):raise ValueError('recovery cursor escapes run folder')
    return load(path,expected_sha256=pointer['sha256']),pointer


def publish(target, folder, name):
    """Create an immutable stage checkpoint alias and file hash, never replace weights."""
    destination=Path(folder)/name
    sha=file_sha256(target)
    if destination.exists():
        if file_sha256(destination)!=sha:raise ValueError('refusing to overwrite stage checkpoint')
    else:
        try:os.link(target,destination)
        except OSError:
            with destination.open('xb') as out:
                out.write(Path(target).read_bytes());out.flush();os.fsync(out.fileno())
    atomic_json({'sha256':sha,'checkpoint':name},destination.with_suffix('.sha256.json'))
    return {'path':str(destination.resolve()),'sha256':sha}


def atomic_text(text, target):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True);name=None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as handle:
            name=handle.name;handle.write(text.encode('utf-8'));handle.flush();os.fsync(handle.fileno())
        os.replace(name,target)
    finally:
        if name and os.path.exists(name):os.unlink(name)
