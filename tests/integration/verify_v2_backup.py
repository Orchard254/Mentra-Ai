"""Read-only compatibility check against the existing private V2 checkpoint ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
import stat
import zipfile
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from mentra.inference.language import sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--workdir', type=Path, required=True)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    archive_hash = file_sha256(args.archive)
    checked = []
    with zipfile.ZipFile(args.archive) as archive:
        manifest = json.loads(archive.read('SHA256SUMS.json'))
        for name, expected in manifest['files'].items():
            path = Path(name)
            info = archive.getinfo(name)
            if path.is_absolute() or '..' in path.parts or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('unsafe backup member')
            digest = hashlib.sha256()
            with archive.open(name) as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError('backup member digest mismatch: ' + name)
            if path.suffix != '.pt':
                continue
            destination = args.workdir / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, destination.open('xb') as target:
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    target.write(chunk)
            destination.chmod(0o444)
            state = load(destination, expected_sha256=expected)
            model = restore_model(state)
            tokenizer = tokenizer_from_state(state)
            before = weights_digest(model)
            a = sample(model, tokenizer, 'A', max_new_tokens=4)
            b = sample(model, tokenizer, 'A', max_new_tokens=4)
            assert a == b and weights_digest(model) == before == state['weights_sha256']
            assert file_sha256(destination) == expected
            checked.append({'member': name, 'file_sha256': expected, 'weights_sha256': before,
                            'tokenizer_sha256': tokenizer.sha256, 'profile': state['config']['profile'],
                            'lesson_id': state['lesson_id'], 'step': state['step'],
                            'exact_native_restore': True, 'deterministic_inference': True})
        accepted = json.loads(archive.read('output/v2/ledger/accepted.json'))
        child = next(item for item in checked if item['member'] == manifest['accepted'])
        assert accepted['status'] == 'accepted_development'
        assert child['file_sha256'] == accepted['checkpoint_sha256']
        assert child['weights_sha256'] == accepted['weights_sha256']
        rejected = json.loads(archive.read('output/v2/stories/continuation-report.json'))
        assert rejected['rollback'] and rejected['decision']['status'] == 'rejected'
    assert file_sha256(args.archive) == archive_hash
    print(json.dumps({'status': 'pass', 'archive_sha256_before': archive_hash,
                      'archive_sha256_after': archive_hash, 'verified_members': len(manifest['files']),
                      'accepted_member': manifest['accepted'], 'rejected_member': manifest['rejected'],
                      'checkpoints': checked,
                      'scope': 'read-only restore/inference; no training, promotion, or backup replacement'}, indent=2))


if __name__ == '__main__':
    main()
