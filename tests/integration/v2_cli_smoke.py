"""Disposable, offline CLI recovery smoke; never uses an accepted student."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from mentra.artifacts.language import load
from mentra.data.documents import load_documents, select
from mentra.tokenization.bpe import ByteBPE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    corpus = root / 'datasets/curricula/english/academy_native_v05/documents.jsonl'
    tokenizer = args.workdir / 'disposable-tokenizer.json'
    ByteBPE.fit(select(load_documents(corpus), 'train'), vocab_size=270).save(tokenizer)
    commands = []
    def run(*parts):
        command = [sys.executable, '-m', 'mentra', 'v2', *map(str, parts)]
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
        payload = json.loads(result.stdout)
        commands.append({'command': command, 'exit_code': result.returncode, 'result': payload,
                         'stderr': result.stderr})
        return payload
    partial = run('train', '--corpus', corpus, '--tokenizer', tokenizer, '--output', args.workdir / 'root',
                  '--smoke', '--length', 16, '--steps', 4, '--eval-every', 2, '--stop-after', 2)
    completed = run('recover', '--checkpoint', partial['checkpoint'], '--corpus', corpus, '--tokenizer', tokenizer,
                    '--output', args.workdir / 'root')
    state = load(completed['checkpoint'])
    assert state['step'] == 4 and state['tokens'] == 64
    assert state['weights_sha256'] != state['initial_weights_sha256']
    first = run('generate', '--checkpoint', completed['checkpoint'], '--prompt', 'A', '--max-new-tokens', 4)
    second = run('generate', '--checkpoint', completed['checkpoint'], '--prompt', 'A', '--max-new-tokens', 4)
    assert first == second
    if (root / 'src/mentra/training/continuation.py').is_file():
        run('accept-root', '--checkpoint', completed['checkpoint'], '--ledger', args.workdir / 'ledger')
        child = run('continue', '--ledger', args.workdir / 'ledger', '--corpus', corpus, '--tokenizer', tokenizer,
                    '--output', args.workdir / 'child', '--stage', 'sentences', '--lesson-id', 'V2/sentences-001',
                    '--steps', 4, '--length', 16)
        child_state = load(child['checkpoint'])
        assert child_state['initial_weights_sha256'] == state['weights_sha256']
        assert child_state['replay_presented'] == 64 * 15 // 100
    if 'assess' in (root / 'src/mentra/evaluation/language.py').read_text():
        run('evaluate', '--checkpoint', completed['checkpoint'], '--corpus', corpus,
            '--stage', 'letters', '--prompt', 'A', '--max-new-tokens', 4)
    print(json.dumps({'status': 'pass', 'scope': 'disposable smoke only; no accepted weights changed',
                      'commands': commands}, indent=2))


if __name__ == '__main__':
    main()
