"""Candidate-only GPU continuity trial from the exact accepted V2 backup."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import atomic_json, load
from ..data.documents import load_documents
from ..tokenization.bpe import ByteBPE
from ..training.language import LanguageOptions, train

PARENT_SHA256 = 'deaa56a12deb93b4e2944a97d5174e74963ecdd9aa1751f76c09db978dbb4101'
WEIGHTS_SHA256 = '91d6e51c0d87726d3911235cf1f4694ab328301ba52c31cdc9adf52875d30835'
TOKENIZER_SHA256 = '317a8cc7ad74f1d56e5ff6a6458e31f920da871eeed65f183f5720347bf622d8'


def continuity_trial(backup: Path, output: Path, snapshots: Path, *, device: str = 'cuda', steps: int = 2) -> dict:
    """Never initializes canonical weights or calls any accepted-pointer operation."""
    checkpoint = backup / 'sentences/step-00000020.pt'
    state = load(checkpoint, expected_sha256=PARENT_SHA256)
    tokenizer = ByteBPE.load(backup / 'tokenizer.json')
    if state['weights_sha256'] != WEIGHTS_SHA256 or tokenizer.sha256 != TOKENIZER_SHA256:
        raise ValueError('accepted backup weights/tokenizer differ from the declared student')
    records = load_documents('datasets/language/authored.jsonl')
    available = {d['id']: d for d in records}
    if any(available[r[0]]['sha256'] != r[1] for r in state['sources']['receipts']):
        raise ValueError('accepted source evidence changed')
    training = tuple(sorted(r[0] for r in state['sources']['receipts'] if r[2] == 'train'))
    current = tuple(k for k in training if available[k]['stage'] == 'sentences')
    replay = tuple(k for k in training if k not in current)
    retention = tuple(sorted(r[0] for r in state['sources']['receipts'] if r[2] == 'development'))
    if not current or not replay or not retention:
        raise ValueError('missing current/rehearsal/retention coverage')
    origin = {**state, 'replay_ids': replay, 'retention_ids': retention,
              'parent': {'sha256': PARENT_SHA256, 'weights_sha256': WEIGHTS_SHA256,
                         'path': str(checkpoint), 'lesson_id': state['lesson_id']}}
    options = LanguageOptions(total_steps=steps, sequence_length=128, eval_every=1,
                              stages=('sentences',), training_ids=current, device=device,
                              lesson_id='V2/Academy/CUDA-CONTINUITY-TRIAL', max_runtime_seconds=300)
    report = train(records, tokenizer, output, options, _continuation=origin, snapshot_directory=snapshots)
    child = load(report['checkpoint'])
    if child['initial_weights_sha256'] != WEIGHTS_SHA256 or file_sha256(checkpoint) != PARENT_SHA256:
        raise ValueError('student lineage/accepted backup invariant failed')
    report.update(acceptance='NOT CONSIDERED: hardware trial only; no lesson mastery',
                  parent_sha256=PARENT_SHA256, tokenizer_sha256=TOKENIZER_SHA256,
                  accepted_checkpoint_unchanged=True)
    atomic_json(report, output / 'continuity-trial.json')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('backup', 'output', 'snapshots'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--steps', type=int, default=2)
    args = parser.parse_args()
    import json
    print(json.dumps(continuity_trial(args.backup, args.output, args.snapshots, device=args.device,
                                     steps=args.steps), indent=2))


if __name__ == '__main__':
    main()
