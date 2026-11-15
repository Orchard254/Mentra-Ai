"""Explicit V2 CLI; V1 commands retain their original behavior."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..artifacts.language import load
from ..data.documents import load_documents, select
from ..inference.language import generate
from ..infrastructure.hardware import probe
from ..tokenization.bpe import ByteBPE
from ..training.language import LanguageOptions, train


def add_commands(sub) -> None:
    root = sub.add_parser('v2', help='native V2 development; separate from accepted V1')
    root.add_argument('--threads', type=int, default=1)
    commands = root.add_subparsers(dest='operation', required=True)
    commands.add_parser('probe', help='disposable target CPU throughput and RAM/VRAM measurement')
    fit = commands.add_parser('fit-tokenizer', help='fit and freeze TRAIN ONLY byte BPE')
    fit.add_argument('--corpus', type=Path, required=True)
    fit.add_argument('--output', type=Path, required=True)
    run = commands.add_parser('train', help='new V2 lineage; candidate only')
    run.add_argument('--corpus', type=Path, required=True)
    run.add_argument('--tokenizer', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--steps', type=int, default=40)
    run.add_argument('--length', type=int, default=128)
    run.add_argument('--batch-size', type=int, default=1)
    run.add_argument('--eval-every', type=int, default=10)
    run.add_argument('--stage', action='append', choices=['letters', 'sentences', 'stories', 'paragraphs'])
    run.add_argument('--lesson-id', default='V2/letters-001')
    run.add_argument('--max-runtime', type=float, default=600.)
    run.add_argument('--smoke', action='store_true', help='disposable tests ONLY; never an accepted student')
    run.add_argument('--stop-after', type=int)
    recover = commands.add_parser('recover', help='EXACT same-run optimizer/data/RNG recovery')
    for flag in ('corpus', 'tokenizer', 'output', 'checkpoint'):
        recover.add_argument('--' + flag, type=Path, required=True)
    recover.add_argument('--stop-after', type=int)
    gen = commands.add_parser('generate', help='independent unedited native model sampling')
    gen.add_argument('--checkpoint', type=Path, required=True)
    gen.add_argument('--prompt', required=True)
    gen.add_argument('--max-new-tokens', type=int, default=40)
    gen.add_argument('--seed', type=int, default=42)
    gen.add_argument('--temperature', type=float, default=1.)
    gen.add_argument('--sample', action='store_true')


def execute(args: argparse.Namespace) -> dict:
    if args.threads < 1:
        raise ValueError('positive CPU thread count required')
    torch.set_num_threads(args.threads)
    if args.operation == 'probe':
        return probe()
    if args.operation == 'fit-tokenizer':
        tokenizer = ByteBPE.fit(select(load_documents(args.corpus), 'train'))
        tokenizer.save(args.output)
        return {'vocab_size': tokenizer.vocab_size, 'sha256': tokenizer.sha256, 'path': str(args.output)}
    if args.operation == 'generate':
        return generate(args.checkpoint, args.prompt, max_new_tokens=args.max_new_tokens, seed=args.seed,
                        temperature=args.temperature, greedy=not args.sample)
    records = load_documents(args.corpus)
    tokenizer = ByteBPE.load(args.tokenizer)
    if args.operation == 'recover':
        state = load(args.checkpoint)
        return train(records, tokenizer, args.output, LanguageOptions(**state['protocol']),
                     resume_from=args.checkpoint, stop_after=args.stop_after)
    options = LanguageOptions(total_steps=args.steps, sequence_length=args.length, batch_size=args.batch_size,
                              eval_every=args.eval_every, profile='smoke' if args.smoke else 'target',
                              stages=tuple(args.stage or ['letters']), lesson_id=args.lesson_id,
                              max_runtime_seconds=args.max_runtime)
    return train(records, tokenizer, args.output, options, stop_after=args.stop_after)
