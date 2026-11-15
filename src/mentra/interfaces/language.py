"""Explicit V2 CLI; V1 commands retain their original behavior."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..artifacts.language import load
from ..data.documents import STAGES, load_documents, select
from ..inference.language import generate
from ..infrastructure.hardware import probe
from ..tokenization.bpe import ByteBPE
from ..training.language import LanguageOptions, train


def add_commands(sub) -> None:
    root = sub.add_parser('v2', help='native V2 development; separate from accepted V1')
    root.add_argument('--threads', type=int, default=1)
    commands = root.add_subparsers(dest='operation', required=True)
    from .academy import add_commands as add_academy
    add_academy(commands)
    from .staged import add_commands as add_staged
    add_staged(commands)
    from .learning import add_commands as add_learning
    add_learning(commands)
    validate = commands.add_parser('validate-curriculum', help='validate ordered stages without opening datasets')
    validate.add_argument('--curriculum', type=Path, required=True)
    commands.add_parser('probe', help='disposable target CPU throughput and RAM/VRAM measurement')
    fit = commands.add_parser('fit-tokenizer', help='fit and freeze TRAIN ONLY byte BPE')
    fit_source=fit.add_mutually_exclusive_group(required=True)
    fit_source.add_argument('--corpus', type=Path)
    fit_source.add_argument('--curriculum', type=Path)
    fit_dest=fit.add_mutually_exclusive_group(required=True)
    fit_dest.add_argument('--output', type=Path)
    fit_dest.add_argument('--out', type=Path)
    fit.add_argument('--vocab-size', type=int)
    run = commands.add_parser('train', help='new V2 lineage; candidate only')
    run.add_argument('--corpus', type=Path, required=True)
    run.add_argument('--tokenizer', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--steps', type=int, default=40)
    run.add_argument('--length', type=int, default=128)
    run.add_argument('--batch-size', type=int, default=1)
    run.add_argument('--eval-every', type=int, default=10)
    run.add_argument('--stage', action='append', choices=STAGES)
    run.add_argument('--lesson-id', default='V2/letters-001')
    run.add_argument('--max-runtime', type=float)
    run.add_argument('--experiment', action='store_true')
    run.add_argument('--learning-rate', type=float, default=3e-4)
    run.add_argument('--betas', type=float, nargs=2, default=(.9,.95))
    run.add_argument('--weight-decay', type=float, default=.1)
    run.add_argument('--seed', type=int, default=42)
    run.add_argument('--gradient-accumulation', type=int, default=1)
    run.add_argument('--device', choices=['auto','cpu','cuda'])
    run.add_argument('--precision', choices=['fp32','bf16','fp16'], default='fp32')
    for name in ('n-layers','d-model','n-heads','intermediate','context-size','vocab-size'):
        run.add_argument('--'+name,type=int)
    run.add_argument('--smoke', action='store_true', help='disposable tests ONLY; never an accepted student')
    run.add_argument('--stop-after', type=int)
    recover = commands.add_parser('recover', help='EXACT same-run optimizer/data/RNG recovery')
    for flag in ('corpus', 'tokenizer', 'output', 'checkpoint'):
        recover.add_argument('--' + flag, type=Path, required=True)
    recover.add_argument('--stop-after', type=int)
    accept = commands.add_parser('accept-root', help='accept development root; no Academy mastery')
    accept.add_argument('--checkpoint', type=Path, required=True)
    accept.add_argument('--ledger', type=Path, required=True)
    lesson = commands.add_parser('continue', help='NEW lesson from accepted weights with 15% replay')
    for flag in ('corpus', 'tokenizer', 'output', 'ledger'):
        lesson.add_argument('--' + flag, type=Path, required=True)
    lesson.add_argument('--lesson-id', required=True)
    lesson.add_argument('--stage', required=True, choices=STAGES)
    lesson.add_argument('--steps', type=int, default=40)
    lesson.add_argument('--length', type=int, default=128)
    lesson.add_argument('--max-runtime', type=float, default=600.)
    evaluate = commands.add_parser('evaluate', help='stage-aware loss, unedited samples and human rubric')
    evaluate.add_argument('--checkpoint', type=Path, required=True)
    evaluate.add_argument('--corpus', type=Path, required=True)
    evaluate.add_argument('--stage', required=True, choices=STAGES)
    evaluate.add_argument('--prompt', action='append', required=True)
    evaluate.add_argument('--max-new-tokens', type=int, default=40)
    evaluate.add_argument('--seed', type=int, default=42)
    evaluate.add_argument('--sample', action='store_true')
    evaluate.add_argument('--parent-checkpoint', type=Path)
    evaluate.add_argument('--output', type=Path)
    review = commands.add_parser('review-candidate', help='review a completed recovered lesson')
    for flag in ('corpus', 'tokenizer', 'checkpoint', 'ledger'):
        review.add_argument('--' + flag, type=Path, required=True)
    restore = commands.add_parser('restore-ledger', help='verify copied weights and relocate development ledger')
    for flag in ('record', 'checkpoint', 'ledger'):
        restore.add_argument('--' + flag, type=Path, required=True)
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
    if args.operation == 'academy':
        from .learning import execute as execute_learning
        return execute_learning(args)
    if args.operation == 'compare':
        from .staged import compare
        return compare(args)
    if args.operation == 'run-curriculum':
        from .staged import run
        return run(args)
    if args.operation == 'check-data':
        from .staged import check_data
        return check_data(args)
    if args.operation == 'fit-tokenizer' and args.curriculum:
        from .staged import fit_tokenizer
        return fit_tokenizer(args)
    if args.operation == 'validate-curriculum':
        from ..curriculum.academy import Curriculum
        c = Curriculum.load(args.curriculum)
        return {'curriculum_sha256':c.sha256,'stages':[s.name for s in c.stages], 'order':'strict listed order'}
    if args.operation.startswith('academy-'):
        from .academy import execute as execute_academy
        return execute_academy(args)
    if args.operation == 'restore-ledger':
        from ..curriculum.planner import restore_ledger
        return restore_ledger(args.record, args.checkpoint, args.ledger)
    if args.operation == 'review-candidate':
        from ..training.continuation import review_candidate
        return review_candidate(load_documents(args.corpus), ByteBPE.load(args.tokenizer),
                                args.checkpoint, args.ledger)
    if args.operation == 'evaluate':
        from ..artifacts.language import atomic_json
        from ..evaluation.language import assess
        result = assess(args.checkpoint, load_documents(args.corpus), stage=args.stage, prompts=args.prompt,
                        max_new_tokens=args.max_new_tokens, seed=args.seed, greedy=not args.sample,
                        parent_checkpoint=args.parent_checkpoint)
        if args.output:
            atomic_json(result, args.output)
        return result
    if args.operation == 'accept-root':
        from ..curriculum.planner import register_root
        return register_root(args.checkpoint, args.ledger)
    if args.operation == 'probe':
        return probe()
    if args.operation == 'fit-tokenizer':
        tokenizer = ByteBPE.fit(select(load_documents(args.corpus), 'train'), vocab_size=args.vocab_size or 4096)
        target=args.output or args.out/'tokenizer.json'
        tokenizer.save(target)
        return {'vocab_size': tokenizer.vocab_size, 'sha256': tokenizer.sha256, 'path': str(args.output)}
    if args.operation == 'generate':
        return generate(args.checkpoint, args.prompt, max_new_tokens=args.max_new_tokens, seed=args.seed,
                        temperature=args.temperature, greedy=not args.sample)
    records = load_documents(args.corpus)
    tokenizer = ByteBPE.load(args.tokenizer)
    if args.operation == 'continue':
        from ..curriculum.planner import accepted
        from ..training.continuation import continue_lesson
        profile = accepted(args.ledger)['profile']
        options = LanguageOptions(total_steps=args.steps, sequence_length=args.length,
            profile=profile, stages=(args.stage,), lesson_id=args.lesson_id, max_runtime_seconds=args.max_runtime)
        return continue_lesson(records, tokenizer, args.output, options, args.ledger)
    if args.operation == 'recover':
        state = load(args.checkpoint)
        return train(records, tokenizer, args.output, LanguageOptions(**state['protocol']),
                     resume_from=args.checkpoint, stop_after=args.stop_after)
    custom = {name:getattr(args,name) for name in ('n_layers','d_model','n_heads','intermediate','context_size','vocab_size') if getattr(args,name) is not None}
    if args.smoke and args.experiment:
        from dataclasses import asdict

        from ..modeling.language import LanguageConfig
        custom = {**asdict(LanguageConfig.smoke()), **custom}
    options = LanguageOptions(experiment=args.experiment, model=custom or None, learning_rate=args.learning_rate,
                              betas=tuple(args.betas), weight_decay=args.weight_decay, seed=args.seed,
                              gradient_accumulation=args.gradient_accumulation, device=args.device, precision=args.precision,
                              total_steps=args.steps, sequence_length=args.length, batch_size=args.batch_size,
                              eval_every=args.eval_every, profile='smoke' if args.smoke else 'target',
                              stages=tuple(args.stage or ['letters']), lesson_id=args.lesson_id,
                              max_runtime_seconds=args.max_runtime)
    return train(records, tokenizer, args.output, options, stop_after=args.stop_after)
