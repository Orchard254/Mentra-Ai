"""Canonical CLI for the single native V2 student lineage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..artifacts.language import load
from ..data.documents import load_documents
from ..inference.language import generate
from ..infrastructure.hardware import probe
from ..tokenization.bpe import ByteBPE
from ..training.language import LanguageOptions, train


def add_commands(sub) -> None:
    root = sub.add_parser('v2', help='the single maintained Mentra student and learning pipeline')
    root.add_argument('--threads', type=int, default=1)
    commands = root.add_subparsers(dest='operation', required=True)
    lesson = commands.add_parser('adaptive-lesson', help='config-driven native V2 adaptive session')
    lesson.add_argument('--config', type=Path, required=True)
    commands.add_parser('probe', help='disposable hardware feasibility measurement')
    export = commands.add_parser('export-lineage', help='export exact historical source documents required by the accepted student')
    export.add_argument('--checkpoint', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--search-root', type=Path, action='append', required=True)
    run = commands.add_parser('train', help='disposable software smoke only; cannot initialize a production student')
    run.add_argument('--corpus', type=Path, required=True)
    run.add_argument('--tokenizer', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--steps', type=int, default=40)
    run.add_argument('--length', type=int, default=128)
    run.add_argument('--batch-size', type=int, default=1)
    run.add_argument('--eval-every', type=int, default=10)
    run.add_argument('--stage', action='append', choices=['letters', 'sentences', 'stories', 'paragraphs', 'reasoning', 'metacognition'])
    run.add_argument('--lesson-id', default='V2/letters-001')
    run.add_argument('--max-runtime', type=float, default=600.)
    run.add_argument('--allow-new-sources-with-frozen-tokenizer', action='store_true',
                     help='reuse the frozen tokenizer for new TRAIN sources after byte-exact round-trip validation')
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
    lesson.add_argument('--stage', required=True, choices=['letters', 'sentences', 'stories', 'paragraphs', 'reasoning', 'metacognition'])
    lesson.add_argument('--steps', type=int, default=None,
                        help='optimizer steps; default is five presentations per new TRAIN example')
    lesson.add_argument('--length', type=int, default=None,
                        help='sequence length; reasoning defaults to the full 8,192-token context')
    lesson.add_argument('--batch-size', type=int, default=1)
    lesson.add_argument('--eval-every', type=int, default=None)
    lesson.add_argument('--max-runtime', type=float, default=None)
    lesson.add_argument('--reasoning-plan', type=Path, help='reviewed v3.0 reasoning plan JSON')
    evaluate = commands.add_parser('evaluate', help='stage-aware loss, unedited samples and human rubric')
    evaluate.add_argument('--checkpoint', type=Path, required=True)
    evaluate.add_argument('--corpus', type=Path, required=True)
    evaluate.add_argument('--stage', required=True, choices=['letters', 'sentences', 'stories', 'paragraphs', 'reasoning', 'metacognition'])
    evaluate.add_argument('--prompt', action='append', required=True)
    evaluate.add_argument('--max-new-tokens', type=int, default=None,
                           help='optional generation cap; reasoning defaults to the available model context')
    evaluate.add_argument('--seed', type=int, default=42)
    evaluate.add_argument('--sample', action='store_true')
    evaluate.add_argument('--parent-checkpoint', type=Path)
    evaluate.add_argument('--output', type=Path)
    review = commands.add_parser('review-candidate', help='review a completed recovered lesson')
    for flag in ('corpus', 'tokenizer', 'checkpoint', 'ledger'):
        review.add_argument('--' + flag, type=Path, required=True)
    review.add_argument('--qualification', type=Path,
                        help='human-reviewed, hash-bound transfer and retention qualification JSON')
    restore = commands.add_parser('restore-ledger', help='verify copied weights and relocate development ledger')
    for flag in ('record', 'checkpoint', 'ledger'):
        restore.add_argument('--' + flag, type=Path, required=True)
    challenge = commands.add_parser('reasoning-challenge', help='read-only paired reasoning diagnostics')
    modes = challenge.add_subparsers(dest='challenge_mode', required=True)
    prep = modes.add_parser('prepare', help='freeze a fresh private development challenge')
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--groups-per-domain', type=int, default=2)
    capture = modes.add_parser('capture', help='run native inference against a frozen challenge')
    for flag in ('checkpoint', 'manifest', 'output'):
        capture.add_argument('--' + flag, type=Path, required=True)
    for flag in ('checkpoint-sha256', 'manifest-sha256'):
        capture.add_argument('--' + flag, required=True)
    capture.add_argument('--source', type=Path, action='append', required=True,
                         help='explicit visible native JSONL; provide all checkpoint and tokenizer lineage sources')
    capture.add_argument('--device', default='cpu')
    capture.add_argument('--max-new-tokens', type=int, default=2048)
    comparison = modes.add_parser('compare', help='score paired changes from immutable captures')
    for flag in ('manifest', 'baseline', 'candidate', 'output'):
        comparison.add_argument('--' + flag, type=Path, required=True)
    for flag in ('manifest-sha256', 'baseline-sha256', 'candidate-sha256'):
        comparison.add_argument('--' + flag, required=True)
    handoffs = modes.add_parser('review-handoffs', help='bind private human handoff judgments to a capture')
    for flag in ('manifest', 'capture', 'judgments', 'output'):
        handoffs.add_argument('--' + flag, type=Path, required=True)
    for flag in ('manifest-sha256', 'capture-sha256'):
        handoffs.add_argument('--' + flag, required=True)
    gen = commands.add_parser('generate', help='independent unedited native model sampling')
    gen.add_argument('--checkpoint', type=Path, required=True)
    gen.add_argument('--prompt', required=True)
    gen.add_argument('--max-new-tokens', type=int, default=None,
                      help='optional generation cap; reasoning defaults to the available model context')
    gen.add_argument('--seed', type=int, default=42)
    gen.add_argument('--temperature', type=float, default=1.)
    gen.add_argument('--sample', action='store_true')


def execute(args: argparse.Namespace) -> dict:
    if args.threads < 1:
        raise ValueError('positive CPU thread count required')
    torch.set_num_threads(args.threads)
    if args.operation == 'reasoning-challenge':
        from ..evaluation.reasoning_assessment import capture, compare, review_handoffs
        from ..evaluation.reasoning_probes import prepare, write_private
        if args.challenge_mode == 'prepare':
            return prepare(args.output, args.groups_per_domain)
        if args.challenge_mode == 'capture':
            return capture(args.checkpoint, args.checkpoint_sha256, args.manifest, args.manifest_sha256,
                           args.source, args.output, max_new_tokens=args.max_new_tokens, device=args.device)
        if args.challenge_mode == 'review-handoffs':
            return review_handoffs(args.manifest, args.manifest_sha256, args.capture, args.capture_sha256,
                                   args.judgments, args.output)
        result = compare(args.manifest, args.manifest_sha256, args.baseline, args.baseline_sha256,
                         args.candidate, args.candidate_sha256)
        sha = write_private(args.output, result)
        # No prompts, answers, or private reasoning in public CLI output.
        return {"comparison_sha256": sha, "selection_authority": False,
                "item_transitions": result["item_transitions"], "pair_transitions": result["pair_transitions"],
                "different_effective_generation_budgets": result["different_effective_generation_budgets"]}
    if args.operation == 'adaptive-lesson':
        from .lesson_config import execute_lesson
        return execute_lesson(args.config)
    if args.operation == 'restore-ledger':
        from ..curriculum.planner import restore_ledger
        return restore_ledger(args.record, args.checkpoint, args.ledger)
    if args.operation == 'review-candidate':
        from ..training.continuation import review_candidate
        qualification = json.loads(args.qualification.read_text(encoding='utf-8')) if args.qualification else None
        return review_candidate(load_documents(args.corpus), ByteBPE.load(args.tokenizer),
                                args.checkpoint, args.ledger, qualification=qualification)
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
        root_state = load(args.checkpoint)
        if root_state['config'].get('profile') != 'smoke':
            raise ValueError('CLI root registration is reserved for disposable smoke tests; production uses the existing accepted lineage')
        return register_root(args.checkpoint, args.ledger)
    if args.operation == 'probe':
        return probe()
    if args.operation == 'export-lineage':
        from ..data.documents import write_lineage_bundle
        return write_lineage_bundle(args.checkpoint, args.search_root, args.output)
    if args.operation == 'generate':
        return generate(args.checkpoint, args.prompt, max_new_tokens=args.max_new_tokens, seed=args.seed,
                        temperature=args.temperature, greedy=not args.sample)
    if args.operation == 'train' and not args.smoke:
        raise ValueError('from-scratch production training is disabled; continue from the existing accepted student')
    records = load_documents(args.corpus)
    tokenizer = ByteBPE.load(args.tokenizer)
    if args.operation == 'continue':
        from ..curriculum.planner import RetentionPolicy, accepted
        from ..training.continuation import continue_lesson
        parent = accepted(args.ledger)
        policy = RetentionPolicy(**parent["policy"])
        profile = 'student' if parent['profile'] == 'foundation' else parent['profile']
        previously_taught = {row[0] for row in load(parent['checkpoint'])['sources']['receipts']
                             if row[2] == 'train'}
        new_examples = [doc for doc in records
                        if doc['split'] == 'train' and doc['stage'] == args.stage
                        and doc['id'] not in previously_taught]
        if not new_examples:
            raise ValueError('no new TRAIN examples remain for this curriculum stage')
        batch_size = args.batch_size
        if batch_size < 1:
            raise ValueError('batch size must be positive')
        steps = args.steps if args.steps is not None else (len(new_examples) * 5 + batch_size - 1) // batch_size
        sequence_length = args.length if args.length is not None else (8192 if args.stage == 'reasoning' else 512)
        eval_every = args.eval_every if args.eval_every is not None else max(10, steps // 5)
        max_runtime = args.max_runtime if args.max_runtime is not None else (18000.0 if args.stage == 'reasoning' else 3600.0)
        plan = json.loads(args.reasoning_plan.read_text(encoding='utf-8')) if args.reasoning_plan else None
        if plan is not None and args.stage != 'reasoning':
            raise ValueError('reasoning plan applies only to Dataset 01')
        options = LanguageOptions(total_steps=steps, sequence_length=sequence_length, batch_size=batch_size,
            eval_every=eval_every, profile=profile, stages=(args.stage,), lesson_id=args.lesson_id,
            max_runtime_seconds=max_runtime, phase_balanced=args.stage == 'reasoning',
            allow_new_sources_with_frozen_tokenizer=True)
        if plan is not None:
            from dataclasses import replace
            options = replace(options, reasoning_plan=plan, training_ids=tuple(plan['training_ids']),
                              development_ids=tuple(plan['development_ids']), **plan['budget'])
        return continue_lesson(records, tokenizer, args.output, options, args.ledger, policy=policy)
    if args.operation == 'recover':
        state = load(args.checkpoint)
        return train(records, tokenizer, args.output, LanguageOptions(**state['protocol']),
                     resume_from=args.checkpoint, stop_after=args.stop_after)
    options = LanguageOptions(total_steps=args.steps, sequence_length=args.length, batch_size=args.batch_size,
                               eval_every=args.eval_every, profile='smoke' if args.smoke else 'target',
                               stages=tuple(args.stage or ['letters']), lesson_id=args.lesson_id,
                               max_runtime_seconds=args.max_runtime,
                               allow_new_sources_with_frozen_tokenizer=args.allow_new_sources_with_frozen_tokenizer)
    return train(records, tokenizer, args.output, options, stop_after=args.stop_after)
