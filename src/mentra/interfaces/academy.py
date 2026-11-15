"""Explicit Academy experiment/practice commands on the existing V2 engine."""
from __future__ import annotations

import json
from pathlib import Path

from ..artifacts.language import atomic_json, load, restore_model, tokenizer_from_state
from ..curriculum.academy import AcademyPlan
from ..data.academy import AcademyCorpus
from ..data.documents import load_documents
from ..evaluation.academy import practice_report
from ..tokenization.bpe import ByteBPE
from ..training.academy_language import run_academy


def add_commands(commands) -> None:
    run = commands.add_parser('academy-run', help='preregistered lesson/control experiment; accepted parent required')
    for flag in ('corpus', 'prior-corpus', 'tokenizer', 'plan', 'probes', 'ledger', 'output'):
        run.add_argument('--' + flag, type=Path, required=True)
    run.add_argument('--corrective-feedback', type=Path)
    practice = commands.add_parser('academy-practice', help='TRAIN-practice diagnostic; never grade DEV for feedback')
    for flag in ('corpus', 'checkpoint', 'plan', 'output'):
        practice.add_argument('--' + flag, type=Path, required=True)


def execute(args) -> dict:
    plan = AcademyPlan.load(args.plan)
    corpus = AcademyCorpus.load(args.corpus)
    plan.validate_sources(corpus)
    if args.operation == 'academy-practice':
        state = load(args.checkpoint)
        result = practice_report(restore_model(state, device=args.device), tokenizer_from_state(state), corpus, plan.teaching_ids, plan.stage)
        atomic_json(result, args.output)
        return result
    feedback = json.loads(args.corrective_feedback.read_text()) if args.corrective_feedback else None
    result = run_academy(corpus, load_documents(args.prior_corpus), ByteBPE.load(args.tokenizer),
                        plan, args.probes, args.ledger, args.output, corrective_feedback=feedback, device=args.device,
                        snapshot_directory=args.snapshot_directory)
    # Full unedited responses remain in output/report.json; keep CLI progress readable.
    return {'report': str(args.output / 'report.json'), 'qualification': result['qualification'],
            'decision': result['decision'], 'rollback': result['rollback'],
            'accepted_checkpoint': result['accepted_checkpoint']}
