"""Explicit TRAIN-only blank diagnosis and preregistered experiment CLI."""
from __future__ import annotations

from pathlib import Path

from ..data.academy import AcademyCorpus
from ..data.documents import load_documents
from ..tokenization.bpe import ByteBPE
from ..training.blanks import diagnose_train, load_rows, run_blank


def add_commands(commands):
    diagnose = commands.add_parser('blank-diagnose', help='accepted-parent TRAIN-only observations; no updates')
    for flag in ('teaching', 'tokenizer', 'ledger', 'output'):
        diagnose.add_argument('--' + flag, type=Path, required=True)
    diagnose.add_argument('--max-new-tokens', type=int, default=48)
    run = commands.add_parser('blank-run', help='preregistered B0/B1/B2 experiment; no grammar advancement')
    for flag in ('teaching', 'examination', 'corpus', 'prior-corpus', 'tokenizer', 'plan', 'observations', 'ledger', 'output'):
        run.add_argument('--' + flag, type=Path, required=True)


def execute(args):
    rows = load_rows(args.teaching, 'train'); tokenizer = ByteBPE.load(args.tokenizer)
    if args.operation == 'blank-diagnose':
        report = diagnose_train(rows, tokenizer, args.ledger, args.output, device=args.device,
                                max_new_tokens=args.max_new_tokens)
        return {'report': str(args.output), 'groups': report['results']['groups'], 'weights_sha256': report['weights_sha256']}
    result = run_blank(rows=rows, diagnostic=load_rows(args.examination, 'examination'),
                       corpus=AcademyCorpus.load(args.corpus), prior=load_documents(args.prior_corpus),
                       tokenizer=tokenizer, plan_path=args.plan, observations_path=args.observations,
                       ledger=args.ledger, output=args.output, device=args.device, snapshots=args.snapshot_directory)
    return {'report': str(args.output / 'report.json'), 'decision': result['decision']['status'],
            'qualifications': result['qualifications'], 'accepted_checkpoint': result['accepted_checkpoint']}
