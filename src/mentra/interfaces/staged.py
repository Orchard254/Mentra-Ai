"""Human-readable staged-training data commands; no external services or metadata ceremony."""
from __future__ import annotations

from pathlib import Path

from ..artifacts.language import atomic_json
from ..curriculum.academy import Curriculum
from ..data.stages import StageDataset, inspect_data
from ..tokenization.bpe import ByteBPE


def add_commands(commands):
    check=commands.add_parser('check-data',help='audit simple text datasets and document-heldout splits')
    check.add_argument('--curriculum',type=Path,required=True)
    check.add_argument('--tokenizer',type=Path)


def check_data(args):
    c=Curriculum.load(args.curriculum);data=StageDataset.load(c)
    report=inspect_data(c,data,ByteBPE.load(args.tokenizer) if args.tokenizer else None)
    print('stage | documents | characters | tokens | duplicates | leakage')
    for row in report['stages']:
        print(f"{row['stage']} | {row['documents']} ({row['train_documents']} train/{row['heldout_documents']} heldout) | {row['characters']} | {row['tokens']} | {row['duplicate_count']} | {row['leakage_count']}")
        for warning in row['warnings']:print('WARNING:',warning)
    print(f"tokenizer={report['actual_vocab_size']}/{report['requested_vocab_size']} tokens; {report['token_count_scope']}")
    if any(s['leakage_count'] for s in report['stages']):raise SystemExit(2)


def fit_tokenizer(args):
    c=Curriculum.load(args.curriculum);data=StageDataset.load(c)
    size=args.vocab_size or c.raw.get('tokenizer',{}).get('vocab_size',c.options(c.stages[0],1).configuration().vocab_size)
    tokenizer=data.fit_tokenizer(size,experiment=c.raw.get('experiment',False))
    target=args.output or args.out/'tokenizer.json'
    manifest=target.with_name('tokenizer-manifest.json')
    if manifest.exists():
        import json
        if json.loads(manifest.read_text()).get('data_sha256')!=data.sha256:
            raise ValueError('refusing to replace tokenizer manifest for changed data')
    tokenizer.save(target)
    atomic_json({'tokenizer_sha256':tokenizer.sha256,'requested_vocab_size':size,'actual_vocab_size':tokenizer.vocab_size,
                 'frozen':True,'data_sha256':data.sha256},target.with_name('tokenizer-manifest.json'))
    print(f'frozen tokenizer: {target}\nSHA256: {tokenizer.sha256}\nvocabulary: {tokenizer.vocab_size}/{size}')
    if tokenizer.vocab_size<size:print('WARNING: small TRAIN corpus exhausted observed merges; using smaller vocabulary')
