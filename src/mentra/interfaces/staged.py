"""Human-readable staged-training data commands; no external services or metadata ceremony."""
from __future__ import annotations

from pathlib import Path

from ..artifacts.language import atomic_json
from ..curriculum.academy import Curriculum
from ..data.stages import StageDataset, inspect_data
from ..tokenization.bpe import ByteBPE


def add_commands(commands):
    run=commands.add_parser('run-curriculum',help='train ordered stages with replay, held-out checks and recovery')
    run.add_argument('--curriculum',type=Path,required=True)
    run.add_argument('--out',type=Path,required=True)
    run.add_argument('--resume',action='store_true')
    run.add_argument('--from-checkpoint',type=Path)
    run.add_argument('--tokenizer',type=Path)
    run.add_argument('--stop-after-stage')
    run.add_argument('--stop-after-steps',type=int)
    seeds=run.add_mutually_exclusive_group()
    seeds.add_argument('--seed',type=int)
    seeds.add_argument('--seeds',type=int,nargs='+')
    run.add_argument('--mode',choices=['staged','shuffled','scratch-per-stage'],default='staged')
    compare=commands.add_parser('compare',help='compare final held-out losses and raw samples across runs')
    compare.add_argument('runs',type=Path,nargs='+')
    run.add_argument('--device',choices=['auto','cpu','cuda'])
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


def run(args):
    from ..training.staged import run_curriculum
    failed=False
    if args.seeds and len(set(args.seeds))!=len(args.seeds):raise ValueError('seeds must be unique')
    for seed in args.seeds or [args.seed]:
        out=args.out/f'seed-{seed}' if args.seeds else args.out
        p=run_curriculum(args.curriculum,out,resume=args.resume,from_checkpoint=args.from_checkpoint,
            stop_after_stage=args.stop_after_stage,stop_after_steps=args.stop_after_steps,seed=seed,
            device=args.device,tokenizer_path=args.tokenizer,mode=args.mode)
        failed|=p['status']=='failed'
    if failed:raise SystemExit(2)


def compare(args):
    from ..evaluation.staged import compare_runs
    compare_runs(args.runs)
