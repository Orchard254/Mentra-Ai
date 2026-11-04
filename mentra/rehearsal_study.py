"""V0.13: audit role starvation and compare legacy vs balanced rehearsal.

This is a *diagnostic* on already-exposed V0.12 training/validation data.
No new final test, no release, no training checkpoint output. All weights are
loaded from original V0.10 and never modified in place.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from .copy_curriculum import make_splits as copy_splits
from .order_curriculum import _v08_retention_cases, _v08_rehearsal_cases, build_dataset as v09_dataset
from .qa_data import examples as old_examples
from .rehearsal_policy import rehearsal_coverage
from .tokenizer import ByteTokenizer
from .transfer_curriculum import (
    available_lexicons, family_cases, make_pairs, train_arm,
)
from .workflow import digest

VERSION = 'mentra-v0.13-rehearsal-coverage-diagnostic-v1'
SOURCES = {1212:'checkpoints/seed1012/mentra-v0.10-contrastive.pt',
           1213:'checkpoints/seed1013/mentra-v0.10-contrastive.pt'}


def protocol(steps=160):
    if steps != 160:
        raise ValueError('This protocol fixes the pilot to 160 training updates')
    paths = {str(s): {'file':p, 'sha256':digest(Path(p))} for s,p in SOURCES.items()}
    result = {
        'version':VERSION, 'diagnostic_only':True,
        'exposed_data':'V0.12 training and validation ONLY; do not use final-test data',
        'source_checkpoint_hashes':paths,
        'seeds':[1212,1213], 'policies':['legacy','balanced'],
        'training_format':'diverse (same V0.12 training examples per pair)',
        'steps_per_policy_per_seed':steps,'evaluation_step':steps,
        'lr':0.00012,'batch_size':16,'threads':2,
        'regression_limits':{'qa':0.1,'copy':0.1,'grammar':0.2,'order':0.15,'language':0.15},
        'rehearsal_coverage_400_steps': {
            mode:rehearsal_coverage('v0.12',400,mode) for mode in ('legacy','balanced')},
        'rehearsal_coverage_previous_v010_600_steps':{
            mode:rehearsal_coverage('v0.10',600,mode) for mode in ('legacy','balanced')},
        'conclusion_limit':'Post-hoc calibration; no fresh independent result, no checkpoint promotion, no statistical significance'
    }
    result['protocol_sha256'] = hashlib.sha256(json.dumps(result,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return result


def verify_protocol(frozen):
    if frozen != protocol():
        raise ValueError('Unexpected/changed preregistered pilot specification')


def replay_data(seed):
    qa = old_examples(1327)
    copies = copy_splits(202605)
    gram_seed = 808 if seed==1212 else 809
    order_seed = 910 if seed==1212 else 911
    grammar_train = _v08_rehearsal_cases(gram_seed)
    grammar_val = _v08_retention_cases(gram_seed)
    prior,_ = v09_dataset(order_seed)
    token = ByteTokenizer()
    language_train = torch.tensor(token.encode(Path('data/language_v0.2/train.txt').read_text()),dtype=torch.long)
    language_val = torch.tensor(token.encode(Path('data/language_v0.2/val.txt').read_text()),dtype=torch.long)
    return qa,copies,grammar_train,grammar_val,prior,language_train,language_val


def summarize_arm(arm):
    # Last-step (raw) scores are primary. Selected scores are supplementary;
    # V0.12 validation is ALREADY EXPOSED and not an independent model test.
    final=arm['history'][-1]
    r=final['retention']; base=arm['starting_retention']
    def scores(m):
        return {'qa_who':m['old_qa']['who'],'qa_action':m['old_qa']['action'],
                'grammar_who':m['grammar']['who']['accuracy'],
                'grammar_action':m['grammar']['action']['accuracy'],
                'order_first_who':m['old_order']['first_who']['accuracy'],
                'order_last_who':m['old_order']['last_who']['accuracy'],
                'order_first_action':m['old_order']['first_action']['accuracy'],
                'order_last_action':m['old_order']['last_action']['accuracy'],
                'copy':m['copy'],'language_loss':m['language_loss']}
    return {'initial_retention':scores(base),'last_step_retention':scores(r),
            'last_step_retention_passed':final['retention_pass'],
            'selected_step_from_exposed_validation':arm['best_step'],
            'selected_complete_validation':arm['selected_validation']['aggregate']['complete_sentences']['correct'],
            'raw_complete_validation':final['new_validation']['complete_sentences']['correct'],
            'duration_seconds':arm['training_seconds']}


def run(frozen:dict, report_path:Path):
    if report_path.exists():
        raise FileExistsError('Do not overwrite diagnostic reports')
    verify_protocol(frozen)
    torch.set_num_threads(2)
    start=time.monotonic()
    result={}
    for seed in frozen['seeds']:
        lex=available_lexicons((seed,),train_terms=96,eval_terms=16)[seed]
        pairs=make_pairs(lex['train'],seed=seed,stage='train',train_pairs=160)
        # Exposed historical validation is a diagnostic calibration only.
        val=family_cases(lex,seed,'val')
        replay=replay_data(seed)
        params=SimpleNamespace(seed=seed,init_from=SOURCES[seed],lr=frozen['lr'],
            steps=frozen['steps_per_policy_per_seed'],eval_every=frozen['evaluation_step'],
            batch_size=frozen['batch_size'],qa_regression=0.1,copy_regression=0.1,
            grammar_regression=0.2,order_regression=0.15,language_regression=0.15)
        result[str(seed)]={}
        for policy in frozen['policies']:
            # Identical source, random seed, batch counts and new-task examples;
            # only the old-skill rehearsal-label schedule differs.
            _,arm=train_arm(params,'diverse',pairs,lex['train'],val,replay,replay_policy=policy)
            result[str(seed)][policy]=summarize_arm(arm)
            print(seed,policy,result[str(seed)][policy],flush=True)
        expected=frozen['source_checkpoint_hashes'][str(seed)]['sha256']
        if digest(Path(SOURCES[seed]))!=expected:
            raise RuntimeError('Original source checkpoint changed during diagnostic')
    report={'version':VERSION,'frozen_protocol_sha256':frozen['protocol_sha256'],
        'source_sha256':{str(k):digest(Path(v)) for k,v in SOURCES.items()},
        'results':result,'elapsed_seconds':round(time.monotonic()-start,3),
        'interpretation':'Exploratory, reused V0.12 validation; no independent new-skill result or promotion'}
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',help='Create a locked protocol JSON; does not run training')
    p.add_argument('--protocol',default='BENCHMARK_V0.13_DIAGNOSTIC_PROTOCOL.json')
    p.add_argument('--report',default='reports/rehearsal_v0.13_diagnostic.json')
    args=p.parse_args()
    if args.freeze:
        target=Path(args.freeze)
        if target.exists():raise FileExistsError(target)
        target.write_text(json.dumps(protocol(),indent=2)+'\n')
        print('protocol frozen',target,flush=True)
        return
    frozen=json.loads(Path(args.protocol).read_text())
    run(frozen,Path(args.report))

if __name__=='__main__':
    main()
